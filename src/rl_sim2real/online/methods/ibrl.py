"""Imitation Bootstrapped RL (IBRL) from Hu, Mirchandani & Sadigh (RSS 2024), arXiv:2311.02198, TD3 backbone.

Section numbers follow arXiv v6, where the appendices continue the main numbering (IX pseudocode, X details).

Fidelity table:

| Element | Status |
| :--- | :--- |
| Standalone IL policy mu trained on D first, never updated by RL | SPECIFIED (Sec. IV-A, Alg. 1 line 2) |
| IL objective E||mu(s) - a||^2, isotropic Gaussian, a_IL = its mean | SPECIFIED (Sec. III) |
| IL optimizer Adam, lr 1e-4, batch 256 | SPECIFIED (Sec. X) |
| IL dropout 0.5 | SPECIFIED (Sec. X, state-based BC) |
| No imitation loss on the RL actor | SPECIFIED (Sec. I, Alg. 1 line 21) |
| Actor proposal a = argmax over {a_IL, a_RL} of min_K Q_target(s, a) | SPECIFIED (Eq. 1, Alg. 1 line 9) |
| Selection reads the target critics | SPECIFIED (Fig. 1, Alg. 1 line 9) |
| Exploration a_RL = pi(s) + N(0, sigma^2), sigma 0.1, none on a_IL | SPECIFIED (Alg. 1 line 7, Table II) |
| Bootstrap proposal y = r + gamma max over {a_IL, a_RL} of min_K Q_target(s', a') | SPECIFIED (Eq. 2, Alg. 1 line 17) |
| Target a_RL = pi_target(s') + clip(eps, -c, c), c 0.3, eps at sigma | SPECIFIED (Alg. 1 line 17, Table II) |
| Actor maximizes the mean over the batch of min over all critics | SPECIFIED (Alg. 1 line 21) |
| One actor step on the last critic minibatch, then target actor EMA | SPECIFIED (Alg. 1 lines 21-22) |
| Critic target EMA after each critic step, rho 0.99 (tau 0.01) | SPECIFIED (Alg. 1 line 19, Table II) |
| Adam at 1e-4, batch 256, gamma 0.99 | SPECIFIED (Table II) |
| Replay starts with D, sampled uniformly with no oversampling | SPECIFIED (Sec. IV-A, Alg. 1 line 4) |
| No critic or actor pretraining on D | SPECIFIED (Alg. 1 lines 3-5) |
| Twin critics, K is both | ADAPTED for the edge compute budget: E = 2 replaces E = 5 of the state column (Table II). E = 2 is the paper's value in its other columns |
| Soft selection, default: a ~ p_Q(a), p_Q(a) proportional to exp(beta min_K Q_target(s, a)) on {a_IL, a_RL}, in both actor and bootstrap proposals, beta 10 | SPECIFIED (Eq. 3, Eq. 4, Sec. IX, Table II state column). Sec. IX names the selection lines as 9 and 14, and the printed bootstrap is line 17 |
| `selection='greedy'` | SPECIFIED (Eq. 1, Eq. 2, Table II pixel and real-world columns) |
| Frozen evaluation under soft selection | ADAPTED: argmax. Sec. IX gives argmax as the final policy for the greedy listing and states no separate evaluation rule for soft, and this contract needs deterministic evaluation |
| Dropout 0.5, one `dropout` argument for actor and IL policy, 0.0 allowed as a sensitivity check | SPECIFIED (Sec. IV-C, Table II, Fig. 19). Actor dropout is off when acting and in the target actor, which the text leaves open |
| Frozen evaluation runs the hybrid policy with no noise | SPECIFIED (Sec. IX, final output of IBRL) |
| Demonstrations | ADAPTED: no human demos exist. D is the `warmup_laps` laps driven by the prior, including any crashed lap, with the action sent to the robot as the label |
| Networks | ADAPTED for the edge compute budget: LayerNormMLP 128x128 for critics, actor, and IL policy, replacing 1024-wide MLPs and the deep IL network (Sec. X, Fig. 20) |
| Update rate | ADAPTED for the edge compute budget: U = 1, G = 2 gives 2 critic steps and 1 actor step per control tick, replacing U = 2, G = 5 of the state column, which is UTD 2.5 (Table II) |
| State stack | ADAPTED: one observation, no stack of 3 (Table II, state column). The observation already carries the previous action, and the budget fixes the networks |
| Reward | ADAPTED: the env's reward is used in place of sparse 0/1 (Sec. III), and all methods share it. Beta 10 was set for 0/1 returns, and it is kept unscaled, so selection sharpness follows the env's Q scale |
| Image encoders, random shifts, RED-Q | OMITTED: no images, and the budget excludes large ensembles |

Choices the paper leaves open:

- `BC_STEPS = 10_000`: the paper gives no BC step count, so this count was fixed before any run, small enough to
  fit one stop at a lap boundary. The paper gives no checkpoint rule either, so the last weights are used.
- Actions are clipped to [-1, 1] after noise in Alg. 1 lines 7 and 17, since Sec. III defines A = [-1, 1]^d. Noise
  is in normalized action units, which matches that definition, so `spec.action_scale` is not needed.
- Observations are not normalized, since the paper describes none.
- Replay capacity is TD3's 1M. Gradient clipping is off, since no source specifies any.
- A tie in Eq. 1 goes to a_RL.
- The soft draw for the bootstrap proposal is independent per minibatch sample.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from rl_sim2real.online.base import OnlineMethod
from rl_sim2real.online.methods._sac import SimpleReplay
from rl_sim2real.rl.alpha_td3_bc import LayerNormMLP, _AdamOptimizer, _layer_norm_backward, _layer_norm_forward


class DropoutLayerNormMLP(LayerNormMLP):
    """Tanh `LayerNormMLP` with training-time dropout between LayerNorm and ReLU, the order of Fig. 19.

    `forward` stays dropout-free, and `copy` returns a plain `LayerNormMLP`, which suits the target actor.
    """

    def __init__(self, in_dim: int, hidden_dims: Sequence[int], out_dim: int, dropout: float, seed: int) -> None:
        super().__init__(in_dim, hidden_dims, out_dim, tanh_output=True, seed=seed)
        self.keep = 1.0 - float(dropout)

    def _mask(self, shape: Tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
        return (rng.random(shape) < self.keep).astype(np.float32) / self.keep

    def forward_dropout(self, x: np.ndarray, rng: np.random.Generator):
        x_in = np.asarray(x, dtype=np.float32)
        p = self.params
        n1, ln1_cache = _layer_norm_forward(x_in @ p["W1"] + p["b1"], p["g1"], p["beta1"])
        s1 = self._mask(n1.shape, rng)
        a1 = np.maximum(n1 * s1, 0.0)
        n2, ln2_cache = _layer_norm_forward(a1 @ p["W2"] + p["b2"], p["g2"], p["beta2"])
        s2 = self._mask(n2.shape, rng)
        a2 = np.maximum(n2 * s2, 0.0)
        out = np.tanh(a2 @ p["W3"] + p["b3"] + (x_in @ self.W_skip + self.b_skip))
        return out, dict(x_in=x_in, s1=s1, s2=s2, a1=a1, a2=a2, ln1_cache=ln1_cache, ln2_cache=ln2_cache, out=out)

    def backward_dropout(self, dout: np.ndarray, cache: Dict[str, Any]) -> Dict[str, np.ndarray]:
        p = self.params
        dz3 = dout * (1.0 - cache["out"] * cache["out"])
        grads = {"W3": cache["a2"].T @ dz3, "b3": np.sum(dz3, axis=0)}
        dn2 = (dz3 @ p["W3"].T) * (cache["a2"] > 0.0) * cache["s2"]
        dz2, grads["g2"], grads["beta2"] = _layer_norm_backward(dn2, cache["ln2_cache"])
        grads["W2"], grads["b2"] = cache["a1"].T @ dz2, np.sum(dz2, axis=0)
        dn1 = (dz2 @ p["W2"].T) * (cache["a1"] > 0.0) * cache["s1"]
        dz1, grads["g1"], grads["beta1"] = _layer_norm_backward(dn1, cache["ln1_cache"])
        grads["W1"], grads["b1"] = cache["x_in"].T @ dz1, np.sum(dz1, axis=0)
        return grads


class IBRLCore:
    """Alg. 1 networks and losses, with no action cadence and no replay."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        lr: float = 1e-4,
        il_lr: float = 1e-4,
        tau: float = 0.01,
        sigma: float = 0.1,
        noise_clip: float = 0.3,
        actor_dropout: float = 0.5,
        il_dropout: float = 0.5,
        selection: str = "soft",
        beta: float = 10.0,
        seed: int = 0,
    ) -> None:
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        self.tau, self.sigma, self.noise_clip = float(tau), float(sigma), float(noise_clip)
        self.selection, self.beta = str(selection), float(beta)
        self.rng = np.random.default_rng(seed)
        h = tuple(int(x) for x in hidden_dims)
        self.actor = DropoutLayerNormMLP(self.obs_dim, h, self.act_dim, actor_dropout, seed)
        self.il = DropoutLayerNormMLP(self.obs_dim, h, self.act_dim, il_dropout, seed + 10)
        self.critics = [
            LayerNormMLP(self.obs_dim + self.act_dim, h, 1, tanh_output=False, seed=seed + 1 + i) for i in range(2)
        ]
        self.actor_target = self.actor.copy()
        self.critic_targets = [c.copy() for c in self.critics]
        self.actor_opt = _AdamOptimizer(self.actor.params, lr=lr, max_grad_norm=0.0)
        self.il_opt = _AdamOptimizer(self.il.params, lr=il_lr, max_grad_norm=0.0)
        self.critic_opts = [_AdamOptimizer(c.params, lr=lr, max_grad_norm=0.0) for c in self.critics]
        self.critic_steps = 0
        self.actor_steps = 0
        self.il_steps = 0

    def target_q(self, obs: np.ndarray, act: np.ndarray) -> np.ndarray:
        """`min_K Q_target(s, a)` with K both critics, shape `(batch, 1)`."""
        x = np.concatenate([obs, act], axis=-1)
        return np.min(np.stack([t.forward(x, return_cache=False) for t in self.critic_targets]), axis=0)

    def il_probability(self, q_il: np.ndarray, q_rl: np.ndarray) -> np.ndarray:
        """p_Q(a_IL) of Eq. 3. This logistic form of exp(beta q_il) / (exp(beta q_il) + exp(beta q_rl)) cannot overflow."""
        return 0.5 * (1.0 + np.tanh(0.5 * self.beta * (q_il - q_rl)))

    def soft_select_il(self, obs: np.ndarray, a_il: np.ndarray, a_rl: np.ndarray, rng: np.random.Generator) -> bool:
        """Eq. 3 for one state: True when the draw from p_Q lands on the IL proposal."""
        q = self.target_q(np.stack([obs, obs]), np.stack([a_il, a_rl]))
        return bool(rng.random() < self.il_probability(q[0, 0], q[1, 0]))

    def select_il(self, obs: np.ndarray, a_il: np.ndarray, a_rl: np.ndarray) -> bool:
        """Eq. 1 for one state: True when the IL proposal has the higher target Q."""
        q = self.target_q(np.stack([obs, obs]), np.stack([a_il, a_rl]))
        return bool(q[0, 0] > q[1, 0])

    def target_action(self, next_obs: np.ndarray) -> np.ndarray:
        noise = self.rng.standard_normal((next_obs.shape[0], self.act_dim)) * self.sigma
        noise = np.clip(noise, -self.noise_clip, self.noise_clip)
        return np.clip(self.actor_target.forward(next_obs, return_cache=False) + noise, -1.0, 1.0).astype(np.float32)

    def bellman_target(self, batch: Dict[str, np.ndarray]) -> np.ndarray:
        """Eq. 2 (greedy) or Eq. 4 (soft) target, shape `(batch, 1)`. `discount` is 0 at a true termination."""
        next_obs = batch["next_obs"]
        q_rl = self.target_q(next_obs, self.target_action(next_obs))
        q_il = self.target_q(next_obs, self.il.forward(next_obs, return_cache=False))
        if self.selection == "soft":
            use_il = self.rng.random(q_il.shape) < self.il_probability(q_il, q_rl)
            q_next = np.where(use_il, q_il, q_rl)
        else:
            q_next = np.maximum(q_il, q_rl)
        return batch["reward"].reshape(-1, 1) + batch["discount"].reshape(-1, 1) * q_next

    def critic_step(self, batch: Dict[str, np.ndarray]) -> float:
        """Alg. 1 lines 15-19."""
        y = self.bellman_target(batch)
        x = np.concatenate([batch["obs"], batch["action"]], axis=-1)
        n = float(x.shape[0])
        total = 0.0
        for c, opt, t in zip(self.critics, self.critic_opts, self.critic_targets):
            q, cache = c.forward(x, return_cache=True)
            d = q - y
            total += float(np.mean(d * d))
            _, grads = c.backward((2.0 / n) * d, cache, compute_weight_grad=True)
            opt.step(c.params, grads)
            t.polyak_from(c, self.tau)
        self.critic_steps += 1
        return total / 2.0

    def actor_loss_grad(self, obs: np.ndarray) -> Tuple[float, Dict[str, np.ndarray]]:
        """Alg. 1 line 21. Takes no action labels, so no imitation term can enter."""
        n = float(obs.shape[0])
        pi, cache = self.actor.forward_dropout(obs, self.rng)
        x = np.concatenate([obs, pi], axis=-1)
        passes = [c.forward(x, return_cache=True) for c in self.critics]
        qs = np.stack([q for q, _ in passes])
        idx = np.argmin(qs, axis=0)
        weights = np.zeros_like(qs)
        np.put_along_axis(weights, idx[None], 1.0, axis=0)
        d_pi = np.zeros_like(pi)
        for w, (_, c_cache), c in zip(weights, passes, self.critics):
            d_in, _ = c.backward((-1.0 / n) * w, c_cache, compute_weight_grad=False)
            d_pi += d_in[:, self.obs_dim :]
        return float(-np.mean(qs.min(axis=0))), self.actor.backward_dropout(d_pi, cache)

    def actor_step(self, obs: np.ndarray) -> float:
        """Alg. 1 lines 21-22."""
        loss, grads = self.actor_loss_grad(obs)
        self.actor_opt.step(self.actor.params, grads)
        self.actor_target.polyak_from(self.actor, self.tau)
        self.actor_steps += 1
        return loss

    def il_loss_grad(self, obs: np.ndarray, action: np.ndarray) -> Tuple[float, Dict[str, np.ndarray]]:
        """Sec. III squared loss, summed over action axes and averaged over the batch."""
        n = float(obs.shape[0])
        mu, cache = self.il.forward_dropout(obs, self.rng)
        diff = mu - action
        return float(np.mean(np.sum(diff * diff, axis=-1))), self.il.backward_dropout((2.0 / n) * diff, cache)

    def il_step(self, obs: np.ndarray, action: np.ndarray) -> float:
        loss, grads = self.il_loss_grad(obs, action)
        self.il_opt.step(self.il.params, grads)
        self.il_steps += 1
        return loss


def _num_params(net: LayerNormMLP) -> int:
    return int(sum(v.size for v in net.params.values()))


class IBRL(OnlineMethod):
    key = "ibrl"
    citation = "Hu, Mirchandani & Sadigh, 'Imitation Bootstrapped Reinforcement Learning', RSS 2024, arXiv:2311.02198"
    HIDDEN = (128, 128)
    LR = 1e-4
    BATCH = 256
    GAMMA = 0.99
    TAU = 0.01  # rho = 0.99 in Table II
    SIGMA = 0.1
    NOISE_CLIP = 0.3
    BETA = 10.0
    IL_LR = 1e-4
    IL_BATCH = 256
    BC_STEPS = 10_000
    UPDATE_EVERY = 1  # U
    CRITIC_UPDATES = 2  # G
    REPLAY_CAPACITY = 1_000_000

    def __init__(self, warmup_laps: int = 3, selection: str = "soft", dropout: float = 0.5) -> None:
        if int(warmup_laps) < 1:
            raise ValueError("warmup_laps must be at least 1: prior laps are the demonstrations")
        if selection not in ("soft", "greedy"):
            raise ValueError("selection must be 'soft' or 'greedy'")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.warmup_laps = int(warmup_laps)
        self.selection = selection
        self.dropout = float(dropout)

    def begin_run(self, spec, seed):
        super().begin_run(spec, seed)
        self.core = IBRLCore(
            spec.obs_dim,
            spec.act_dim,
            hidden_dims=self.HIDDEN,
            lr=self.LR,
            il_lr=self.IL_LR,
            tau=self.TAU,
            sigma=self.SIGMA,
            noise_clip=self.NOISE_CLIP,
            actor_dropout=self.dropout,
            il_dropout=self.dropout,
            selection=self.selection,
            beta=self.BETA,
            seed=seed,
        )
        self.replay = SimpleReplay(self.REPLAY_CAPACITY, spec.obs_dim, spec.act_dim, seed=seed + 1)
        self.online = False
        self.demo_transitions = 0
        self.online_transitions = 0
        self.bc_loss = float("nan")
        self.bc_train_s = 0.0
        self.last_rl = 0.0
        # Keyed by `self.training`, so frozen deployment numbers stay separate from exploration.
        self.tick_ms: Dict[bool, List[float]] = {True: [], False: []}
        self.il_picks: Dict[bool, int] = {True: 0, False: 0}

    def _train_il(self) -> None:
        """Alg. 1 line 2. The replay holds only demonstrations at this point."""
        t0 = time.perf_counter()
        self.demo_transitions = self.replay.size
        for _ in range(self.BC_STEPS):
            batch = self.replay.sample(self.IL_BATCH)
            self.bc_loss = self.core.il_step(batch["obs"], batch["action"])
        self.bc_train_s = time.perf_counter() - t0
        self.online = True

    def begin_lap(self, lap_idx):
        if not self.online and lap_idx > self.warmup_laps:
            self._train_il()

    def act(self, obs, a_prior, info):
        if not self.online:
            self.last_rl = 0.0
            return np.array(a_prior, dtype=np.float64)
        t0 = time.perf_counter()
        o = np.asarray(obs, dtype=np.float32)
        a_il = self.core.il.forward(o, return_cache=False)
        a_rl = self.core.actor.forward(o, return_cache=False)
        if self.training:
            a_rl = np.clip(a_rl + self.rng.normal(0.0, self.SIGMA, size=self.spec.act_dim), -1.0, 1.0)
        a_rl32 = a_rl.astype(np.float32)
        if self.training and self.selection == "soft":
            use_il = self.core.soft_select_il(o, a_il, a_rl32, self.rng)
        else:
            use_il = self.core.select_il(o, a_il, a_rl32)
        self.tick_ms[self.training].append(1000.0 * (time.perf_counter() - t0))
        self.il_picks[self.training] += int(use_il)
        self.last_rl = 0.0 if use_il else 1.0
        return np.array(a_il if use_il else a_rl, dtype=np.float64)

    def authority(self):
        return self.last_rl

    def observe(self, t):
        if not self.training:
            return
        discount = 0.0 if t.done else self.GAMMA
        self.replay.add(t.obs, t.action, t.reward, t.next_obs, discount)
        if not self.online:
            return
        self.online_transitions += 1
        if self.online_transitions % self.UPDATE_EVERY != 0:
            return
        for _ in range(self.CRITIC_UPDATES):
            batch = self.replay.sample(self.BATCH)
            self.core.critic_step(batch)
        self.core.actor_step(batch["obs"])

    def lap_label(self):
        return "online" if self.online else "warmup"

    def diagnostics(self) -> Dict[str, Any]:
        c = self.core
        critics, actor, il = sum(_num_params(q) for q in c.critic_targets), _num_params(c.actor), _num_params(c.il)
        ticks = self.tick_ms[True] + self.tick_ms[False]
        frozen = self.tick_ms[False]
        return {
            "selection": self.selection,
            "beta": self.BETA if self.selection == "soft" else None,
            "dropout": self.dropout,
            "demo_transitions": self.demo_transitions,
            "online_transitions": self.online_transitions,
            "bc_steps": c.il_steps,
            "bc_final_loss": self.bc_loss,
            "bc_train_s": round(self.bc_train_s, 3),
            "critic_steps": c.critic_steps,
            "actor_steps": c.actor_steps,
            "inference_params": {"critics": critics, "actor": actor, "il": il, "total": critics + actor + il},
            "inference_ms_per_tick": round(float(np.mean(ticks)), 4) if ticks else None,
            "inference_ms_per_tick_frozen": round(float(np.mean(frozen)), 4) if frozen else None,
            "inference_ms_p95_frozen": round(float(np.percentile(frozen, 95)), 4) if frozen else None,
            "il_pick_fraction_train": self.il_picks[True] / len(self.tick_ms[True]) if self.tick_ms[True] else None,
            "il_pick_fraction_frozen": self.il_picks[False] / len(frozen) if frozen else None,
        }
