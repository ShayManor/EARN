"""TD3-BC online fine-tuning (TD3-BC-FT) from Beeson & Montana (2022), arXiv:2211.11802.

The paper has no live prior controller. Prior-controlled laps are the source of its offline dataset,
and the prior takes no part in acting after them.

Fidelity table:

| Element | Status |
| :--- | :--- |
| Offline TD3-BC phase, then Alg. 2 online | SPECIFIED (Sec. 4.2, Alg. 1 first loop, Alg. 2) |
| Actor alone acts online, a = pi(s) + N(0, sigma), sigma = 0.1 | SPECIFIED (Alg. 2, Table 2) |
| New replay buffer online, offline data not reused | SPECIFIED (Sec. 4.2, Sec. 5) |
| No updates during the M prefill interactions, then one update per interaction | SPECIFIED (Alg. 2) |
| alpha decays from 0.4 to 0.2 by kappa per interaction | SPECIFIED (Eq. 2, Alg. 2, Sec. 5) |
| Offline alpha = 0.4 | SPECIFIED (Sec. 5, Table 2) |
| Actor objective Q1_norm(s, pi(s)) - alpha (pi(s) - a)^2 | SPECIFIED (Eq. 4, Sec. 2) |
| Critic target min over two target critics | SPECIFIED (Eq. 3) |
| Polyak targets, tau = 0.005 | SPECIFIED (Eq. 5, Table 2) |
| Adam at 3e-4, batch 256, gamma 0.99, two 256-unit ReLU layers, tanh actor | SPECIFIED (Table 2) |
| Critic-to-actor ratio 2:1, one gradient step = one critic step | SPECIFIED (Table 2, App. A.2) |
| State normalization (s - mu) / (sigma + 1e-3) from the dataset | SPECIFIED (Sec. 2), with the zero-variance row below |
| Dataset source | ADAPTED: `warmup_laps` prior laps replace a D4RL dataset, which this task does not have |
| Offline length | ADAPTED: 1M steps on 1M transitions gives `offline_steps_per_transition=1.0` |
| Decay length N | ADAPTED: 245k per 1M transitions gives `decay_steps_per_transition=0.245` |
| Prefill length M | ADAPTED: 5k per 1M transitions gives `prefill_per_transition=0.005`, floor of 1 |
| After N updates | ADAPTED: Alg. 2 stops at the end of its budget; here the runner sets the budget, so updates continue at alpha_end |
| LayerNorm hidden layers | ADAPTED: Table 2 lists plain ReLU; `LayerNormMLP` is the project's shared network |
| Zero-variance state dimensions | ADAPTED: Sec. 2 would divide by 1e-3. D4RL has no constant dimensions, but prior laps hold vy and its previous action at exactly 0, and any online value there would be multiplied by 1000. Those dimensions use `ZERO_VAR_DIVISOR = 1.0`, chosen from the prior laps' observation spread with no simulator outcome in view. Set it to 1e-3 for the literal formula |
| Policy refinement (Alg. 1 second loop, lambda) | OMITTED: the paper reports FT without it, and lambda needs per-dataset tuning (Sec. 6) |

Choices the paper leaves open, resolved from its cited sources:

- Target noise: Eq. 3 prints clip(pi' + noise, -0.5, 0.5) and calls epsilon a variance. Table 2 lists
  "policy noise 0.2" and "policy noise clipping (-0.5, 0.5)". This module uses TD3's published form
  (Fujimoto et al., 2018), a' = clip(pi'(s') + clip(N(0, 0.2), -0.5, 0.5), -1, 1), with 0.2 as the std.
- Target updates run only on actor steps, as in TD3 Alg. 1. The paper's Alg. 1 and 2 print one combined
  loop, and its Table 2 sets the 2:1 ratio without placing the target update.
- The Q normalizer is mean |Q1(s, pi(s))| over the batch with no gradient, and the BC term averages over
  batch and action axes, as in the TD3-BC reference code (Fujimoto & Gu, 2021).
- Sigma = 0.1 and the target noise apply in normalized action units. D4RL actions span [-1, 1], which
  matches this contract, so `spec.action_scale` is not needed.
- Replay capacity is TD3's 1M. Gradient clipping is off, since no source specifies any.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from rl_sim2real.online.base import OnlineMethod, Transition
from rl_sim2real.online.methods._sac import SimpleReplay
from rl_sim2real.rl.alpha_td3_bc import LayerNormMLP, _AdamOptimizer


class TD3BCCore:
    """TD3 with the Eq. 4 actor objective. `alpha` is passed per step because Alg. 2 decays it."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        lr: float = 3e-4,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        seed: int = 0,
    ) -> None:
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        self.tau = float(tau)
        self.policy_noise, self.noise_clip = float(policy_noise), float(noise_clip)
        self.policy_delay = int(policy_delay)
        self.rng = np.random.default_rng(seed)
        h = tuple(int(x) for x in hidden_dims)
        self.actor = LayerNormMLP(self.obs_dim, h, self.act_dim, tanh_output=True, seed=seed)
        self.critics = [
            LayerNormMLP(self.obs_dim + self.act_dim, h, 1, tanh_output=False, seed=seed + 1 + i) for i in range(2)
        ]
        self.actor_target = self.actor.copy()
        self.critic_targets = [c.copy() for c in self.critics]
        self.actor_opt = _AdamOptimizer(self.actor.params, lr=lr, max_grad_norm=0.0)
        self.critic_opts = [_AdamOptimizer(c.params, lr=lr, max_grad_norm=0.0) for c in self.critics]
        self.critic_steps = 0
        self.actor_steps = 0
        self.last_metrics: Dict[str, float] = {}

    def target_action(self, next_obs: np.ndarray) -> np.ndarray:
        noise = self.rng.standard_normal((next_obs.shape[0], self.act_dim)) * self.policy_noise
        noise = np.clip(noise, -self.noise_clip, self.noise_clip)
        return np.clip(self.actor_target.forward(next_obs, return_cache=False) + noise, -1.0, 1.0).astype(np.float32)

    def bellman_target(self, batch: Dict[str, np.ndarray]) -> np.ndarray:
        """Eq. 3 target, shape `(batch, 1)`. `discount` is 0 at a true termination."""
        next_obs = batch["next_obs"]
        x_next = np.concatenate([next_obs, self.target_action(next_obs)], axis=-1)
        q_next = np.min(np.stack([t.forward(x_next, return_cache=False) for t in self.critic_targets]), axis=0)
        return batch["reward"].reshape(-1, 1) + batch["discount"].reshape(-1, 1) * q_next

    def critic_step(self, batch: Dict[str, np.ndarray]) -> float:
        y = self.bellman_target(batch)
        x = np.concatenate([batch["obs"], batch["action"]], axis=-1)
        n = float(x.shape[0])
        total = 0.0
        for c, opt in zip(self.critics, self.critic_opts):
            q, cache = c.forward(x, return_cache=True)
            d = q - y
            total += float(np.mean(d * d))
            _, grads = c.backward((2.0 / n) * d, cache, compute_weight_grad=True)
            opt.step(c.params, grads)
        return total / 2.0

    def actor_loss_grad(self, obs: np.ndarray, action: np.ndarray, alpha: float):
        """Minimizes the negative of Eq. 4. Returns `(loss, grads, q_scale)`, with `q_scale` held constant."""
        n = float(obs.shape[0])
        pi, cache = self.actor.forward(obs, return_cache=True)
        q, q_cache = self.critics[0].forward(np.concatenate([obs, pi], axis=-1), return_cache=True)
        q_scale = float(np.mean(np.abs(q)))
        d_in, _ = self.critics[0].backward(np.full_like(q, -1.0 / (n * q_scale)), q_cache, compute_weight_grad=False)
        diff = pi - action
        d_pi = d_in[:, self.obs_dim :] + (2.0 * float(alpha) / (n * self.act_dim)) * diff
        _, grads = self.actor.backward(d_pi, cache, compute_weight_grad=True)
        loss = float(-np.mean(q) / q_scale + float(alpha) * np.mean(diff * diff))
        return loss, grads, q_scale

    def update_targets(self) -> None:
        self.actor_target.polyak_from(self.actor, self.tau)
        for t, c in zip(self.critic_targets, self.critics):
            t.polyak_from(c, self.tau)

    def gradient_step(self, batch: Dict[str, np.ndarray], alpha: float) -> Dict[str, float]:
        m = {"critic_loss": self.critic_step(batch)}
        self.critic_steps += 1
        if self.critic_steps % self.policy_delay == 0:
            m["actor_loss"], grads, m["q_scale"] = self.actor_loss_grad(batch["obs"], batch["action"], alpha)
            self.actor_opt.step(self.actor.params, grads)
            self.update_targets()
            self.actor_steps += 1
        self.last_metrics = m
        return m


class RelaxedTD3BC(OnlineMethod):
    key = "relaxed_td3bc"
    citation = "Beeson & Montana, 'Improving TD3-BC: Relaxed Policy Constraint for Offline Learning and Stable Online Fine-Tuning', arXiv:2211.11802 (2022)"
    HIDDEN = (256, 256)
    LR = 3e-4
    BATCH = 256
    GAMMA = 0.99
    TAU = 0.005
    POLICY_NOISE = 0.2
    NOISE_CLIP = 0.5
    POLICY_DELAY = 2
    SIGMA = 0.1
    ALPHA_START = 0.4
    ALPHA_END = 0.2
    STATE_EPS = 1e-3
    ZERO_VAR_DIVISOR = 1.0
    REPLAY_CAPACITY = 1_000_000

    def __init__(
        self,
        warmup_laps: int = 2,
        offline_steps_per_transition: float = 1.0,
        decay_steps_per_transition: float = 0.245,
        prefill_per_transition: float = 0.005,
    ) -> None:
        if int(warmup_laps) < 1:
            raise ValueError("warmup_laps must be at least 1: prior laps are the offline dataset")
        self.warmup_laps = int(warmup_laps)
        self.offline_steps_per_transition = float(offline_steps_per_transition)
        self.decay_steps_per_transition = float(decay_steps_per_transition)
        self.prefill_per_transition = float(prefill_per_transition)

    def begin_run(self, spec, seed):
        super().begin_run(spec, seed)
        self.core = TD3BCCore(
            spec.obs_dim,
            spec.act_dim,
            hidden_dims=self.HIDDEN,
            lr=self.LR,
            tau=self.TAU,
            policy_noise=self.POLICY_NOISE,
            noise_clip=self.NOISE_CLIP,
            policy_delay=self.POLICY_DELAY,
            seed=seed,
        )
        self.online = False
        self.dataset: List[Transition] = []
        self.replay = SimpleReplay(self.REPLAY_CAPACITY, spec.obs_dim, spec.act_dim, seed=seed + 1)
        self.obs_mean = np.zeros(spec.obs_dim)
        self.obs_div = np.ones(spec.obs_dim)
        self.alpha = self.ALPHA_START
        self.kappa = 1.0
        self.dataset_size = 0
        self.offline_steps = 0
        self.decay_steps = 0
        self.prefill_steps = 0
        self.online_transitions = 0
        self.decays_done = 0

    def _normalize(self, obs: np.ndarray) -> np.ndarray:
        return ((np.asarray(obs, dtype=np.float64) - self.obs_mean) / self.obs_div).astype(np.float32)

    def _discount(self, t: Transition) -> float:
        return 0.0 if t.done else self.GAMMA

    def _pretrain(self) -> None:
        """Offline TD3-BC on the prior laps at constant alpha, then set up Alg. 2."""
        n = len(self.dataset)
        obs = np.stack([t.obs for t in self.dataset])
        sigma = obs.std(axis=0)
        self.obs_mean = obs.mean(axis=0)
        self.obs_div = np.where(sigma > 1e-8, sigma + self.STATE_EPS, self.ZERO_VAR_DIVISOR)
        offline = SimpleReplay(n, self.spec.obs_dim, self.spec.act_dim, seed=self.seed + 2)
        for t in self.dataset:
            offline.add(self._normalize(t.obs), t.action, t.reward, self._normalize(t.next_obs), self._discount(t))

        self.dataset_size = n
        self.offline_steps = int(round(self.offline_steps_per_transition * n))
        self.decay_steps = max(1, int(round(self.decay_steps_per_transition * n)))
        self.prefill_steps = max(1, int(round(self.prefill_per_transition * n)))
        self.kappa = float(np.exp(np.log(self.ALPHA_END / self.ALPHA_START) / self.decay_steps))  # Eq. 2
        for _ in range(self.offline_steps):
            self.core.gradient_step(offline.sample(self.BATCH), self.ALPHA_START)
        self.dataset = []
        self.online = True

    def begin_lap(self, lap_idx):
        if not self.online and lap_idx > self.warmup_laps:
            self._pretrain()

    def act(self, obs, a_prior, info):
        if not self.online:
            return np.array(a_prior, dtype=np.float64)
        a = np.asarray(self.core.actor.forward(self._normalize(obs), return_cache=False), dtype=np.float64)
        if self.training:
            a = a + self.rng.normal(0.0, self.SIGMA, size=self.spec.act_dim)
        return np.clip(a, -1.0, 1.0)

    def authority(self):
        return 1.0 if self.online else 0.0

    def observe(self, t):
        if not self.training:
            return
        if not self.online:
            self.dataset.append(t)
            return
        self.replay.add(self._normalize(t.obs), t.action, t.reward, self._normalize(t.next_obs), self._discount(t))
        self.online_transitions += 1
        if self.online_transitions <= self.prefill_steps:
            return
        self.core.gradient_step(self.replay.sample(self.BATCH), self.alpha)
        if self.decays_done < self.decay_steps:
            self.decays_done += 1
            self.alpha = self.ALPHA_START * self.kappa ** self.decays_done

    def lap_label(self):
        return "online" if self.online else "warmup"

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "dataset_size": self.dataset_size,
            "offline_steps": self.offline_steps,
            "decay_steps": self.decay_steps,
            "prefill_steps": self.prefill_steps,
            "kappa": self.kappa,
            "alpha": self.alpha,
            "critic_steps": self.core.critic_steps,
            "actor_steps": self.core.actor_steps,
            "online_transitions": self.online_transitions,
        }
