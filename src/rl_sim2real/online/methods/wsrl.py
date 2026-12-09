"""Warm-start RL (Zhou et al., ICLR 2025, arXiv:2412.07762): offline pre-training, frozen-policy warmup, online SAC.

Fidelity table. "Code" means github.com/zhouzypaul/wsrl, the authors' release named in App. I, consulted
only where the paper leaves a detail open. Paths: wsrl/agents/{sac,cql}.py, experiments/configs/.

Element                               Status
------------------------------------  ----------------------------------------------------------------
Offline pre-training, then online     SPECIFIED Alg. 1. Pre-training runs once, at the end of the last
  fine-tuning from the same networks    demonstration lap, and blocks that lap boundary.
Offline algorithm: CQL                SPECIFIED App. B: datasets with dense rewards and no terminal state
                                        have no ground-truth return-to-go, so WSRL pre-trains with CQL
                                        there, not CalQL. This task matches that description.
CQL regularizer weight alpha = 5      SPECIFIED App. I, Mujoco locomotion.
CQL regularizer form                  From Code (`_get_cql_q_diff`), the paper defers to CQL [29]:
                                        logsumexp over 10 uniform, 10 pi(s), 10 pi(s') actions, importance
                                        corrected, minus Q(s, a). Temperature 1. Max-target backup over 10
                                        sampled next actions.
CQL on the 10-critic ensemble         From Code (`add_redq_config`): TD on all 10, regularizer on a random
                                        2 per step, so networks load directly into online SAC.
Warmup phase                          SPECIFIED Alg. 1: for step <= K the frozen pi_pre acts and data goes
                                        to an empty buffer with no updates. Code samples the stochastic
                                        policy here, and so does this module.
No offline data retained              SPECIFIED Alg. 1: R starts empty; the dataset is dropped after
                                        pre-training.
UTD M = 4, actor delay 4              SPECIFIED Sec. 4, App. I, Alg. 1: M critic updates per step, then one
                                        actor update on Batch_1 u ... u Batch_M. Code samples 1024 and
                                        splits it the same way.
Target Polyak step                    From Code: once per critic update, tau = 5e-3, none after the actor.
10 Q, min over a random 2 in target   SPECIFIED App. I. Drawn without replacement as REDQ [6] defines it;
                                        Code draws with replacement.
Layer norm in actor and critic        SPECIFIED Sec. 4, App. M.
Learning rates, batch, discount       SPECIFIED App. I: actor 1e-4, critic 3e-4, temperature 1e-4, batch
                                        256, gamma 0.99. Optimizer state kept across pre-training.
No entropy in the TD target           From Code (`backup_entropy = False`), offline and online.
Actor objective                       From Code: min over all 10 critics. RLPD, which App. I cites, uses
                                        the mean; Code is taken as the closer record of WSRL.
Network 256x256                       From Code (`locomotion_wsrl`); the paper does not list it.
Target entropy -act_dim, init temp 1  From Code.
Replay capacity 2e6                   From Code.
Reward scale 1, no bias               SPECIFIED App. I, dense-reward locomotion.
Offline dataset                       ADAPTED: `warmup_laps` laps with the prior acting, the same laps our
                                        method uses, replace a D4RL dataset. One deterministic policy gives
                                        one action per state, narrower than the paper's mixed datasets.
                                        The CQL penalty has no data off that action manifold and the laps
                                        hold no crash transitions, so pi_pre can at best resemble the prior
                                        and the critic starts uninformed about faster or crashing behavior.
Offline step count                    ADAPTED: `offline_updates_per_transition` * |D|, default 1.0, from
                                        App. I AntMaze (1M steps) on D4RL's roughly 1M-transition datasets.
                                        The paper's absolute counts assume far larger datasets.
Warmup length K                       ADAPTED: `warmup_per_offline_update` * offline steps, default 0.25,
                                        from App. I Adroit (K = 5k, 20k offline steps), the published run
                                        nearest this offline scale. On Spot K is under one lap, shorter
                                        than the "few rollouts" of Sec. 4; Fig. 19 reports that short
                                        warmups sometimes hurt.
No minimum buffer size                ADAPTED: Alg. 1 only. Code also waits for one full batch (1024),
                                        which would override K here. Batches sample with replacement.
Temperature optimizer                 ADAPTED, inherited from `SACCore`: SGD on log-temperature at the
                                        paper's rate. Code uses Adam on a constrained multiplier.
Network initialization, order         ADAPTED, inherited from `SACCore`/`LayerNormMLP`. Offline critic,
                                        actor, and temperature update in sequence; Code does so jointly.
Edge variant                          ADAPTED, off by default: `edge=True` gives 128x128 and M = 2, for
                                        hardware that cannot run 256x256 at M = 4 inside a 50 ms tick.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from rl_sim2real.online.base import OnlineMethod, Transition
from rl_sim2real.online.methods._sac import SACCore, SimpleReplay


def cql_regularizer(
    q_pred: np.ndarray, q_ood: np.ndarray, log_density: np.ndarray, temp: float = 1.0
) -> Tuple[float, np.ndarray, np.ndarray]:
    """E[temp * logsumexp((Q(s, a_j) - log p(a_j)) / temp) - Q(s, a)], with gradients in the Q values."""
    n = q_pred.shape[0]
    z = (q_ood - log_density) / temp
    peak = np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z - peak)
    total = np.sum(exp_z, axis=1, keepdims=True)
    lse = temp * (peak + np.log(total))
    return float(np.mean(lse[:, 0] - q_pred)), np.full(n, -1.0 / n), exp_z / total / n


def critic_loss_and_grads(
    critic,
    x: np.ndarray,
    y: np.ndarray,
    num_critics: int,
    alpha: float = 0.0,
    num_regularized: int = 1,
    x_ood: Optional[np.ndarray] = None,
    log_density: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """One member's share of (1/E) sum_i MSE_i + (alpha/|S|) sum_{i in S} R_i. `x_ood` is None outside S."""
    n = x.shape[0]
    inp = x if x_ood is None else np.concatenate([x, x_ood], axis=0)
    out, cache = critic.forward(inp, return_cache=True)
    d = out[:n] - y
    loss = float(np.mean(d * d)) / num_critics
    dout = (2.0 / (n * num_critics)) * d
    if x_ood is not None:
        w = alpha / num_regularized
        reg, dq, dq_ood = cql_regularizer(out[:n, 0], out[n:, 0].reshape(n, -1), log_density)
        loss += w * reg
        dout = np.concatenate([dout + w * dq[:, None], w * dq_ood.reshape(-1, 1)], axis=0)
    _, grads = critic.backward(dout.astype(np.float32), cache, compute_weight_grad=True)
    return loss, grads


class WSRLCore(SACCore):
    """`SACCore` with the WSRL learning rates, an entropy-free TD target, CQL steps, and the high-UTD tick."""

    def __init__(self, *args, actor_lr: float = 1e-4, temp_lr: float = 1e-4, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.actor_opt.lr = float(actor_lr)
        self._ent_lr = float(temp_lr)

    def _subset_min(self, x_next: np.ndarray) -> np.ndarray:
        ids = self.rng.choice(self.num_critics, size=self.target_subset, replace=False)
        return np.min(np.stack([self.targets[i].forward(x_next, return_cache=False) for i in ids]), axis=0)

    def td_target(self, batch: Dict[str, np.ndarray]) -> np.ndarray:
        rew, disc = batch["reward"].reshape(-1, 1), batch["discount"].reshape(-1, 1)
        next_obs = batch["next_obs"]
        next_a, _, _ = self._sample(*self._dist(next_obs)[:2])
        return rew + disc * self._subset_min(np.concatenate([next_obs, next_a], axis=-1))

    def max_backup_target(self, batch: Dict[str, np.ndarray], n_actions: int) -> np.ndarray:
        """r + gamma * max_j min_{i in subset} Q'_i(s', a_j), with a_j ~ pi(s')."""
        rew, disc = batch["reward"].reshape(-1, 1), batch["discount"].reshape(-1, 1)
        n = rew.shape[0]
        next_obs = np.repeat(batch["next_obs"], n_actions, axis=0)
        next_a, _, _ = self._sample(*self._dist(next_obs)[:2])
        q = self._subset_min(np.concatenate([next_obs, next_a], axis=-1)).reshape(n, n_actions)
        return rew + disc * np.max(q, axis=1, keepdims=True)

    def _policy_samples(self, obs: np.ndarray, n_actions: int) -> Tuple[np.ndarray, np.ndarray]:
        n = obs.shape[0]
        a, logp, _ = self._sample(*self._dist(np.repeat(obs, n_actions, axis=0))[:2])
        return a, logp.reshape(n, n_actions)

    def cql_critic_step(self, batch: Dict[str, np.ndarray], alpha: float, n_actions: int) -> float:
        obs, next_obs = batch["obs"], batch["next_obs"]
        n = obs.shape[0]
        y = self.max_backup_target(batch, n_actions)
        rand_a = self.rng.uniform(-1.0, 1.0, size=(n * n_actions, self.act_dim)).astype(np.float32)
        cur_a, cur_logp = self._policy_samples(obs, n_actions)
        next_a, next_logp = self._policy_samples(next_obs, n_actions)
        rand_logp = np.full((n, n_actions), self.act_dim * np.log(0.5), dtype=np.float32)
        log_density = np.concatenate([rand_logp, cur_logp, next_logp], axis=1)
        x_ood = np.concatenate(
            [np.repeat(obs, 3 * n_actions, axis=0), np.concatenate([rand_a, cur_a, next_a], axis=0)[self._ood_order(n, n_actions)]],
            axis=-1,
        )
        x = np.concatenate([obs, batch["action"]], axis=-1)
        regularized = set(self.rng.choice(self.num_critics, size=self.target_subset, replace=False).tolist())
        total = 0.0
        for i, (c, opt) in enumerate(zip(self.critics, self.critic_opts)):
            reg = i in regularized
            loss, grads = critic_loss_and_grads(
                c,
                x,
                y,
                self.num_critics,
                alpha=alpha,
                num_regularized=self.target_subset,
                x_ood=x_ood if reg else None,
                log_density=log_density if reg else None,
            )
            total += loss
            opt.step(c.params, grads)
        return total

    @staticmethod
    def _ood_order(n: int, n_actions: int) -> np.ndarray:
        """Maps stacked [rand, current, next] blocks, each `n * n_actions`, to per-state order."""
        return np.arange(3 * n * n_actions).reshape(3, n, n_actions).transpose(1, 0, 2).reshape(-1)

    def critic_step(self, batch: Dict[str, np.ndarray]) -> float:
        y = self.td_target(batch)
        x = np.concatenate([batch["obs"], batch["action"]], axis=-1)
        total = 0.0
        for c, opt in zip(self.critics, self.critic_opts):
            loss, grads = critic_loss_and_grads(c, x, y, self.num_critics)
            total += loss
            opt.step(c.params, grads)
        return total

    def offline_step(self, batch: Dict[str, np.ndarray], alpha: float, n_actions: int) -> None:
        self.cql_critic_step(batch, alpha, n_actions)
        self.update_targets()
        self.actor_step(batch["obs"])
        self.grad_steps += 1

    def high_utd_step(self, batch: Dict[str, np.ndarray], utd: int) -> None:
        """Alg. 1: `utd` critic updates on equal chunks of `batch`, then one actor update on all of it."""
        chunks = np.array_split(np.arange(batch["obs"].shape[0]), utd)
        for idx in chunks:
            self.critic_step({k: v[idx] for k, v in batch.items()})
            self.update_targets()
            self.grad_steps += 1
        self.actor_step(batch["obs"])


class WSRL(OnlineMethod):
    key = "wsrl"
    citation = "WSRL (Zhou et al., ICLR 2025, arXiv:2412.07762)"

    NUM_CRITICS = 10
    TARGET_SUBSET = 2
    GAMMA = 0.99
    TAU = 5e-3
    ACTOR_LR = 1e-4
    CRITIC_LR = 3e-4
    TEMP_LR = 1e-4
    CQL_N_ACTIONS = 10

    def __init__(
        self,
        warmup_laps: int = 3,
        offline_updates_per_transition: float = 1.0,
        warmup_per_offline_update: float = 0.25,
        cql_alpha: float = 5.0,
        utd: int = 4,
        batch_size: int = 256,
        replay_size: int = int(2e6),
        hidden_dims: Sequence[int] = (256, 256),
        edge: bool = False,
    ) -> None:
        """`warmup_laps` counts prior demonstration laps, the name shared with other methods. The
        paper's warmup K is `warmup_per_offline_update` times the offline step count."""
        if int(warmup_laps) < 1:
            raise ValueError("warmup_laps must be at least 1: prior laps are the offline dataset")
        self.warmup_laps = int(warmup_laps)
        self.offline_updates_per_transition = float(offline_updates_per_transition)
        self.warmup_per_offline_update = float(warmup_per_offline_update)
        self.cql_alpha = float(cql_alpha)
        self.edge = bool(edge)
        self.utd = 2 if self.edge else int(utd)
        self.hidden_dims = (128, 128) if self.edge else tuple(hidden_dims)
        self.batch_size = int(batch_size)
        self.replay_size = int(replay_size)

    def begin_run(self, spec, seed):
        super().begin_run(spec, seed)
        self.core = WSRLCore(
            spec.obs_dim,
            spec.act_dim,
            hidden_dims=self.hidden_dims,
            lr=self.CRITIC_LR,
            tau=self.TAU,
            num_critics=self.NUM_CRITICS,
            target_subset=self.TARGET_SUBSET,
            target_entropy=-float(spec.act_dim),
            actor_mean_q=False,
            actor_lr=self.ACTOR_LR,
            temp_lr=self.TEMP_LR,
            seed=seed,
        )
        self.dataset: Optional[List[Tuple[Any, ...]]] = []
        self.dataset_size = 0
        self.replay = SimpleReplay(self.replay_size, spec.obs_dim, spec.act_dim, seed=seed + 1)
        self.pretrained = False
        self.offline_steps = 0
        self.warmup_steps = 0
        self.online_steps = 0
        self.offline_wall_s = 0.0
        self._update_s: List[float] = []
        self._act_s: List[float] = []

    def act(self, obs, a_prior, info):
        t0 = time.perf_counter()
        if not self.pretrained:
            a = np.asarray(a_prior, dtype=np.float64)
        elif self.training:
            a = np.asarray(self.core.sample_action(obs), dtype=np.float64)
        else:
            a = np.asarray(self.core.mean_action(obs), dtype=np.float64)
        if self.pretrained and self.training:
            self._act_s.append(time.perf_counter() - t0)
        return a

    def authority(self):
        return 1.0 if self.pretrained else 0.0

    def observe(self, t: Transition) -> None:
        discount = 0.0 if t.done else self.GAMMA
        if not self.pretrained:
            self.dataset.append((t.obs, t.action, t.reward, t.next_obs, discount))
            return
        self.replay.add(t.obs, t.action, t.reward, t.next_obs, discount)
        self.online_steps += 1
        if self.online_steps > self.warmup_steps:
            t0 = time.perf_counter()
            self.core.high_utd_step(self.replay.sample(self.utd * self.batch_size), self.utd)
            self._update_s.append(time.perf_counter() - t0)

    def end_lap(self, summary: Dict[str, Any]) -> None:
        if not self.pretrained and summary["lap"] >= self.warmup_laps:
            self._pretrain()

    def _pretrain(self) -> None:
        t0 = time.perf_counter()
        self.dataset_size = len(self.dataset)
        offline = SimpleReplay(self.dataset_size, self.spec.obs_dim, self.spec.act_dim, seed=self.seed + 2)
        for row in self.dataset:
            offline.add(*row)
        self.offline_steps = int(round(self.offline_updates_per_transition * self.dataset_size))
        self.warmup_steps = int(round(self.warmup_per_offline_update * self.offline_steps))
        for _ in range(self.offline_steps):
            self.core.offline_step(offline.sample(self.batch_size), self.cql_alpha, self.CQL_N_ACTIONS)
        self.dataset = None
        self.pretrained = True
        self.offline_wall_s = time.perf_counter() - t0

    def lap_label(self) -> str:
        if not self.pretrained:
            return "demo"
        return "warmup" if self.online_steps <= self.warmup_steps else "online"

    def diagnostics(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "dataset_size": self.dataset_size,
            "offline_steps": self.offline_steps,
            "offline_wall_s": round(self.offline_wall_s, 2),
            "warmup_steps": self.warmup_steps,
            "online_steps": self.online_steps,
            "utd": self.utd,
            "hidden_dims": list(self.hidden_dims),
            "critic_updates": self.core.grad_steps,
            "entropy_coef": self.core.ent,
        }
        ticks = 1e3 * np.asarray(self._update_s, dtype=np.float64)
        if ticks.size:
            out.update(
                update_tick_ms_p50=round(float(np.percentile(ticks, 50)), 2),
                update_tick_ms_p95=round(float(np.percentile(ticks, 95)), 2),
                update_tick_ms_max=round(float(np.max(ticks)), 2),
                updates_over_50ms=round(float(np.mean(ticks > 50.0)), 4),
            )
        if self._act_s:
            out["act_ms_p50"] = round(1e3 * float(np.median(self._act_s)), 3)
        return out
