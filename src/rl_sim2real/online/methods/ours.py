"""Coupled alpha handover: one lap-indexed schedule `a_k` drives action blending, the critic target, and BC.

There is no paper. The specification is AGENTS.md section 2.2 and Figure 3 of
docs/2026-11-04-a27-literature-and-paper-plan.md. The plan's alpha is prior authority and AGENTS.md's
is RL authority; `a_k` here is RL authority everywhere.

Fidelity table:

| Element                                            | Status                                                  |
| -------------------------------------------------- | ------------------------------------------------------- |
| u = (1 - a_k) u_prior + a_k pi(o, a_k)             | SPECIFIED (AGENTS 2.2 mechanism 1)                      |
| a_k constant within a lap, stepped in `begin_lap`  | SPECIFIED (plan Fig. 3 latch gate)                      |
| a_k = clip((k - W) / max(1, R), 0, 1), k from 1    | ADAPTED: spec says only "linear"; same formula as the   |
|                                                    | hardware runner, controllers.py. W=2, R=2: 0, 0, .5, 1  |
| Alpha conditioning through the trailing obs dim    | SPECIFIED (plan Fig. 3), carried by `context()`         |
| Actor: plain LayerNormMLP, tanh output, no prior   | SPECIFIED (residual_prior=False); no feedforward, gain  |
| structure                                          | schedule, or hand-written target action                 |
| Critic target at (1 - a_i) u_prior(s') + a_i pi'   | SPECIFIED (AGENTS 2.2 mechanism 2), with a_i the        |
|                                                    | transition's alpha and u_prior(s') from `next_a_prior`  |
| Target noise on pi' before blending                | ADAPTED: spec gives scale only; placed where exploration|
|                                                    | goes, so the a=0 target is exactly the prior            |
| Clipped double-Q, gamma .98, tau .01, noise .08/.2 | SPECIFIED (AlphaTD3BC defaults)                         |
| Actor loss -a_i Q(o, pi, a_i)/Q_scale              | SPECIFIED (AGENTS 2.2, plan Fig. 3). Q is read at pi    |
|   + lambda_BC (1 - a_i) ||pi - u_prior||^2         | while the critic trains on applied blended actions      |
| Q_scale = max(mean |Q1(o, u_prior)|, 1), no grad   | ADAPTED: spec names Q_scale only; AlphaTD3BC definition |
| Actor updated every gradient step (no TD3 delay)   | ADAPTED: AlphaTD3BC behavior                            |
| lambda_BC 2.5, lr 3e-4, batch 64, hidden 128x128   | SPECIFIED (AlphaTD3BC defaults)                         |
| update_every 4, 2 grad steps, min replay 100       | SPECIFIED (AlphaTD3BC defaults)                         |
| Replay 20000, 50% uniform + 50% last 500           | SPECIFIED (plan Fig. 3, AlphaTD3BC defaults); own class |
|                                                    | because `next_a_prior` must be stored                   |
| Exploration N(0, 0.1) on pi before blending, a > 0 | ADAPTED: design choice under the TD3 convention; the    |
|                                                    | specification gives no exploration rule                 |
| lap_aligned: acting weights change in `begin_lap`  | SPECIFIED (AGENTS 2.2 mechanism 3)                      |
| continuous_hard: copy after every update           | SPECIFIED (AGENTS 2.1, plan Fig. 5)                     |
| continuous_polyak: beta .15 every tick             | SPECIFIED (plan Fig. 5, AGENTS 2.1 "every step")        |
| Corridor safety shield in the action path          | ADAPTED: omitted; the harness treats a violation as a   |
|                                                    | terminal crash for every method                         |
| Eval a = fixed_alpha if set, else latest a_k       | SPECIFIED (AGENTS 2.2 runtime dial)                     |
| Eval weights are the current acting weights        | ADAPTED: acting weights change only in `begin_lap`, so  |
|                                                    | lap_aligned eval at lap k excludes lap k's learning     |
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from rl_sim2real.online.base import OnlineMethod
from rl_sim2real.rl.alpha_td3_bc import LayerNormMLP, _AdamOptimizer
from rl_sim2real.online.methods.cheq import weight_from_uncertainty

SYNC_MODES = ("lap_aligned", "continuous_hard", "continuous_polyak")


class CoupledReplay:
    """Combined replay (half uniform, half recent) that also stores `next_a_prior` and alpha."""

    def __init__(self, capacity: int, recent_window: int, obs_dim: int, act_dim: int, seed: int = 0) -> None:
        self.capacity = int(capacity)
        self.recent_window = int(recent_window)
        self.obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.action = np.zeros((self.capacity, act_dim), np.float32)
        self.a_prior = np.zeros((self.capacity, act_dim), np.float32)
        self.next_a_prior = np.zeros((self.capacity, act_dim), np.float32)
        self.reward = np.zeros(self.capacity, np.float32)
        self.done = np.zeros(self.capacity, np.float32)
        self.alpha = np.zeros(self.capacity, np.float32)
        self.ptr = self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, a_prior, reward, next_obs, next_a_prior, done, alpha) -> None:
        i = self.ptr
        self.obs[i], self.action[i], self.a_prior[i] = obs, action, a_prior
        self.reward[i], self.next_obs[i], self.next_a_prior[i] = reward, next_obs, next_a_prior
        self.done[i], self.alpha[i] = float(done), alpha
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def spread_penalty(self, n: int, penalty: float, available: int) -> None:
        """Charge up to `n - 1` steps before the newest one by `(n - j) / n * penalty`, for j steps back."""
        last = (self.ptr - 1) % self.capacity
        for j in range(1, min(n, available)):
            self.reward[(last - j) % self.capacity] -= (n - j) / n * penalty

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        n_full = int(batch_size) // 2
        idx_full = self.rng.integers(0, self.size, size=n_full)
        window = min(self.size, self.recent_window)
        offsets = self.rng.integers(1, window + 1, size=int(batch_size) - n_full)
        idx = np.concatenate([idx_full, (self.ptr - offsets) % self.capacity])
        return {
            "obs": self.obs[idx],
            "action": self.action[idx],
            "a_prior": self.a_prior[idx],
            "reward": self.reward[idx, None],
            "next_obs": self.next_obs[idx],
            "next_a_prior": self.next_a_prior[idx],
            "done": self.done[idx, None],
            "alpha": self.alpha[idx, None],
        }


class CoupledLearner:
    """TD3-style learner whose target and actor loss are coupled to each transition's alpha."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims=(128, 128),
        lr: float = 3e-4,
        gamma: float = 0.98,
        tau: float = 0.01,
        policy_noise: float = 0.08,
        noise_clip: float = 0.20,
        lambda_bc: float = 2.5,
        seed: int = 0,
        actor_lr: Optional[float] = None,
        policy_delay: int = 1,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.policy_delay = max(1, int(policy_delay))
        self.gamma, self.tau = float(gamma), float(tau)
        self.policy_noise, self.noise_clip = float(policy_noise), float(noise_clip)
        self.lambda_bc = float(lambda_bc)
        self.rng = np.random.default_rng(seed + 4)
        self.actor = LayerNormMLP(obs_dim, hidden_dims, act_dim, tanh_output=True, seed=seed)
        self.critic1 = LayerNormMLP(obs_dim + act_dim, hidden_dims, 1, tanh_output=False, seed=seed + 1)
        self.critic2 = LayerNormMLP(obs_dim + act_dim, hidden_dims, 1, tanh_output=False, seed=seed + 2)
        self.actor_target = self.actor.copy()
        self.critic1_target = self.critic1.copy()
        self.critic2_target = self.critic2.copy()
        self.actor_opt = _AdamOptimizer(self.actor.params, lr=lr if actor_lr is None else actor_lr)
        self.critic1_opt = _AdamOptimizer(self.critic1.params, lr=lr)
        self.critic2_opt = _AdamOptimizer(self.critic2.params, lr=lr)
        self.grad_steps = 0
        self.last_metrics: Dict[str, float] = {}

    def target_action(self, next_obs: np.ndarray, next_a_prior: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """`(1 - a) u_prior(s') + a (pi'(s') + clipped noise)`, the next-step blended action."""
        pi = self.actor_target.forward(next_obs, return_cache=False)
        noise = np.clip(self.rng.normal(0.0, self.policy_noise, size=pi.shape), -self.noise_clip, self.noise_clip)
        pi = np.clip(pi + noise, -1.0, 1.0)
        return np.clip((1.0 - alpha) * next_a_prior + alpha * pi, -1.0, 1.0)

    def td_target(self, batch: Dict[str, np.ndarray]) -> np.ndarray:
        next_a = self.target_action(batch["next_obs"], batch["next_a_prior"], batch["alpha"])
        x = np.concatenate([batch["next_obs"], next_a], axis=-1)
        q_next = np.minimum(
            self.critic1_target.forward(x, return_cache=False),
            self.critic2_target.forward(x, return_cache=False),
        )
        return batch["reward"] + self.gamma * (1.0 - batch["done"]) * q_next

    def critic_loss_grads(self, batch: Dict[str, np.ndarray], target: np.ndarray):
        """Returns `(loss, grads1, grads2)` for the summed MSE of both critics at the applied action."""
        x = np.concatenate([batch["obs"], batch["action"]], axis=-1)
        n = float(x.shape[0])
        q1, c1 = self.critic1.forward(x, return_cache=True)
        q2, c2 = self.critic2.forward(x, return_cache=True)
        d1, d2 = q1 - target, q2 - target
        _, grads1 = self.critic1.backward((2.0 / n) * d1, c1, compute_weight_grad=True)
        _, grads2 = self.critic2.backward((2.0 / n) * d2, c2, compute_weight_grad=True)
        return float(np.mean(d1 * d1 + d2 * d2)), grads1, grads2

    def q_scale(self, batch: Dict[str, np.ndarray]) -> float:
        x = np.concatenate([batch["obs"], batch["a_prior"]], axis=-1)
        return max(float(np.mean(np.abs(self.critic1.forward(x, return_cache=False)))), 1.0)

    def actor_loss_grads(self, batch: Dict[str, np.ndarray]):
        """`mean[-a Q1(o, pi)/Q_scale + lambda_BC (1 - a) ||pi - u_prior||^2]`. Returns `(loss, grads)`."""
        obs, a_prior, alpha = batch["obs"], batch["a_prior"], batch["alpha"]
        n = float(obs.shape[0])
        scale = self.q_scale(batch)
        pi, actor_cache = self.actor.forward(obs, return_cache=True)
        q, critic_cache = self.critic1.forward(np.concatenate([obs, pi], axis=-1), return_cache=True)
        diff = pi - a_prior
        loss = float(np.mean(-alpha * q / scale + self.lambda_bc * (1.0 - alpha) * np.sum(diff * diff, axis=-1, keepdims=True)))
        d_in, _ = self.critic1.backward(-alpha / (n * scale), critic_cache, compute_weight_grad=False)
        d_pi = d_in[:, self.obs_dim :] + (2.0 * self.lambda_bc / n) * (1.0 - alpha) * diff
        _, grads = self.actor.backward(d_pi, actor_cache, compute_weight_grad=True)
        return loss, grads

    def il_step(self, obs: np.ndarray, a_prior: np.ndarray) -> float:
        """One imitation step on the actor alone, with the alpha input sampled uniformly on [0, 1]."""
        x = np.array(obs, copy=True)
        x[:, -1] = self.rng.uniform(0.0, 1.0, size=x.shape[0])
        pi, cache = self.actor.forward(x, return_cache=True)
        diff = pi - a_prior
        _, grads = self.actor.backward((2.0 / float(x.shape[0])) * diff, cache, compute_weight_grad=True)
        self.actor_opt.step(self.actor.params, grads)
        return float(np.mean(np.sum(diff * diff, axis=-1)))

    def gradient_step(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        critic_loss, grads1, grads2 = self.critic_loss_grads(batch, self.td_target(batch))
        self.critic1_opt.step(self.critic1.params, grads1)
        self.critic2_opt.step(self.critic2.params, grads2)
        actor_loss = 0.0
        if self.grad_steps % self.policy_delay == 0:
            actor_loss, grads = self.actor_loss_grads(batch)
            self.actor_opt.step(self.actor.params, grads)
            self.actor_target.polyak_from(self.actor, self.tau)
        self.critic1_target.polyak_from(self.critic1, self.tau)
        self.critic2_target.polyak_from(self.critic2, self.tau)
        self.grad_steps += 1
        self.last_metrics = {"critic_loss": critic_loss, "actor_loss": actor_loss}
        return self.last_metrics


class CoupledAlphaHandover(OnlineMethod):
    key = "ours"
    citation = "Coupled alpha handover (this project)"
    BATCH_SIZE = 64
    UPDATE_EVERY = 4
    GRAD_STEPS = 2
    MIN_REPLAY = 100
    REPLAY_CAPACITY = 20000
    RECENT_WINDOW = 500
    BETA_SYNC = 0.15
    PROGRESS_LAMBDA = 10.0
    CRASH_PENALTY = 10.0

    def __init__(
        self,
        warmup_laps: int = 2,
        ramp_laps: int = 2,
        sync_mode: str = "lap_aligned",
        fixed_alpha: Optional[float] = None,
        exploration_std: float = 0.1,
        il_epochs: int = 0,
        gated_alpha: bool = False,
        gamma: float = 0.98,
        batch_size: Optional[int] = None,
        grad_steps: Optional[int] = None,
        actor_lr: Optional[float] = None,
        policy_delay: int = 1,
        update_every: Optional[int] = None,
        tau: float = 0.01,
        reward_mode: str = "env",
        sync_phase: float = 0.0,
        crash_spread_steps: int = 0,
        crash_spread_penalty: float = 25.0,
        latch_full_alpha: bool = False,
        il_lr: Optional[float] = None,
        gate_crash_step: float = 2.0,
        hidden_dims=(128, 128),
        recent_window: Optional[int] = None,
        alpha_every_s: Optional[float] = None,
        alpha_source: str = "gate",
        unc_critics: int = 5,
        unc_relative: bool = False,
    ) -> None:
        # With `unc_relative`, the ensemble spread is divided by max(|mean Q|, 1) before CHEQ's map, which makes the
        # paper thresholds independent of this task's reward scale.
        self.unc_relative = bool(unc_relative)
        # "uncertainty" sets alpha every tick after warmup from the spread of an extra critic ensemble, with CHEQ's
        # map (cheq.weight_from_uncertainty, paper constants); the ensemble only measures, it never trains the actor.
        if alpha_source not in ("gate", "uncertainty"):
            raise ValueError(f"unknown alpha_source {alpha_source!r}")
        self.alpha_source = alpha_source
        self.unc_critics = int(unc_critics)
        # With gated alpha, raise the gate every `alpha_every_s` seconds of driving after warmup, by one ramp step per
        # lap of progress made since the last raise. A crash still lowers it at the lap end. None raises once per lap.
        self.alpha_every_s = None if alpha_every_s is None else float(alpha_every_s)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        # Half of each batch comes from the last `recent_window` transitions; the replay capacity samples uniformly.
        if recent_window is not None:
            self.RECENT_WINDOW = int(recent_window)
        # With gated alpha, a crash lowers the gate by this many ramp steps; a completed lap raises it by one.
        self.gate_crash_step = float(gate_crash_step)
        # Actor learning rate during the imitation stage only; None keeps `actor_lr`.
        self.il_lr = il_lr
        # With gated alpha, stay at full authority once it is first reached, even after a crash.
        self.latch_full_alpha = bool(latch_full_alpha)
        # HDRA-style (Hildisch et al., 2025): a crash also charges the steps leading up to it, linearly
        # decaying over `crash_spread_steps`, stopping at the lap start. The crash step keeps its env reward.
        self.crash_spread_steps = int(crash_spread_steps)
        self.crash_spread_penalty = float(crash_spread_penalty)
        if reward_mode not in ("env", "progress"):
            raise ValueError(f"unknown reward_mode {reward_mode!r}")
        self.tau = float(tau)
        self.reward_mode = reward_mode
        # Lap fraction where acting weights and alpha change; 0.0 is the lap boundary.
        self.sync_phase = float(sync_phase)
        if update_every is not None:
            self.UPDATE_EVERY = int(update_every)
        if sync_mode not in SYNC_MODES:
            raise ValueError(f"sync_mode must be one of {SYNC_MODES}, got {sync_mode!r}")
        self.warmup_laps = int(warmup_laps)
        self.ramp_laps = int(ramp_laps)
        self.sync_mode = sync_mode
        self.fixed_alpha = None if fixed_alpha is None else float(fixed_alpha)
        self.exploration_std = float(exploration_std)
        # Imitation of the prior at every alpha, run once between warmup and the first ramp lap.
        self.il_epochs = int(il_epochs)
        # Alpha rises one ramp step after a completed lap and falls two after a failed one.
        self.gated_alpha = bool(gated_alpha)
        self.a_gate = 0.0
        self.gamma = float(gamma)
        self.actor_lr = actor_lr
        self.policy_delay = int(policy_delay)
        if batch_size is not None:
            self.BATCH_SIZE = int(batch_size)
        if grad_steps is not None:
            self.GRAD_STEPS = int(grad_steps)

    def begin_run(self, spec, seed):
        super().begin_run(spec, seed)
        self.learner = CoupledLearner(
            spec.obs_dim, spec.act_dim, hidden_dims=self.hidden_dims, seed=self.seed, gamma=self.gamma,
            actor_lr=self.actor_lr, policy_delay=self.policy_delay, tau=self.tau,
        )
        self.acting = self.learner.actor.copy()
        self.replay = CoupledReplay(
            self.REPLAY_CAPACITY, self.RECENT_WINDOW, spec.obs_dim, spec.act_dim, seed=self.seed + 3
        )
        self.a_k = 0.0
        self.a_k = self.alpha_for_lap(1)
        self.ticks = 0
        self.sync_events = 0
        if self.alpha_source == "uncertainty":
            in_dim = spec.obs_dim + spec.act_dim
            self.unc_ens = [LayerNormMLP(in_dim, self.hidden_dims, 1, tanh_output=False, seed=self.seed + 50 + i)
                            for i in range(self.unc_critics)]
            self.unc_opts = [_AdamOptimizer(c.params, lr=3e-4) for c in self.unc_ens]
            self.last_unc = float("nan")

    def alpha_for_lap(self, lap_idx: int) -> float:
        if self.alpha_source == "uncertainty":
            return 0.0 if lap_idx <= self.warmup_laps else self.a_k
        if self.gated_alpha:
            return 0.0 if lap_idx <= self.warmup_laps else self.a_gate
        return float(np.clip((lap_idx - self.warmup_laps) / max(1, self.ramp_laps), 0.0, 1.0))

    def begin_lap(self, lap_idx):
        self.lap_idx = int(lap_idx)
        self._ticks_in_lap = 0
        if self.sync_phase > 0.0:
            self._pending_alpha = self.alpha_for_lap(lap_idx)
            self._pending_sync = True
            if self.il_epochs > 0 and self.warmup_laps > 0 and lap_idx == self.warmup_laps + 1:
                self._imitate_prior()
            return
        self.a_k = self.alpha_for_lap(lap_idx)
        if self.il_epochs > 0 and self.warmup_laps > 0 and lap_idx == self.warmup_laps + 1:
            self._imitate_prior()
        if self.sync_mode == "lap_aligned":
            self.acting.copy_from(self.learner.actor)
            self.sync_events += 1

    def _imitate_prior(self) -> None:
        n = self.replay.size
        rl_lr = self.learner.actor_opt.lr
        if self.il_lr is not None:
            self.learner.actor_opt.lr = float(self.il_lr)
        for _ in range(self.il_epochs):
            order = self.rng.permutation(n)
            for i in range(0, n, self.BATCH_SIZE):
                idx = order[i : i + self.BATCH_SIZE]
                self.last_il_loss = self.learner.il_step(self.replay.obs[idx], self.replay.a_prior[idx])
        self.learner.actor_opt.lr = rl_lr
        self.learner.actor_target.copy_from(self.learner.actor)
        self.acting.copy_from(self.learner.actor)

    def context(self):
        if not self.training and self.fixed_alpha is not None:
            return self.fixed_alpha
        return self.a_k

    def authority(self):
        return self.context()

    def act(self, obs, a_prior, info):
        if self.sync_phase > 0.0 and self.training and getattr(self, "_pending_sync", False):
            if info["s_frac"] >= self.sync_phase:
                self.a_k = self._pending_alpha
                self.acting.copy_from(self.learner.actor)
                self.sync_events += 1
                self._pending_sync = False
                obs = np.array(obs, copy=True)
                obs[-1] = self.a_k
        a = self.context()
        pi = self.acting.forward(np.asarray(obs, dtype=np.float32), return_cache=False).astype(np.float64)
        if self.alpha_source == "uncertainty" and getattr(self, "lap_idx", 0) > self.warmup_laps:
            x = np.concatenate([np.asarray(obs, dtype=np.float64), pi])[None]
            q = np.array([float(c.forward(x, return_cache=False)[0, 0]) for c in self.unc_ens])
            self.last_unc = float(np.sqrt(np.mean((q - q.mean()) ** 2)))
            if self.unc_relative:
                self.last_unc /= max(abs(float(q.mean())), 1.0)
            self.a_k = weight_from_uncertainty(self.last_unc, 0.2, 1.0, 0.03, 0.15)  # applies from the next tick
        if self.training and a > 0.0:
            pi = np.clip(pi + self.rng.normal(0.0, self.exploration_std, size=pi.shape), -1.0, 1.0)
        return np.clip((1.0 - a) * np.asarray(a_prior, dtype=np.float64) + a * pi, -1.0, 1.0)

    def observe(self, t):
        if not self.training:
            return
        reward = t.reward
        if self.reward_mode == "progress":
            ds = (float(t.info["next_s_frac"]) - float(t.info["s_frac"])) * self.spec.lap_length_m
            reward = self.PROGRESS_LAMBDA * ds - (self.CRASH_PENALTY if t.done else 0.0)
        self.replay.add(t.obs, t.action, t.a_prior, reward, t.next_obs, t.next_a_prior, t.done, float(t.obs[-1]))
        self._ticks_in_lap = getattr(self, "_ticks_in_lap", 0) + 1
        if t.done and self.crash_spread_steps > 1:
            self.replay.spread_penalty(self.crash_spread_steps, self.crash_spread_penalty, self._ticks_in_lap)
        self.ticks += 1
        if self.alpha_every_s is not None and self.gated_alpha and self.lap_idx > self.warmup_laps:
            ds = float(t.info["next_s_frac"]) - float(t.info["s_frac"])
            self._gate_progress = getattr(self, "_gate_progress", 0.0) + max(0.0, ds + 1.0 if ds < -0.5 else ds)
            self._gate_clock = getattr(self, "_gate_clock", 0.0) + 1.0 / self.spec.control_hz
            if self._gate_clock >= self.alpha_every_s - 1e-9:
                self.a_gate = float(np.clip(self.a_gate + self._gate_progress / max(1, self.ramp_laps), 0.0, 1.0))
                self.a_k = self.a_gate
                self._gate_clock, self._gate_progress = 0.0, 0.0
        if self.ticks % self.UPDATE_EVERY == 0 and self.replay.size >= self.MIN_REPLAY:
            for _ in range(self.GRAD_STEPS):
                self.learner.gradient_step(self.replay.sample(self.BATCH_SIZE))
            if self.alpha_source == "uncertainty":
                self._train_unc_ensemble(self.replay.sample(self.BATCH_SIZE))
            if self.sync_mode == "continuous_hard":
                self.acting.copy_from(self.learner.actor)
                self.sync_events += 1
        if self.sync_mode == "continuous_polyak":
            self.acting.polyak_from(self.learner.actor, self.BETA_SYNC)
            self.sync_events += 1

    def _train_unc_ensemble(self, batch) -> None:
        """Each ensemble critic regresses the learner's TD target on its own 80% Bernoulli mask, as in CHEQ."""
        target = self.learner.td_target(batch)
        x = np.concatenate([batch["obs"], batch["action"]], axis=-1)
        n = float(x.shape[0])
        for c, opt in zip(self.unc_ens, self.unc_opts):
            m = (self.rng.random((x.shape[0], 1)) < 0.8).astype(np.float64)
            q, cache = c.forward(x, return_cache=True)
            _, grads = c.backward((2.0 / n) * m * (q - target), cache, compute_weight_grad=True)
            opt.step(c.params, grads)

    def end_lap(self, summary):
        if self.gated_alpha and summary["lap"] >= self.warmup_laps:
            step = 1.0 / max(1, self.ramp_laps)
            if self.latch_full_alpha and self.a_gate >= 1.0:
                return
            if self.alpha_every_s is not None and summary["lap"] > self.warmup_laps:
                if not summary["completed"]:
                    self.a_gate = float(np.clip(self.a_gate - self.gate_crash_step * step, 0.0, 1.0))
                return
            self.a_gate = float(np.clip(self.a_gate + (step if summary["completed"] else -self.gate_crash_step * step), 0.0, 1.0))

    def lap_label(self):
        if self.a_k <= 0.0:
            return "warmup"
        return "rl" if self.a_k >= 1.0 else "ramp"

    def diagnostics(self):
        return {
            "alpha": self.a_k,
            "fixed_alpha": self.fixed_alpha,
            "sync_mode": self.sync_mode,
            "warmup_laps": self.warmup_laps,
            "ramp_laps": self.ramp_laps,
            "exploration_std": self.exploration_std,
            "il_epochs": self.il_epochs,
            "grad_steps": self.learner.grad_steps,
            "sync_events": self.sync_events,
            **self.learner.last_metrics,
        }
