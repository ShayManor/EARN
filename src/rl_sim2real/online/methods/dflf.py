"""Residual and end-to-end on-board SAC from "Drive Fast, Learn Faster" (Hildisch et al., RLJ 2025).

Fidelity table. SPECIFIED cites arXiv:2505.07321v1. ADAPTED states the change and the reason. "Paper silent"
marks a value the paper leaves unstated, filled from the Stable Baselines SAC that Section 3.6 says it extends.

Element                     Status     Detail
--------------------------  ---------  ------------------------------------------------------------------
u = u_base + u_RL           SPECIFIED  Sec 3.3. Output is added at every tick (Sec 3.6).
E2E mode                    SPECIFIED  Sec 4.2. No base command in the action or the observation.
Residual steering range     ADAPTED    Sec 3.3 gives +-0.15 rad of +-0.42 rad. Kept as the fraction 0.15/0.42 of
                                       the yaw axis, because a yaw-rate axis has no steering angle in radians.
Residual velocity range     ADAPTED    Sec 3.3 gives [-0.5, 2] m/s of a [0, 10] m/s base range. Kept as the
                                       fractions [-0.05, 0.20] of the speed axis, because absolute m/s would give
                                       a 1.5 m/s robot more than its whole range as a "fine adjustment".
                                       Spot equivalent: vx [-0.075, 0.30] m/s, wz +-0.536 rad/s.
Axes the car lacks          ADAPTED    The car has two actuated axes. Axis 0 is speed, the last axis is heading,
                                       and the learner acts on those two only (Sec 3.3, so target entropy is -2).
                                       Any interior axis (Spot lateral vy) passes a_prior through in residual mode
                                       and is 0 in E2E mode.
E2E steering range          SPECIFIED  Sec 4.2. Full actuator range, here the whole yaw axis.
E2E speed curriculum        ADAPTED    Sec 4.2: [0.5, alpha] with alpha in [1, 7] m/s, +0.5 after three consecutive
                                       laps without a violation. Same fraction-of-10-m/s mapping as the residual.
                                       A lap ended by the harness step cap counts as violation-free, because the
                                       paper has no step cap and the first caps cannot finish a Spot lap inside it.
Replay under a moving cap   ADAPTED    Paper silent. Stored actions stay in learner units [-1, 1], as Stable
                                       Baselines stores them, and are not relabeled when alpha rises.
Observation                 ADAPTED    Sec 3.4 o_car terms come from the env obs, plus u_base (residual only) and
                                       the previous u_RL appended here. The env's curvature lookahead replaces the
                                       J=20 track points, which the env does not expose. Context stays 0.0.
Reward                      ADAPTED    Sec 3.5 lambda*ds with ds = delta(s_frac)*lap_length, not the env reward.
                                       Terminal steps store 0 (terms are mutually exclusive), then HDRA applies -p.
                                       s_frac for the next state arrives at the next act(), so a transition commits
                                       one tick late. A lap-ending non-terminal step reuses the previous ds.
HDRA                        SPECIFIED  Sec 3.6 Eq 1, Alg 1 of App G, N=10, p=10. Alg 1 line 5 reads the reward at
                                       current_step on every pass, which contradicts Eq 1, so Eq 1 is used.
HDRA window                 ADAPTED    Stops at the previous lap boundary. The env may teleport there on recovery,
                                       so earlier transitions did not lead to the failure.
3-step TD                   SPECIFIED  Sec 3.6, Table 6. Computed at sampling time, so HDRA edits reach the returns.
                                       The window ends at a terminal (no bootstrap) or lap end (bootstrap).
SAC core                    SPECIFIED  Sec 3.6, Table 6: Adam, lr 0.003, gamma 0.96, buffer 1e6, batch 256, 2x256 ReLU.
Tau, auto temperature       ADAPTED    Paper silent. Stable Baselines defaults: tau 0.005, initial temperature 1, target -|A|.
Network                     ADAPTED    Shared SACCore: LayerNorm before ReLU and a gradient-norm clip of 10.
Async pipeline              ADAPTED    Sec 3.6 Async-SAC-1 runs in real time. The env is lockstep, so the learner runs
                                       32 updates per simulated second. Update debt accrues at 32/control_hz per tick
                                       (1.6 at 20 Hz, against the 3.2 implied by the paper's 10 Hz control).
Behavior-policy copy        SPECIFIED  Sec 3.6 at 1 Hz, every control_hz ticks. Acting uses the stale copy.
Control rates               ADAPTED    Paper: RL 10 Hz in training, 15 Hz deployed, base 40 Hz. Here all run at the
                                       env rate, because the harness calls act() once per tick.
Evaluation                  SPECIFIED  Deployment runs the latest trained policy, at the distribution mean.
Warmup                      ADAPTED    Paper silent on any collection phase. Stable Baselines: 100 uniform actions
                                       in learner units, and updates once the buffer holds one batch.
Safety filter, Sec 3.2      ADAPTED    Not implemented. The env shield applies its fixed corridor and heading limits to
                                       every method, and the harness owns termination. Neither exposes a filter hook.
State machine, Sec 3.1      ADAPTED    Replaced by env.recover(), shared by every method.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from rl_sim2real.online.base import OnlineMethod
from rl_sim2real.online.methods._sac import SACCore, SimpleReplay


class HDRAReplay(SimpleReplay):
    """Stores 1-step rewards so HDRA can rewrite them, and forms n-step returns when sampling."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, gamma: float, n_step: int, seed: int = 0) -> None:
        super().__init__(capacity, obs_dim, act_dim, seed=seed)
        self.gamma, self.n_step = float(gamma), int(n_step)
        self.boundary = np.zeros(self.capacity, bool)

    def add_step(self, obs, action, reward, next_obs, done: bool, truncated: bool) -> int:
        i = self.add(obs, action, reward, next_obs, 0.0 if done else self.gamma)
        self.boundary[i] = bool(done or truncated)
        return i

    def apply_hdra(self, i_last: int, n: int, p: float) -> int:
        """Eq 1 with j=0 at the terminal transition. Returns the number of rewards changed."""
        if self.reward[i_last] != 0.0:
            return 0
        changed = 0
        for j in range(n):
            k = (i_last - j) % self.capacity
            if j >= self.size or (j > 0 and self.boundary[k]):
                break
            self.reward[k] -= (n - j) / n * p
            changed += 1
        return changed

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        idx = self.rng.integers(0, self.size, size=int(batch_size))
        ret = np.zeros(idx.shape, np.float64)
        steps = np.zeros(idx.shape, np.int64)
        last = idx.copy()
        alive = np.ones(idx.shape, bool)
        for k in range(self.n_step):
            j = (idx + k) % self.capacity
            ret[alive] += self.gamma ** k * self.reward[j[alive]]
            steps[alive] += 1
            last[alive] = j[alive]
            alive &= ~self.boundary[j]
            alive &= (j + 1) % self.capacity != self.ptr
        discount = self.gamma ** steps * (self.discount[last] > 0.0)
        return {
            "obs": self.obs[idx],
            "action": self.action[idx],
            "reward": ret.astype(np.float32),
            "next_obs": self.next_obs[last],
            "discount": discount.astype(np.float32),
        }


class _DFLFBase(OnlineMethod):
    citation = "Hildisch et al., Drive Fast, Learn Faster, RLJ 2025 (arXiv:2505.07321)"
    residual = True

    # Table 6.
    LR = 0.003
    GAMMA = 0.96
    TD_STEPS = 3
    BUFFER = 1_000_000
    BATCH = 256
    HIDDEN = (256, 256)
    REWARD_LAMBDA = 10.0
    PENALTY = 10.0
    HDRA_N = 10
    # Section 3.6.
    LEARNER_HZ = 32.0
    SYNC_HZ = 1.0
    # Section 3.3: physical ranges on the F1TENTH car.
    PAPER_V_FULL_SCALE = 10.0
    PAPER_DELTA_FULL_SCALE = 0.42
    RES_DELTA = 0.15
    RES_V = (-0.5, 2.0)
    # Stable Baselines SAC defaults; the paper states neither.
    TAU = 0.005
    LEARNING_STARTS = 100

    def __init__(self, hidden=None, shared_reward=False):
        # Sensitivity option, off by default: train on the env reward instead of the paper's lambda*ds.
        # That reward already charges crashes, so HDRA's retroactive penalty is skipped.
        self.shared_reward = bool(shared_reward)
        # Edge-sized runs pass (128, 128); the paper's size stays the class default.
        if hidden is not None:
            self.HIDDEN = tuple(hidden)

    def begin_run(self, spec, seed):
        super().begin_run(spec, seed)
        self.axes = sorted({0, spec.act_dim - 1})
        n = len(self.axes)
        self.low, self.high = self._axis_bounds(spec)
        extra = (n if self.residual else 0) + n
        self.obs_dim = spec.obs_dim + extra
        self.sac = SACCore(self.obs_dim, n, hidden_dims=self.HIDDEN, lr=self.LR, tau=self.TAU, seed=seed)
        self.behavior = self.sac.actor.copy()
        self.replay = HDRAReplay(self.BUFFER, self.obs_dim, n, self.GAMMA, self.TD_STEPS, seed=seed + 1)
        self.sync_every = max(1, int(round(spec.control_hz / self.SYNC_HZ)))
        self.updates_per_tick = self.LEARNER_HZ / spec.control_hz
        self.env_steps = 0
        self.syncs = 0
        self.hdra_events = 0
        self._debt = 0.0
        self._prev_rl = np.zeros(n, np.float64)
        self._pending = None
        self._last_ds = 0.0
        self._last_x = None
        self._last_a = None
        self._auth = 0.0

    def _axis_bounds(self, spec):
        raise NotImplementedError

    def set_training(self, training):
        super().set_training(training)
        if hasattr(self, "_prev_rl"):
            self._prev_rl = np.zeros_like(self._prev_rl)

    def begin_lap(self, lap_idx):
        self._prev_rl = np.zeros_like(self._prev_rl)

    def _features(self, obs, a_prior, prev_rl):
        parts = [np.asarray(obs, np.float32)]
        if self.residual:
            parts.append(np.asarray(a_prior, np.float32)[self.axes])
        parts.append(np.asarray(prev_rl, np.float32))
        return np.concatenate(parts)

    def _scale(self, a_rl):
        return self.low + 0.5 * (np.asarray(a_rl, np.float64) + 1.0) * (self.high - self.low)

    def _compose(self, a_rl, a_prior):
        scaled = self._scale(a_rl)
        if self.residual:
            u = np.array(a_prior, dtype=np.float64)
            prior_mag = float(np.sum(np.abs(u[self.axes])))
            u[self.axes] += scaled
            rl_mag = float(np.sum(np.abs(scaled)))
            self._auth = rl_mag / max(prior_mag + rl_mag, 1e-9)
        else:
            u = np.zeros(self.spec.act_dim, np.float64)
            u[self.axes] = scaled
            self._auth = 1.0
        return np.clip(u, -1.0, 1.0)

    def _commit(self, reward):
        p = self._pending
        self._pending = None
        return self.replay.add_step(p["x"], p["a"], reward, p["x_next"], p["done"], p["truncated"])

    def act(self, obs, a_prior, info):
        x = self._features(obs, a_prior, self._prev_rl)
        if not self.training:
            a = np.asarray(self.sac.mean_action(x[None])[0], np.float64)
        else:
            if self._pending is not None:
                self._last_ds = (float(info["s_frac"]) - self._pending["s_frac"]) * self.spec.lap_length_m
                self._commit(self._pending["env_reward"] if self.shared_reward else self.REWARD_LAMBDA * self._last_ds)
            if self.env_steps < self.LEARNING_STARTS:
                a = self.rng.uniform(-1.0, 1.0, size=len(self.axes))
            else:
                mu, log_std, _ = self.sac._dist(x[None], actor=self.behavior)
                a = np.asarray(self.sac._sample(mu, log_std)[0][0], np.float64)
            self._last_x, self._last_a = x, a
        self._prev_rl = a
        return self._compose(a, a_prior)

    def authority(self):
        return self._auth

    def observe(self, t):
        self.env_steps += 1
        self._pending = {
            "x": self._last_x,
            "a": self._last_a,
            "x_next": self._features(t.next_obs, t.next_a_prior, self._last_a),
            "s_frac": float(t.info["s_frac"]),
            "env_reward": float(t.reward),
            "done": bool(t.done),
            "truncated": bool(t.truncated),
        }
        if t.done and self.shared_reward:
            self._commit(float(t.reward))
            self._last_ds = 0.0
        elif t.done:
            i = self._commit(0.0)
            if self.replay.apply_hdra(i, self.HDRA_N, self.PENALTY):
                self.hdra_events += 1
            self._last_ds = 0.0
        elif t.truncated:
            self._commit(float(t.reward) if self.shared_reward else self.REWARD_LAMBDA * self._last_ds)
            self._last_ds = 0.0
        self._learner_tick()

    def _learner_tick(self):
        if self.replay.size >= self.BATCH and self.env_steps >= self.LEARNING_STARTS:
            self._debt += self.updates_per_tick
            while self._debt >= 1.0:
                self._debt -= 1.0
                self.sac.gradient_step(self.replay.sample(self.BATCH))
        if self.env_steps % self.sync_every == 0:
            self.behavior.copy_from(self.sac.actor)
            self.syncs += 1

    def diagnostics(self) -> Dict[str, Any]:
        scale = np.asarray(self.spec.action_scale, np.float64)[self.axes]
        return {
            "env_steps": self.env_steps,
            "grad_steps": self.sac.grad_steps,
            "behavior_syncs": self.syncs,
            "hdra_events": self.hdra_events,
            "temperature": self.sac.ent,
            "axes": [self.spec.action_names[i] for i in self.axes],
            "physical_low": (self.low * scale).tolist(),
            "physical_high": (self.high * scale).tolist(),
        }


class DFLFResidualSAC(_DFLFBase):
    key = "dflf"
    residual = True

    def _axis_bounds(self, spec):
        steer = self.RES_DELTA / self.PAPER_DELTA_FULL_SCALE
        low = np.array([self.RES_V[0] / self.PAPER_V_FULL_SCALE, -steer], np.float64)
        high = np.array([self.RES_V[1] / self.PAPER_V_FULL_SCALE, steer], np.float64)
        return low, high


class DFLFEndToEndSAC(_DFLFBase):
    key = "dflf_e2e"
    residual = False
    # Section 4.2.
    V_MIN = 0.5
    ALPHA_START = 1.0
    ALPHA_MAX = 7.0
    ALPHA_STEP = 0.5
    CLEAN_LAPS = 3

    def begin_run(self, spec, seed):
        self.alpha_cap = self.ALPHA_START
        self.clean_laps = 0
        super().begin_run(spec, seed)

    def _axis_bounds(self, spec):
        low = np.array([self.V_MIN / self.PAPER_V_FULL_SCALE, -1.0], np.float64)
        high = np.array([self.alpha_cap / self.PAPER_V_FULL_SCALE, 1.0], np.float64)
        return low, high

    def end_lap(self, summary):
        if summary["crashed"]:
            self.clean_laps = 0
            return
        self.clean_laps += 1
        if self.clean_laps >= self.CLEAN_LAPS:
            self.clean_laps = 0
            self.alpha_cap = min(self.ALPHA_MAX, self.alpha_cap + self.ALPHA_STEP)
            self.low, self.high = self._axis_bounds(self.spec)

    def diagnostics(self):
        d = super().diagnostics()
        d["alpha_cap_paper_m_s"] = self.alpha_cap
        return d
