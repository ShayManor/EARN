"""Jump-Start RL, curriculum variant (Uchendu et al., ICML 2023), with QT-Opt as the exploration learner.

Within a lap the guide (the prior) acts for steps 1..h and the exploration policy for the rest. h shrinks
only when the performance gate passes. The paper's only fully online setting is QT-Opt+JSRL (Sec. 5.2),
and its hyperparameters defer to QT-Opt (App. A.4), so those values come from Kalashnikov et al.
(arXiv:1806.10293). IQL (Sec. 5.1) needs an offline pre-training phase that this harness does not have,
and SAC does not appear in the paper.

Fidelity table ("QT" = the QT-Opt paper):

Element                     | Status
--------------------------- | ------------------------------------------------------------------------
Combined policy             | SPECIFIED Alg. 1 line 4: pi_{1:h} = guide, pi_{h+1:H} = exploration. Plain switch.
h indexing                  | SPECIFIED Sec. 4.2: time steps, from info["step_in_lap"]. `switch_on="s_frac"` is a
                            | non-default option (lap progress < h/H1) and is not from the paper.
Curriculum variant          | SPECIFIED Sec. 4.2: "JSRL" names the curriculum variant; JSRL-Random is not implemented.
h sequence                  | SPECIFIED App. A.4: H1 - H1/n, H1 - 2 H1/n, ..., H1 - (n-1) H1/n, 0.
n = 10                      | SPECIFIED Table 11, the only value the paper states. The paper picks n per task by
                            | search; no search is run here.
H1                          | SPECIFIED App. A.4: mean steps for the guide to solve the task.
                            | ADAPTED: measured on one guide-only opening lap (paper: 100 episodes before
                            | fine-tuning), since the harness gives no pre-training access. The lap is charged to
                            | the training budget. If it fails to complete, H1 = spec.nominal_steps_per_lap.
Episode                     | ADAPTED: one lap. The robot rolls on between completed laps with no reset, so the
                            | guide retakes control at each lap start, which an episodic reset would hide.
Gate form (beta)            | SPECIFIED App. A.4: moving average within a tolerance of the best previous moving
                            | average. `abs(best)` is used because returns may be negative.
Moving average horizon = 3  | SPECIFIED App. A.4 for grasping, the setting paired with QT-Opt.
Tolerance = 5%              | OPEN: the value behind the main results is not stated. 5% is the middle of Table 11
                            | (0, 5, 15%); Fig. 12 and Table 11 report that larger values hurt.
EvaluatePolicy              | ADAPTED: training-lap return from `end_lap`, one sample per lap. The paper runs
                            | separate greedy evaluations of pi; methods here cannot request laps. These returns
                            | therefore include the epsilon-greedy actions, which lowers them.
Gate window                 | ADAPTED: cleared on each advance, so a stage needs 3 laps of its own before it can
                            | pass. Unspecified in the paper; stale laps would otherwise pass the next stage.
Gate seed                   | ADAPTED: `best` starts at the opening guide lap's return (pi at h = H1) if that lap
                            | completed. With no previous best, the first moving average only sets `best`.
Guide data in replay        | SPECIFIED Alg. 1 line 5: whole trajectory, guide steps included. No demonstrations
                            | are pre-loaded (App. A.2.2). The opening lap is also stored, since it is charged.
Cold start                  | SPECIFIED App. A.2.1 (Table 1 uses cold start) and Alg. 1 line 2.
Training cadence            | SPECIFIED Alg. 1 line 6: after each rollout, so weights hold still within a lap.
Update-to-data ratio = 6    | SPECIFIED QT App. F.3: 6:1 to 11:1 gradient steps per on-policy transition, lower end.
Frozen evaluation           | SPECIFIED Alg. 1 line 7: combined pi at the current h, with greedy pi^e (QT App. B).
                            | ADAPTED: CEM draws from a fixed noise table so the actions are deterministic.
Q target                    | SPECIFIED QT Sec. 4.1: r + gamma min_i Q_targ_i(s', argmax_a' Q_targ1(s', a')).
Target networks             | SPECIFIED QT Sec. 4.1, App. F.4: targ1 Polyak 0.9999. targ2 lags by about 6000 steps
                            | on average; a two-stage copy every 4000 steps gives lags of 4000 to 8000.
Acting network              | SPECIFIED QT App. F.1: robots act from the Polyak weights targ1.
CEM                         | SPECIFIED QT Sec. 4.2: N = 64, M = 6, 2 iterations, for targets and for acting.
                            | OPEN: start N(0, I) on normalized actions, samples clipped to [-1, 1], final
                            | elite mean returned as the argmax.
Exploration                 | SPECIFIED QT App. B: epsilon = 0.2 random action, Gaussian. OPEN: sigma is not stated;
                            | sigma = 1 on normalized actions, clipped. Gripper and terminate actions do not apply.
gamma = 0.9                 | SPECIFIED QT App. F.4. Not rescaled for 20 Hz, where it spans about 0.5 s.
Optimizer                   | SPECIFIED QT App. E: SGD lr 1e-4, momentum 0.9, L2 7e-5 on weights; batch 32 (App. F).
Replay                      | SPECIFIED QT App. F.5: FIFO, 300k transitions in total.
Bellman loss                | ADAPTED: squared error. QT uses cross-entropy only because its returns lie in [0, 1]
                            | (Sec. 4.1); returns here are unbounded.
Q network                   | ADAPTED: LayerNormMLP (256, 256) on the state vector, replacing the conv net with
                            | batch norm and its truncated-normal initialization. No image input exists here.
Asynchrony                  | ADAPTED: QT's Bellman updaters and workers run synchronously, so targets are fresh.
Time budget                 | With the defaults, h = 0 starts after at least 1 + 3(n - 1) = 28 laps. Until then the
                            | frozen evaluation still follows the guide for h steps.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from rl_sim2real.online.base import OnlineMethod
from rl_sim2real.online.methods._sac import SimpleReplay
from rl_sim2real.rl.alpha_td3_bc import LayerNormMLP


class JSRL(OnlineMethod):
    key = "jsrl"
    citation = "Jump-Start RL (Uchendu et al., ICML 2023) with QT-Opt (Kalashnikov et al., CoRL 2018)"
    GAMMA = 0.9
    EPSILON = 0.2
    EXPLORE_STD = 1.0
    CEM_N = 64
    CEM_M = 6
    CEM_ITERS = 2
    LR = 1e-4
    MOMENTUM = 0.9
    L2 = 7e-5
    BATCH = 32
    POLYAK = 0.9999
    LAG_PERIOD = 4000
    REPLAY = 300_000
    L2_KEYS = ("W1", "W2", "W3")

    def __init__(
        self,
        n_stages: int = 10,
        tolerance: float = 0.05,
        ma_horizon: int = 3,
        switch_on: str = "step",
        h1_steps: Optional[int] = None,
        utd: int = 6,
        hidden_dims: Sequence[int] = (256, 256),
    ) -> None:
        if switch_on not in ("step", "s_frac"):
            raise ValueError(f"switch_on must be 'step' or 's_frac', got {switch_on!r}")
        self.n_stages = int(n_stages)
        self.tolerance = float(tolerance)
        self.ma_horizon = int(ma_horizon)
        self.switch_on = switch_on
        self.h1_steps = h1_steps
        self.utd = int(utd)
        self.hidden_dims = tuple(hidden_dims)

    def begin_run(self, spec, seed):
        super().begin_run(spec, seed)
        in_dim = spec.obs_dim + spec.act_dim
        self.q = LayerNormMLP(in_dim, self.hidden_dims, 1, tanh_output=False, seed=seed)
        self.targ1 = self.q.copy()
        self.targ2 = self.q.copy()
        self._targ2_next = self.q.copy()
        self.velocity = {k: np.zeros_like(v) for k, v in self.q.params.items()}
        self.replay = SimpleReplay(self.REPLAY, spec.obs_dim, spec.act_dim, seed=seed)
        # Fixed table so a frozen evaluation is a pure function of the observation and weights.
        self._eval_eps = np.random.default_rng(seed + 1).standard_normal(
            (self.CEM_ITERS, 1, self.CEM_N, spec.act_dim)
        )
        self.grad_steps = 0
        self._lap_transitions = 0
        self._authority = 0.0
        self.best_ma: Optional[float] = None
        self.window: list = []
        self.advance_laps: list = []
        self.h1: Optional[int] = None
        self.stage = 0  # 0 is the opening guide lap; stages 1..n follow the App. A.4 sequence.
        self.h: Optional[int] = None  # None means the guide acts for the whole lap.
        if self.h1_steps is not None:
            self._set_h1(int(self.h1_steps))

    def _set_h1(self, h1: int) -> None:
        self.h1 = h1
        self.stage = 1
        self.h = self.stage_h(1)

    def stage_h(self, stage: int) -> int:
        """App. A.4: h_i = H1 - i * H1 / n, which reaches 0 at i = n."""
        return int(round(self.h1 * (1.0 - stage / self.n_stages)))

    def _guide_acts(self, info) -> bool:
        if self.h is None:
            return True
        if self.switch_on == "s_frac":
            return info["s_frac"] < self.h / self.h1
        return info["step_in_lap"] < self.h  # step_in_lap counts from 0, so this is steps 1..h.

    def _cem(self, net: LayerNormMLP, obs: np.ndarray, eps: np.ndarray) -> np.ndarray:
        """argmax_a Q(s, a) for a batch `(B, obs_dim)`, with `eps` of shape `(iters, B or 1, N, act_dim)`."""
        b, n = obs.shape[0], self.CEM_N
        mean = np.zeros((b, self.spec.act_dim))
        std = np.ones((b, self.spec.act_dim))
        tiled = np.repeat(obs[:, None, :], n, axis=1)
        for it in range(self.CEM_ITERS):
            samples = np.clip(mean[:, None, :] + std[:, None, :] * eps[it], -1.0, 1.0)
            x = np.concatenate([tiled, samples], axis=-1).reshape(b * n, -1)
            q = net.forward(x, return_cache=False).reshape(b, n)
            idx = np.argpartition(-q, self.CEM_M - 1, axis=1)[:, : self.CEM_M]
            elites = np.take_along_axis(samples, idx[..., None], axis=1)
            mean, std = elites.mean(axis=1), elites.std(axis=1)
        return mean

    def _cem_noise(self, batch: int) -> np.ndarray:
        return self.rng.standard_normal((self.CEM_ITERS, batch, self.CEM_N, self.spec.act_dim))

    def _exploration_action(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)[None, :]
        if not self.training:
            return self._cem(self.targ1, obs, self._eval_eps)[0]
        if self.rng.random() < self.EPSILON:
            return np.clip(self.EXPLORE_STD * self.rng.standard_normal(self.spec.act_dim), -1.0, 1.0)
        return self._cem(self.targ1, obs, self._cem_noise(1))[0]

    def act(self, obs, a_prior, info):
        if self._guide_acts(info):
            self._authority = 0.0
            return np.array(a_prior, dtype=np.float64)
        self._authority = 1.0
        return self._exploration_action(obs)

    def authority(self):
        return self._authority

    def observe(self, t):
        self.replay.add(t.obs, t.action, t.reward, t.next_obs, 0.0 if t.done else self.GAMMA)
        self._lap_transitions += 1

    def bellman_target(self, batch) -> np.ndarray:
        next_obs = batch["next_obs"]
        next_a = self._cem(self.targ1, next_obs, self._cem_noise(next_obs.shape[0])).astype(np.float32)
        x = np.concatenate([next_obs, next_a], axis=-1)
        v = np.minimum(self.targ1.forward(x, return_cache=False), self.targ2.forward(x, return_cache=False))
        return batch["reward"].reshape(-1, 1) + batch["discount"].reshape(-1, 1) * v

    def bellman_grads(self, batch, y: np.ndarray):
        """Squared Bellman error and its gradient on the online Q."""
        x = np.concatenate([batch["obs"], batch["action"]], axis=-1)
        q, cache = self.q.forward(x, return_cache=True)
        d = q - y
        _, grads = self.q.backward((2.0 / x.shape[0]) * d, cache, compute_weight_grad=True)
        return float(np.mean(d * d)), grads

    def _sgd_step(self, grads) -> None:
        for k, p in self.q.params.items():
            g = grads[k] + self.L2 * p if k in self.L2_KEYS else grads[k]
            self.velocity[k] = self.MOMENTUM * self.velocity[k] + g
            p -= self.LR * self.velocity[k]

    def _update_targets(self) -> None:
        self.targ1.polyak_from(self.q, 1.0 - self.POLYAK)
        if self.grad_steps % self.LAG_PERIOD == 0:
            self.targ2.copy_from(self._targ2_next)
            self._targ2_next.copy_from(self.targ1)

    def gradient_step(self, batch) -> float:
        loss, grads = self.bellman_grads(batch, self.bellman_target(batch))
        self._sgd_step(grads)
        self.grad_steps += 1
        self._update_targets()
        return loss

    def train_policy(self, new_transitions: int) -> None:
        """Alg. 1 line 6, at the update-to-data ratio of QT App. F.3."""
        if self.replay.size < self.BATCH:
            return
        for _ in range(self.utd * int(new_transitions)):
            self.gradient_step(self.replay.sample(self.BATCH))

    def gate(self, lap_return: float) -> bool:
        """Alg. 1 line 7 with the App. A.4 beta. Returns whether this stage passed."""
        self.window.append(float(lap_return))
        if len(self.window) < self.ma_horizon:
            return False
        ma = float(np.mean(self.window[-self.ma_horizon :]))
        if self.best_ma is None:
            self.best_ma = ma
            return False
        self.best_ma = max(self.best_ma, ma)
        return ma >= self.best_ma - self.tolerance * abs(self.best_ma)

    def end_lap(self, summary):
        self.train_policy(self._lap_transitions)
        self._lap_transitions = 0
        if self.h1 is None:
            completed = bool(summary["completed"])
            self._set_h1(int(summary["steps"]) if completed else int(self.spec.nominal_steps_per_lap))
            if completed:
                self.best_ma = float(summary["return"])
            return
        if self.stage < self.n_stages and self.gate(summary["return"]):
            self.stage += 1
            self.h = self.stage_h(self.stage)
            self.window = []
            self.advance_laps.append(int(summary["lap"]))

    def lap_label(self):
        return "guide" if self.h is None else f"h={self.h}"

    def diagnostics(self):
        return {
            "h1": self.h1,
            "stage": self.stage,
            "h": self.h,
            "advance_laps": list(self.advance_laps),
            "best_moving_average": self.best_ma,
            "grad_steps": self.grad_steps,
        }
