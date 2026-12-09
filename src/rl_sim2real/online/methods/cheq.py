"""Contextualized Hybrid Ensemble Q-learning (Cramer et al., RLC 2024, arXiv:2406.19768), UTD-20 variant.

Fidelity table. "Code" means the authors' repository linked from the paper, consulted only where the
paper leaves a detail open.

Element                               Status
------------------------------------  ----------------------------------------------------------------
Convex blend of prior and RL action   SPECIFIED Eq. 2, Alg. 2.
Uncertainty u, population std of the  SPECIFIED Eq. 4, Alg. 2: online critics at (s_t, a^RL_t, lambda_t).
  critic ensemble
Weight map u -> lambda_{t+1}          SPECIFIED Eq. 5; lambda in [0.2, 1.0], u in [0.03, 0.15] (A.1).
                                        The bounds are carried over unchanged. A.1/C.2 chose them from one
                                        training run on the racing task, whose reward is about 0.1 per
                                        step, so they are tied to that reward scale. Not recalibrated here
                                        because retuning against simulator outcomes is out of bounds.
lambda as context                     SPECIFIED Sec. 5.1, Alg. 1: `context()` returns lambda_t, the
                                        trailing observation dimension seen by actor and critics.
Replay tuple (s, a^RL, lambda, s', r) SPECIFIED Alg. 1 line 8, Alg. 2: stores the RL action, never the
                                        mixed action that reached the robot. Critics take a^RL.
Next-state context in the TD target   SPECIFIED Alg. 2: pi and target Q at s' use the stored lambda_t,
                                        not lambda_{t+1}. The harness builds next_obs with lambda_{t+1},
                                        so `observe()` overwrites that entry. Code does the same.
E = 5 critics, F = 2 min targets      SPECIFIED A.1. Code config uses E = 3; the paper's value is used.
Bernoulli masks, kappa = 0.8          SPECIFIED Alg. 2, A.1: one mask per critic per transition, drawn at
                                        insertion. Loss is normalized by |B| as Alg. 2 writes it (Code
                                        divides by the mask sum, about a factor 1/0.8).
UTD G = 20                            SPECIFIED Sec. 6.1, A.1: 20 critic updates per environment step.
Actor update                          SPECIFIED Alg. 2: once per environment step after the G critic
                                        updates, on the last minibatch, against the mean of all E critics.
Polyak averaging, tau = 0.005         SPECIFIED Table 1. Alg. 2 prints the weights swapped; Code and
                                        CleanRL use target = tau * online + (1 - tau) * target.
SAC settings                          SPECIFIED Table 1: batch 256, lr 3e-4, gamma 0.99, replay 1e6.
Target entropy                        ADAPTED: Table 1 gives -3 for a 3-axis car; this is -act_dim, which
                                        is -3 on Spot and -2 on a 2-axis rover. Code computes -dim(A).
Random phase                          SPECIFIED A.1: the first 1e3 steps draw a^RL uniformly in [-1, 1]
                                        with no updates; updates start after that (Table 1).
Low-weight phase                      SPECIFIED A.1: lambda in [0.2, 0.3] until step 5e3 (1e3 + 4e3), then
                                        Eq. 5. A.1 says "vary"; a per-step uniform draw is taken from Code.
                                        These are absolute step counts, independent of lap length.
Weight at episode start               SPECIFIED Alg. 2: lambda_0 = lambda_min at each reset.
                                        ADAPTED: a completed lap does not reset the robot, so the weight
                                        carries across it and resets only after a crash or timeout, when
                                        the env redraws s_0. Resetting on every lap would add a one-step
                                        authority drop with no counterpart in the paper's task.
Evaluation                            SPECIFIED A.1: greedy RL action, weight from Eq. 5 as in training.
                                        Weight starts at lambda_min on entering evaluation and the
                                        training weight is restored on leaving it (Code copies the
                                        scheduler). ADAPTED: Eq. 5 also applies during the low-weight
                                        phase, because a random draw would break determinism. The method
                                        is not told about an evaluation crash, so the first step after one
                                        uses the previous weight.
Network and temperature details       ADAPTED, inherited from `SACCore`: 256x256 LayerNorm MLPs, Adam
                                        gradient-norm clip at 10, SGD on log-temperature. The paper names
                                        none of these (Code: no LayerNorm or clip, Adam on log-temperature).
                                        Kept so SAC-based methods differ only in what their papers specify.
Prior action                          ADAPTED: the env's prior replaces the Stanley/P racing controller.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from rl_sim2real.online.base import OnlineMethod, Transition
from rl_sim2real.online.methods._sac import SACCore, SimpleReplay


def weight_from_uncertainty(u: float, lam_min: float, lam_max: float, u_min: float, u_max: float) -> float:
    """Piecewise-linear map of Eq. 5."""
    if u < u_min:
        return float(lam_max)
    if u > u_max:
        return float(lam_min)
    return float((u - u_max) / (u_min - u_max) * (lam_max - lam_min) + lam_min)


class MaskedReplay(SimpleReplay):
    """`SimpleReplay` that also stores one Bernoulli mask per critic per transition (Alg. 2)."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, num_masks: int, seed: int = 0) -> None:
        super().__init__(capacity, obs_dim, act_dim, seed=seed)
        self.mask = np.zeros((self.capacity, int(num_masks)), np.float32)

    def add_masked(self, obs, action, reward, next_obs, discount, mask) -> int:
        i = self.add(obs, action, reward, next_obs, discount)
        self.mask[i] = mask
        return i

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        idx = self.rng.integers(0, self.size, size=int(batch_size))
        return {
            "obs": self.obs[idx],
            "action": self.action[idx],
            "reward": self.reward[idx],
            "next_obs": self.next_obs[idx],
            "discount": self.discount[idx],
            "mask": self.mask[idx],
        }


class MaskedSACCore(SACCore):
    """`SACCore` whose critic loss applies the per-critic Bernoulli masks of Alg. 2."""

    def td_target(self, batch: Dict[str, np.ndarray]) -> np.ndarray:
        rew, disc = batch["reward"].reshape(-1, 1), batch["discount"].reshape(-1, 1)
        next_obs = batch["next_obs"]
        mu, log_std, _ = self._dist(next_obs)
        next_a, next_logp, _ = self._sample(mu, log_std)
        x_next = np.concatenate([next_obs, next_a], axis=-1)
        ids = self.rng.choice(self.num_critics, size=self.target_subset, replace=False)
        q_next = np.min(np.stack([self.targets[i].forward(x_next, return_cache=False) for i in ids]), axis=0)
        return rew + disc * (q_next - self.ent * next_logp)

    def critic_step(self, batch: Dict[str, np.ndarray]) -> float:
        y = self.td_target(batch)
        x = np.concatenate([batch["obs"], batch["action"]], axis=-1)
        masks = batch["mask"]
        n = float(x.shape[0])
        total = 0.0
        for e, (c, opt) in enumerate(zip(self.critics, self.critic_opts)):
            q, cache = c.forward(x, return_cache=True)
            d = q - y
            m = masks[:, e : e + 1]
            total += float(np.sum(m * d * d) / n)
            _, grads = c.backward((2.0 / n) * m * d, cache, compute_weight_grad=True)
            opt.step(c.params, grads)
        return total / self.num_critics


class CHEQ(OnlineMethod):
    key = "cheq"
    citation = "CHEQ (Cramer et al., RLC 2024, arXiv:2406.19768)"

    NUM_CRITICS = 5
    TARGET_SUBSET = 2
    MASK_RATE = 0.8
    LAM_MIN = 0.2
    LAM_MAX = 1.0
    LAM_WARMUP_MAX = 0.3
    U_MIN = 0.03
    U_MAX = 0.15
    GAMMA = 0.99
    TAU = 0.005
    LR = 3e-4

    def __init__(
        self,
        utd: int = 20,
        batch_size: int = 256,
        replay_size: int = int(1e6),
        random_steps: int = 1000,
        adapt_start: int = 5000,
        hidden_dims: Sequence[int] = (256, 256),
    ) -> None:
        self.utd = int(utd)
        self.batch_size = int(batch_size)
        self.replay_size = int(replay_size)
        self.random_steps = int(random_steps)
        self.adapt_start = int(adapt_start)
        self.hidden_dims = tuple(hidden_dims)

    def begin_run(self, spec, seed):
        super().begin_run(spec, seed)
        self.core = MaskedSACCore(
            spec.obs_dim,
            spec.act_dim,
            hidden_dims=self.hidden_dims,
            lr=self.LR,
            tau=self.TAU,
            num_critics=self.NUM_CRITICS,
            target_subset=self.TARGET_SUBSET,
            target_entropy=-float(spec.act_dim),
            actor_mean_q=True,
            seed=seed,
        )
        self.replay = MaskedReplay(self.replay_size, spec.obs_dim, spec.act_dim, self.NUM_CRITICS, seed=seed + 1)
        self.total_steps = 0
        self._lam = self.LAM_MIN
        self._lam_applied = self.LAM_MIN
        self._lam_train = self.LAM_MIN
        self._a_rl = np.zeros(spec.act_dim, dtype=np.float64)
        self._u_log, self._lam_log = [], []

    def set_training(self, training):
        training = bool(training)
        if self.training and not training:
            self._lam_train = self._lam
            self._lam = self.LAM_MIN
        elif training and not self.training:
            self._lam = self._lam_train
        super().set_training(training)

    def context(self):
        return float(self._lam)

    def authority(self):
        return float(self._lam_applied)

    def uncertainty(self, obs: np.ndarray, a_rl: np.ndarray) -> float:
        """Eq. 4: population standard deviation across the online critic ensemble."""
        q = self.core.q_values(np.asarray(obs)[None], np.asarray(a_rl)[None]).reshape(self.NUM_CRITICS)
        return float(np.sqrt(np.mean((q - np.mean(q)) ** 2)))

    def _next_weight(self, u: float) -> float:
        if self.training and self.total_steps + 1 < self.adapt_start:
            return float(self.rng.uniform(self.LAM_MIN, self.LAM_WARMUP_MAX))
        return weight_from_uncertainty(u, self.LAM_MIN, self.LAM_MAX, self.U_MIN, self.U_MAX)

    def act(self, obs, a_prior, info):
        if not self.training:
            a_rl = self.core.mean_action(obs)
        elif self.total_steps < self.random_steps:
            a_rl = self.rng.uniform(-1.0, 1.0, size=self.spec.act_dim)
        else:
            a_rl = self.core.sample_action(obs)
        a_rl = np.asarray(a_rl, dtype=np.float64)
        lam = self._lam
        a_mix = (1.0 - lam) * np.asarray(a_prior, dtype=np.float64) + lam * a_rl
        u = self.uncertainty(obs, a_rl)
        self._lam_applied = lam
        self._a_rl = a_rl
        self._lam = self._next_weight(u)
        if self.training:
            self._u_log.append(u)
            self._lam_log.append(lam)
        return a_mix

    def observe(self, t: Transition) -> None:
        next_obs = np.array(t.next_obs, dtype=np.float32)
        next_obs[-1] = t.obs[-1]
        mask = self.rng.random(self.NUM_CRITICS) < self.MASK_RATE
        discount = 0.0 if t.done else self.GAMMA
        self.replay.add_masked(t.obs, self._a_rl, t.reward, next_obs, discount, mask)
        self.total_steps += 1
        if self.total_steps > self.random_steps:
            self._update()

    def _update(self) -> None:
        for _ in range(self.utd):
            batch = self.replay.sample(self.batch_size)
            self.core.gradient_step(batch, update_actor=False)
        self.core.actor_step(batch["obs"])

    def end_lap(self, summary: Dict[str, Any]) -> None:
        if not summary["completed"]:
            self._lam = self.LAM_MIN

    def lap_label(self) -> str:
        if self.total_steps < self.random_steps:
            return "random"
        return "low_weight" if self.total_steps < self.adapt_start else "adaptive"

    def diagnostics(self) -> Dict[str, Any]:
        u = np.asarray(self._u_log, dtype=np.float64)
        lam = np.asarray(self._lam_log, dtype=np.float64)
        out: Dict[str, Any] = {
            "env_steps": self.total_steps,
            "critic_updates": self.core.grad_steps,
            "entropy_coef": self.core.ent,
        }
        if u.size:
            out.update(
                u_p05=float(np.percentile(u, 5)),
                u_p50=float(np.percentile(u, 50)),
                u_p95=float(np.percentile(u, 95)),
                lambda_mean=float(np.mean(lam)),
            )
        return out
