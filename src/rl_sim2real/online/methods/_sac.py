"""Shared NumPy soft actor-critic core with a configurable critic ensemble.

Reused by the DFLF, CHEQ, and JSRL modules so each one differs only in what its paper specifies.
`num_critics=2, target_subset=2` is standard SAC (Haarnoja et al., 2018). `target_subset < num_critics`
gives the REDQ target (Chen et al., 2021). Batches carry `discount` so callers can supply n-step returns.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from rl_sim2real.rl.alpha_td3_bc import LayerNormMLP, _AdamOptimizer

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
_HALF_LOG_2PI = 0.5 * np.log(2.0 * np.pi)


class SACCore:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        lr: float = 3e-4,
        tau: float = 0.005,
        num_critics: int = 2,
        target_subset: int = 2,
        init_log_ent: float = 0.0,
        target_entropy: Optional[float] = None,
        actor_mean_q: bool = False,
        seed: int = 0,
    ) -> None:
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        self.tau = float(tau)
        self.num_critics, self.target_subset = int(num_critics), int(target_subset)
        self.actor_mean_q = bool(actor_mean_q)
        self.rng = np.random.default_rng(seed)
        h = tuple(int(x) for x in hidden_dims)
        self.actor = LayerNormMLP(self.obs_dim, h, 2 * self.act_dim, tanh_output=False, seed=seed)
        self.critics = [
            LayerNormMLP(self.obs_dim + self.act_dim, h, 1, tanh_output=False, seed=seed + 1 + i)
            for i in range(self.num_critics)
        ]
        self.targets = [c.copy() for c in self.critics]
        self.actor_opt = _AdamOptimizer(self.actor.params, lr=lr, max_grad_norm=0.0)
        self.critic_opts = [_AdamOptimizer(c.params, lr=lr, max_grad_norm=0.0) for c in self.critics]
        self.log_ent = float(init_log_ent)
        self.target_entropy = float(-self.act_dim if target_entropy is None else target_entropy)
        self._ent_lr = float(lr)
        self.grad_steps = 0
        self.last_metrics: Dict[str, float] = {}

    @property
    def ent(self) -> float:
        return float(np.exp(self.log_ent))

    def _dist(self, obs: np.ndarray, actor: Optional[LayerNormMLP] = None, cache: bool = False):
        net = self.actor if actor is None else actor
        if cache:
            out, c = net.forward(obs, return_cache=True)
        else:
            out, c = net.forward(obs, return_cache=False), None
        mu = out[..., : self.act_dim]
        log_std = np.clip(out[..., self.act_dim :], LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std, c

    def _sample(self, mu: np.ndarray, log_std: np.ndarray):
        eps = self.rng.standard_normal(mu.shape).astype(mu.dtype)
        u = mu + np.exp(log_std) * eps
        a = np.tanh(u)
        logp_each = -0.5 * eps ** 2 - log_std - _HALF_LOG_2PI - np.log(1.0 - a ** 2 + 1e-6)
        return a, np.sum(logp_each, axis=-1, keepdims=True), eps

    def sample_action(self, obs: np.ndarray) -> np.ndarray:
        mu, log_std, _ = self._dist(np.asarray(obs, dtype=np.float32))
        return self._sample(mu, log_std)[0]

    def mean_action(self, obs: np.ndarray) -> np.ndarray:
        return np.tanh(self._dist(np.asarray(obs, dtype=np.float32))[0])

    def q_values(self, obs: np.ndarray, act: np.ndarray) -> np.ndarray:
        """Shape `(num_critics, batch, 1)`, using the online critics."""
        x = np.concatenate([np.asarray(obs, np.float32), np.asarray(act, np.float32)], axis=-1)
        return np.stack([c.forward(x, return_cache=False) for c in self.critics], axis=0)

    def critic_step(self, batch: Dict[str, np.ndarray]) -> float:
        obs, act = batch["obs"], batch["action"]
        rew, disc = batch["reward"].reshape(-1, 1), batch["discount"].reshape(-1, 1)
        next_obs = batch["next_obs"]
        mu, log_std, _ = self._dist(next_obs)
        next_a, next_logp, _ = self._sample(mu, log_std)
        x_next = np.concatenate([next_obs, next_a], axis=-1)
        ids = self.rng.choice(self.num_critics, size=self.target_subset, replace=False)
        q_next = np.min(np.stack([self.targets[i].forward(x_next, return_cache=False) for i in ids]), axis=0)
        y = rew + disc * (q_next - self.ent * next_logp)
        x = np.concatenate([obs, act], axis=-1)
        n = float(obs.shape[0])
        total = 0.0
        for c, opt in zip(self.critics, self.critic_opts):
            q, cache = c.forward(x, return_cache=True)
            d = q - y
            total += float(np.mean(d * d))
            _, grads = c.backward((2.0 / n) * d, cache, compute_weight_grad=True)
            opt.step(c.params, grads)
        return total / self.num_critics

    def actor_loss_grad(self, obs: np.ndarray):
        """Reparameterized actor gradient. Returns `(loss, grads, logp)`."""
        n = float(obs.shape[0])
        mu, log_std, cache = self._dist(obs, cache=True)
        a, logp, eps = self._sample(mu, log_std)
        x = np.concatenate([obs, a], axis=-1)
        critics = self.critics if self.actor_mean_q else None
        qs, dq_da = [], []
        for c in (critics if critics is not None else self.critics):
            q, cc = c.forward(x, return_cache=True)
            qs.append(q)
            dq_da.append((q, cc, c))
        q_stack = np.stack(qs)
        if self.actor_mean_q:
            weights = np.full_like(q_stack, 1.0 / self.num_critics)
            q_used = q_stack.mean(axis=0)
        else:
            idx = np.argmin(q_stack, axis=0)
            weights = np.zeros_like(q_stack)
            np.put_along_axis(weights, idx[None], 1.0, axis=0)
            q_used = q_stack.min(axis=0)
        grad_a = np.zeros_like(a)
        for w, (_, cc, c) in zip(weights, dq_da):
            d_in, _ = c.backward((-1.0 / n) * w, cc, compute_weight_grad=False)
            grad_a += d_in[:, self.obs_dim :]
        std = np.exp(log_std)
        ent = self.ent
        # d/da of alpha*logp through the tanh correction: logp contains -log(1 - a^2).
        dlogp_da = 2.0 * a / (1.0 - a ** 2 + 1e-6)
        total_a = grad_a + (ent / n) * dlogp_da
        da_du = 1.0 - a ** 2
        d_mu = total_a * da_du
        # log_std enters through u = mu + std*eps and directly through -log_std in logp.
        d_ls = total_a * da_du * std * eps - (ent / n)
        loss = float(np.mean(ent * logp - q_used))
        out_grad = np.concatenate([d_mu, d_ls], axis=-1)
        _, grads = self.actor.backward(out_grad, cache, compute_weight_grad=True)
        return loss, grads, logp

    def actor_step(self, obs: np.ndarray) -> float:
        loss, grads, logp = self.actor_loss_grad(obs)
        self.actor_opt.step(self.actor.params, grads)
        # Temperature: minimize -log_ent * (logp + target_entropy).
        self.log_ent += self._ent_lr * float(np.mean(logp + self.target_entropy))
        self.log_ent = float(np.clip(self.log_ent, -10.0, 2.0))
        return loss

    def update_targets(self) -> None:
        for t, c in zip(self.targets, self.critics):
            t.polyak_from(c, self.tau)

    def gradient_step(self, batch: Dict[str, np.ndarray], update_actor: bool = True) -> Dict[str, float]:
        m = {"critic_loss": self.critic_step(batch)}
        if update_actor:
            m["actor_loss"] = self.actor_step(batch["obs"])
        self.update_targets()
        self.grad_steps += 1
        m["ent"] = self.ent
        self.last_metrics = m
        return m


class SimpleReplay:
    """Uniform ring buffer for `(obs, action, reward, next_obs, discount)`."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, seed: int = 0) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.action = np.zeros((self.capacity, act_dim), np.float32)
        self.reward = np.zeros(self.capacity, np.float32)
        self.discount = np.zeros(self.capacity, np.float32)
        self.ptr = self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, discount) -> int:
        i = self.ptr
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_obs[i], self.discount[i] = next_obs, discount
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        idx = self.rng.integers(0, self.size, size=int(batch_size))
        return {
            "obs": self.obs[idx],
            "action": self.action[idx],
            "reward": self.reward[idx],
            "next_obs": self.next_obs[idx],
            "discount": self.discount[idx],
        }
