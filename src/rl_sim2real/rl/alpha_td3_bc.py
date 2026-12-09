"""Alpha-Conditioned TD3+BC (DroQ-style LayerNorm MLP) for Online 3D Quadrotor & Rover Sim2Real Handover.

Implements the exact architecture and update rules from:
  `docs/2026-11-04-lap-aligned-vs-continuous-update-experiment-spec.md`

Supports arbitrary `obs_dim` and `action_dim` (e.g., `action_dim = 2` for Wave Rover `[v, omega]`
and `action_dim = 3` for `safe-control-gym` 3D Quadrotor `[ax, ay, az]`).
"""
import math
import os
import time
import numpy as np


def _layer_norm_forward(x, gamma, beta, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = diff * inv_std
    out = gamma * x_hat + beta
    cache = (x_hat, inv_std, gamma)
    return out, cache


def _layer_norm_backward(dout, cache):
    x_hat, inv_std, gamma = cache
    d = dout.shape[-1]
    dgamma = np.sum(dout * x_hat, axis=0)
    dbeta = np.sum(dout, axis=0)
    dx_hat = dout * gamma
    dx = (inv_std / float(d)) * (
        float(d) * dx_hat
        - np.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


class LayerNormMLP:
    """2-hidden-layer MLP (`in_dim -> h1 -> h2 -> out_dim`) with LayerNorm + ReLU on hidden layers
    and optional `tanh` output activation (for Actor) or linear output (for Critic).
    """

    def __init__(self, in_dim, hidden_dims=(128, 128), out_dim=3, tanh_output=False, seed=42):
        self.in_dim = int(in_dim)
        self.h1, self.h2 = int(hidden_dims[0]), int(hidden_dims[1])
        self.out_dim = int(out_dim)
        self.tanh_output = bool(tanh_output)

        rng = np.random.default_rng(seed)
        s1 = math.sqrt(2.0 / self.in_dim)
        s2 = math.sqrt(2.0 / self.h1)
        s3 = 0.015 if self.tanh_output else math.sqrt(1.0 / self.h2)

        self.params = {
            "W1": rng.normal(0.0, s1, size=(self.in_dim, self.h1)).astype(np.float32),
            "b1": np.zeros(self.h1, dtype=np.float32),
            "g1": np.ones(self.h1, dtype=np.float32),
            "beta1": np.zeros(self.h1, dtype=np.float32),
            "W2": rng.normal(0.0, s2, size=(self.h1, self.h2)).astype(np.float32),
            "b2": np.zeros(self.h2, dtype=np.float32),
            "g2": np.ones(self.h2, dtype=np.float32),
            "beta2": np.zeros(self.h2, dtype=np.float32),
            "W3": rng.normal(0.0, s3, size=(self.h2, self.out_dim)).astype(np.float32),
            "b3": np.zeros(self.out_dim, dtype=np.float32),
        }
        self.W_skip = np.zeros((self.in_dim, self.out_dim), dtype=np.float32)
        self.b_skip = np.zeros(self.out_dim, dtype=np.float32)

    def copy(self):
        new_net = LayerNormMLP(
            self.in_dim,
            hidden_dims=(self.h1, self.h2),
            out_dim=self.out_dim,
            tanh_output=self.tanh_output,
        )
        new_net.params = {k: v.copy() for k, v in self.params.items()}
        new_net.W_skip = self.W_skip.copy()
        new_net.b_skip = self.b_skip.copy()
        return new_net

    def copy_from(self, other):
        for k, v in other.params.items():
            self.params[k][:] = v
        self.W_skip[:] = other.W_skip
        self.b_skip[:] = other.b_skip

    def polyak_from(self, other, tau):
        tau = float(tau)
        one_minus_tau = 1.0 - tau
        for k, v in other.params.items():
            self.params[k][:] = one_minus_tau * self.params[k] + tau * v
        self.W_skip[:] = one_minus_tau * self.W_skip + tau * other.W_skip
        self.b_skip[:] = one_minus_tau * self.b_skip + tau * other.b_skip

    def forward(self, x, return_cache=False):
        single = x.ndim == 1
        x_in = np.asarray(x, dtype=np.float32)
        if single:
            x_in = x_in[None, :]

        p = self.params
        z1 = x_in @ p["W1"] + p["b1"]
        n1, ln1_cache = _layer_norm_forward(z1, p["g1"], p["beta1"])
        a1 = np.maximum(n1, 0.0)

        z2 = a1 @ p["W2"] + p["b2"]
        n2, ln2_cache = _layer_norm_forward(z2, p["g2"], p["beta2"])
        a2 = np.maximum(n2, 0.0)

        z3 = a2 @ p["W3"] + p["b3"] + (x_in @ self.W_skip + self.b_skip)
        out = np.tanh(z3) if self.tanh_output else z3

        if not return_cache:
            return out[0] if single else out

        cache = {
            "x_in": x_in,
            "n1": n1,
            "ln1_cache": ln1_cache,
            "a1": a1,
            "n2": n2,
            "ln2_cache": ln2_cache,
            "a2": a2,
            "out": out,
        }
        return out, cache

    def backward(self, dout, cache, compute_weight_grad=True):
        p = self.params
        if self.tanh_output:
            dz3 = dout * (1.0 - cache["out"] * cache["out"])
        else:
            dz3 = dout

        grads = {}
        if compute_weight_grad:
            grads["W3"] = cache["a2"].T @ dz3
            grads["b3"] = np.sum(dz3, axis=0)

        da2 = dz3 @ p["W3"].T
        dn2 = da2 * (cache["n2"] > 0.0)
        dz2, dg2, dbeta2 = _layer_norm_backward(dn2, cache["ln2_cache"])
        if compute_weight_grad:
            grads["g2"] = dg2
            grads["beta2"] = dbeta2
            grads["W2"] = cache["a1"].T @ dz2
            grads["b2"] = np.sum(dz2, axis=0)

        da1 = dz2 @ p["W2"].T
        dn1 = da1 * (cache["n1"] > 0.0)
        dz1, dg1, dbeta1 = _layer_norm_backward(dn1, cache["ln1_cache"])
        if compute_weight_grad:
            grads["g1"] = dg1
            grads["beta1"] = dbeta1
            grads["W1"] = cache["x_in"].T @ dz1
            grads["b1"] = np.sum(dz1, axis=0)

        dx_in = dz1 @ p["W1"].T + dz3 @ self.W_skip.T
        return dx_in, grads


class _AdamOptimizer:
    def __init__(self, params_dict, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, max_grad_norm=10.0):
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.max_grad_norm = float(max_grad_norm)
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params_dict.items()}
        self.v = {k: np.zeros_like(v) for k, v in params_dict.items()}

    def step(self, params_dict, grads_dict):
        self.t += 1
        if self.max_grad_norm > 0.0:
            sq_norm = sum(float(np.sum(g * g)) for g in grads_dict.values())
            total_norm = math.sqrt(max(sq_norm, 0.0))
            if total_norm > self.max_grad_norm:
                scale = self.max_grad_norm / (total_norm + 1e-8)
                grads_dict = {k: g * scale for k, g in grads_dict.items()}

        b1_corr = 1.0 - (self.beta1 ** self.t)
        b2_corr = 1.0 - (self.beta2 ** self.t)
        step_size = self.lr * math.sqrt(b2_corr) / b1_corr

        for k, param in params_dict.items():
            g = grads_dict[k]
            m_k = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            v_k = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            self.m[k] = m_k
            self.v[k] = v_k
            param -= (step_size * m_k / (np.sqrt(v_k) + self.eps)).astype(np.float32)


class CombinedReplayBuffer:
    """Ring buffer with 50/50 recent + full-buffer sampling."""

    def __init__(self, capacity=20000, obs_dim=18, action_dim=3, recent_window=500, seed=42):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.recent_window = int(recent_window)
        self.rng = np.random.default_rng(seed)

        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.a_pp = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.a_rl = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.a_blend = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.a_applied = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.reward = np.zeros(self.capacity, dtype=np.float32)
        self.alpha_pp = np.ones(self.capacity, dtype=np.float32)
        self.alpha_rl = np.zeros(self.capacity, dtype=np.float32)
        self.shield = np.zeros(self.capacity, dtype=np.int32)
        self.done = np.zeros(self.capacity, dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(self, obs, a_pp, a_rl, a_blend, a_applied, reward, next_obs, done, alpha_pp, shield=0):
        i = self.ptr
        self.obs[i] = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        self.next_obs[i] = np.asarray(next_obs, dtype=np.float32).reshape(self.obs_dim)
        self.a_pp[i] = np.asarray(a_pp, dtype=np.float32).reshape(self.action_dim)
        self.a_rl[i] = np.asarray(a_rl, dtype=np.float32).reshape(self.action_dim)
        self.a_blend[i] = np.asarray(a_blend, dtype=np.float32).reshape(self.action_dim)
        self.a_applied[i] = np.asarray(a_applied, dtype=np.float32).reshape(self.action_dim)
        self.reward[i] = float(reward)
        self.done[i] = 1.0 if bool(done) else 0.0
        self.alpha_pp[i] = float(alpha_pp)
        self.alpha_rl[i] = float(1.0 - float(alpha_pp))
        self.shield[i] = int(shield)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size=64):
        if self.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        b_full = int(batch_size) // 2
        b_recent = int(batch_size) - b_full

        idx_full = self.rng.integers(0, self.size, size=b_full)
        win = min(self.size, self.recent_window)
        recent_offsets = self.rng.integers(1, win + 1, size=b_recent)
        idx_recent = (
            (self.ptr - recent_offsets) % self.size
            if self.size == self.capacity
            else (self.ptr - recent_offsets)
        )
        idx = np.concatenate([idx_full, idx_recent])
        return {
            "obs": self.obs[idx],
            "next_obs": self.next_obs[idx],
            "a_pp": self.a_pp[idx],
            "a_rl": self.a_rl[idx],
            "a_blend": self.a_blend[idx],
            "a_applied": self.a_applied[idx],
            "reward": self.reward[idx],
            "done": self.done[idx],
            "alpha_pp": self.alpha_pp[idx],
        }


class AlphaTD3BC:
    """Model-Free Alpha-Conditioned TD3+BC Learner & Execution Policy."""

    VALID_SYNC_MODES = (
        "lap_aligned",
        "continuous_hard",
        "continuous_polyak",
        "inline_synchronous_jitter",
    )

    def __init__(
        self,
        obs_dim=18,
        action_dim=3,
        hidden_dims=(128, 128),
        lr=3e-4,
        gamma=0.98,
        tau_target=0.01,
        policy_noise=0.08,
        noise_clip=0.20,
        lambda_bc=2.5,
        batch_size=64,
        update_every_steps=4,
        grad_steps_per_update=2,
        min_buffer_size=100,
        sync_mode="lap_aligned",
        beta_sync=0.15,
        residual_prior=True,
        residual_scale=0.45,
        buffer_capacity=20000,
        recent_window=500,
        seed=42,
    ):
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.tau_target = float(tau_target)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.lambda_bc = float(lambda_bc)
        self.batch_size = int(batch_size)
        self.update_every_steps = max(1, int(update_every_steps))
        self.grad_steps_per_update = max(1, int(grad_steps_per_update))
        self.min_buffer_size = max(1, int(min_buffer_size))
        self.sync_mode = str(sync_mode) if str(sync_mode) in self.VALID_SYNC_MODES else "lap_aligned"
        self.beta_sync = float(beta_sync)
        self.residual_prior = bool(residual_prior)
        self.residual_scale = float(residual_scale)
        self.rng = np.random.default_rng(seed)

        self.actor = LayerNormMLP(
            self.obs_dim, hidden_dims=self.hidden_dims, out_dim=self.action_dim, tanh_output=True, seed=seed
        )
        self.critic1 = LayerNormMLP(
            self.obs_dim + self.action_dim,
            hidden_dims=self.hidden_dims,
            out_dim=1,
            tanh_output=False,
            seed=seed + 1,
        )
        self.critic2 = LayerNormMLP(
            self.obs_dim + self.action_dim,
            hidden_dims=self.hidden_dims,
            out_dim=1,
            tanh_output=False,
            seed=seed + 2,
        )

        self.actor_target = self.actor.copy()
        self.critic1_target = self.critic1.copy()
        self.critic2_target = self.critic2.copy()
        self.actor_exec = self.actor.copy()

        self.actor_opt = _AdamOptimizer(self.actor.params, lr=self.lr)
        self.critic1_opt = _AdamOptimizer(self.critic1.params, lr=self.lr)
        self.critic2_opt = _AdamOptimizer(self.critic2.params, lr=self.lr)

        self.replay = CombinedReplayBuffer(
            capacity=buffer_capacity,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            recent_window=recent_window,
            seed=seed + 3,
        )

        self.total_grad_steps = 0
        self.total_sync_events = 0
        self.last_metrics = {
            "actor_loss": 0.0,
            "bc_loss": 0.0,
            "critic_loss": 0.0,
            "q_mean": 0.0,
            "q_scale": 1.0,
            "grad_steps": 0,
            "sync_events": 0,
            "train_step_ms": 0.0,
        }

    def act_exec(self, obs, a_prior=None):
        t0 = time.perf_counter()
        obs_arr = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        a_raw = self.actor_exec.forward(obs_arr, return_cache=False)
        if self.residual_prior and a_prior is not None:
            a_p = np.asarray(a_prior, dtype=np.float32).reshape(self.action_dim)
            a_rl = a_p + self.residual_scale * a_raw
        else:
            a_rl = a_raw
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return np.clip(a_rl, -1.0, 1.0).astype(np.float32), float(infer_ms)

    def act_learner(self, obs, a_prior=None):
        obs_arr = np.asarray(obs, dtype=np.float32)
        a_raw = self.actor.forward(obs_arr, return_cache=False)
        if self.residual_prior and a_prior is not None:
            a_p = np.asarray(a_prior, dtype=np.float32)
            a_raw = a_p + self.residual_scale * a_raw
        return np.clip(a_raw, -1.0, 1.0).astype(np.float32)

    def on_lap_boundary(self):
        if self.sync_mode == "lap_aligned":
            self.actor_exec.copy_from(self.actor)
            self.total_sync_events += 1
            return True
        return False

    def _sync_after_learner_update(self):
        if self.sync_mode in ("continuous_hard", "inline_synchronous_jitter"):
            self.actor_exec.copy_from(self.actor)
            self.total_sync_events += 1
        elif self.sync_mode == "continuous_polyak":
            self.actor_exec.polyak_from(self.actor, self.beta_sync)
            self.total_sync_events += 1

    def _single_gradient_step(self):
        batch = self.replay.sample(self.batch_size)
        obs = batch["obs"]
        next_obs = batch["next_obs"]
        a_prior = batch["a_pp"]
        a_taken = batch["a_applied"]
        rewards = batch["reward"][:, None]
        dones = batch["done"][:, None]
        alpha_i = batch["alpha_pp"][:, None]
        bsz = float(obs.shape[0])

        # 1. Clipped Double-Q TD Target
        next_a_raw = self.actor_target.forward(next_obs, return_cache=False)
        if self.residual_prior:
            next_a_base = a_prior + self.residual_scale * next_a_raw
        else:
            next_a_base = next_a_raw
        noise = np.clip(
            self.rng.normal(0.0, self.policy_noise, size=next_a_base.shape),
            -self.noise_clip,
            self.noise_clip,
        ).astype(np.float32)
        next_a = np.clip(next_a_base + noise, -1.0, 1.0)
        next_critic_in = np.concatenate([next_obs, next_a], axis=-1)
        q1_targ = self.critic1_target.forward(next_critic_in, return_cache=False)
        q2_targ = self.critic2_target.forward(next_critic_in, return_cache=False)
        q_targ_min = np.minimum(q1_targ, q2_targ)
        td_target = rewards + self.gamma * (1.0 - dones) * q_targ_min

        # 2. Twin Critic Update
        critic_in = np.concatenate([obs, a_taken], axis=-1)
        q1_pred, c1_cache = self.critic1.forward(critic_in, return_cache=True)
        q2_pred, c2_cache = self.critic2.forward(critic_in, return_cache=True)

        diff1 = q1_pred - td_target
        diff2 = q2_pred - td_target
        critic_loss = float(np.mean(diff1 * diff1 + diff2 * diff2))

        dq1 = (2.0 / bsz) * diff1
        dq2 = (2.0 / bsz) * diff2
        _, grads_c1 = self.critic1.backward(dq1, c1_cache, compute_weight_grad=True)
        _, grads_c2 = self.critic2.backward(dq2, c2_cache, compute_weight_grad=True)
        self.critic1_opt.step(self.critic1.params, grads_c1)
        self.critic2_opt.step(self.critic2.params, grads_c2)

        # 3. Coupled Actor Update (every 2 critic updates or every step)
        prior_critic_in = np.concatenate([obs, a_prior], axis=-1)
        q1_at_prior = self.critic1.forward(prior_critic_in, return_cache=False)
        q_scale = max(float(np.mean(np.abs(q1_at_prior))), 1.0)

        a_raw, actor_cache = self.actor.forward(obs, return_cache=True)
        if self.residual_prior:
            a_pi = np.clip(a_prior + self.residual_scale * a_raw, -1.0, 1.0)
        else:
            a_pi = a_raw
        pi_critic_in = np.concatenate([obs, a_pi], axis=-1)
        q1_pi, c1_pi_cache = self.critic1.forward(pi_critic_in, return_cache=True)

        bc_diff = a_pi - a_prior
        bc_sq = np.sum(bc_diff * bc_diff, axis=-1, keepdims=True)
        bc_loss = float(np.mean(self.lambda_bc * alpha_i * bc_sq))
        q_term = float(np.mean(-((1.0 - alpha_i) / q_scale) * q1_pi))
        actor_loss = q_term + bc_loss

        dq1_pi = -((1.0 - alpha_i) / (bsz * q_scale)).astype(np.float32)
        d_critic_in, _ = self.critic1.backward(dq1_pi, c1_pi_cache, compute_weight_grad=False)
        da_from_q = d_critic_in[:, self.obs_dim :]

        da_from_bc = ((2.0 * self.lambda_bc / bsz) * alpha_i * bc_diff).astype(np.float32)
        da_total = da_from_q + da_from_bc
        if self.residual_prior:
            da_total = da_total * self.residual_scale

        _, grads_actor = self.actor.backward(da_total, actor_cache, compute_weight_grad=True)
        self.actor_opt.step(self.actor.params, grads_actor)

        # 4. Target Polyak Update
        self.actor_target.polyak_from(self.actor, self.tau_target)
        self.critic1_target.polyak_from(self.critic1, self.tau_target)
        self.critic2_target.polyak_from(self.critic2, self.tau_target)

        self.total_grad_steps += 1
        return {
            "actor_loss": actor_loss,
            "bc_loss": bc_loss,
            "critic_loss": critic_loss,
            "q_mean": float(np.mean(q1_pi)),
            "q_scale": q_scale,
        }

    def update(self, num_grad_steps=None):
        if self.replay.size < self.min_buffer_size:
            return None
        n_steps = int(num_grad_steps) if num_grad_steps is not None else self.grad_steps_per_update
        t0 = time.perf_counter()
        metrics_acc = []
        for _ in range(n_steps):
            metrics_acc.append(self._single_gradient_step())
        self._sync_after_learner_update()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        out = {
            "actor_loss": float(np.mean([m["actor_loss"] for m in metrics_acc])),
            "bc_loss": float(np.mean([m["bc_loss"] for m in metrics_acc])),
            "critic_loss": float(np.mean([m["critic_loss"] for m in metrics_acc])),
            "q_mean": float(np.mean([m["q_mean"] for m in metrics_acc])),
            "q_scale": float(np.mean([m["q_scale"] for m in metrics_acc])),
            "grad_steps": int(self.total_grad_steps),
            "sync_events": int(self.total_sync_events),
            "sync_mode": self.sync_mode,
            "train_step_ms": float(elapsed_ms),
        }
        self.last_metrics = out
        return out
