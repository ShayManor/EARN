"""`OnlineEnv` adapter for Franka figure-8 wiping: `ArmWipeEnv` wraps `Sim2RealPerturbedFrankaWipeEnv`.

Metric mapping: a lap is one figure-8 cycle, lap time is cycle time, CTE is path error on the table, and
`fz_err_n` is the normal-force error. A crash is contact loss, force over the limit, or leaving the corridor.

Task-space action, normalized: [tangential force, normal force, lateral force]. The last axis is the lateral
correction, as ILC and DFLF expect of a steering axis. Tool orientation and the elbow null space stay on the
prior's fixed low-level loop for every method.

Audit of the wrapped env: `alpha_context` only enters its own observation, which this adapter does not use, and
nothing else reads a method, a sync mode, or a lap index. Its action-jump force is physics on the action, but the
source turns it off near the crossover (`is_crossover_sync_window`), where lap-boundary syncs land.
`jump_gate_crossover=False`, the default, removes that exemption so the force applies at every phase.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from rl_sim2real.envs.franka_wipe_figure8_env import (
    FrankaWipeConfig,
    FrankaWipeSim2RealConfig,
    OSCForceFigure8PriorController,
    Sim2RealPerturbedFrankaWipeEnv,
)
from rl_sim2real.online.base import EnvSpec, OnlineEnv


class _Wipe(Sim2RealPerturbedFrankaWipeEnv):
    jump_gate_crossover = False

    def is_crossover_sync_window(self, s: Optional[float] = None) -> bool:
        return self.jump_gate_crossover and super().is_crossover_sync_window(s)


class ArmWipeEnv(OnlineEnv):
    OBS_DIM = 22
    ACT_DIM = 3

    def __init__(
        self,
        speed_scale: float = 1.0,
        max_cte: Optional[float] = None,
        max_fz: Optional[float] = None,
        min_fz: Optional[float] = None,
        crash_penalty: float = 30.0,
        jump_gate_crossover: bool = False,
        lobe_a: Optional[float] = None,
        lobe_b: Optional[float] = None,
        max_speed: Optional[float] = None,
        timeout_factor: float = 2.5,
        speed_reward: float = 1.0,
        sim2real: Optional[Dict[str, float]] = None,
        max_mean_fz_err: Optional[float] = None,
        controller: str = "osc",
        controller_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        # A lap that completes with mean |Fz error| above this (N) is a failed wipe, charged as a crash.
        self.max_mean_fz_err = None if max_mean_fz_err is None else float(max_mean_fz_err)
        cfg = FrankaWipeConfig()
        for k, v in dict(max_cte=max_cte, max_safe_fz=max_fz, min_safe_fz=min_fz, lobe_a=lobe_a, lobe_b=lobe_b, max_speed=max_speed).items():
            if v is not None:
                setattr(cfg, k, float(v))
        self.env = _Wipe(config=cfg, sim2real=FrankaWipeSim2RealConfig(**(sim2real or {})))
        self.env.jump_gate_crossover = bool(jump_gate_crossover)
        self.track = self.env.track
        self.prior = OSCForceFigure8PriorController(speed_scale=float(speed_scale))
        self.prior.track = self.track
        self.ctrl = None
        if controller != "osc":
            from rl_sim2real.online import classical

            cls = {"hybrid": classical.ArmHybridFF, "mpc": classical.ArmMPC}[controller]
            self.ctrl = cls(self.env, v=0.42 * float(speed_scale), **dict(controller_kwargs or {}))
        self.cfg = cfg
        self.crash_penalty = float(crash_penalty)
        self.speed_reward = float(speed_reward)
        self.timeout_factor = float(timeout_factor)
        hz = 1.0 / cfg.dt
        self.spec = EnvSpec(
            obs_dim=self.OBS_DIM,
            act_dim=self.ACT_DIM,
            control_hz=hz,
            lap_length_m=float(self.track.lap_length),
            action_names=("f_tangent", "f_normal_z", "f_lateral"),
            action_scale=(26.0, 18.0, 26.0),
            nominal_steps_per_lap=int(round(self.track.lap_length / cfg.nominal_speed * hz)),
        )

    def start_run(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed + 7919)
        self._reset()

    def _reset(self) -> None:
        self.env.reset(seed=int(self.rng.integers(0, 2**31 - 1)))
        self._prev_action = np.zeros(self.ACT_DIM)
        if self.ctrl is not None:
            self.ctrl.reset()
        self._refresh()

    def _refresh(self) -> None:
        self._ctrl_cache = None
        e = self.env
        self._raw_obs = e.get_obs()
        _, self._e_y, self._ref_psi, self._kappa = self.track.project(e.ee_pos[:2], e.phase_s)
        _, self._t, _, _ = self.track.eval_point(e.phase_s)
        self._n = np.array([-self._t[1], self._t[0]])
        speed = float(np.linalg.norm(e.ee_vel[:2]))
        heading = float(np.arctan2(e.ee_vel[1], e.ee_vel[0] + 1e-8)) if speed > 1e-3 else self._ref_psi
        self._e_psi = float(np.angle(np.exp(1j * (heading - self._ref_psi))))

    def begin_lap(self) -> None:
        self._cum_start = float(self.env.cumulative_phase)
        self._step = 0
        self._fz_err_sum = 0.0
        self._refresh()

    def observation(self, context: float) -> np.ndarray:
        e = self.env
        s = e.phase_s
        k1, k2, k3 = (self.track.eval_point(s + d)[3] for d in (0.25, 0.55, 0.90))
        fz = float(e.contact_force[2])
        v = e.ee_vel
        return np.array(
            [
                self._e_y * 10.0,
                math.sin(self._e_psi),
                math.cos(self._e_psi),
                float(v[:2] @ self._t),
                float(v[:2] @ self._n),
                float(v[2]) * 4.0,
                (fz - self.cfg.target_fz) / 15.0,
                *(np.clip(e.ee_rpy_err, -1.0, 1.0)),
                self._kappa * 0.15,
                k1 * 0.15,
                k2 * 0.15,
                k3 * 0.15,
                math.sin(s),
                math.cos(s),
                math.sin(2.0 * s),
                math.cos(2.0 * s),
                *self._prev_action,
                float(context),
            ],
            dtype=np.float64,
        )

    def prior_action(self) -> np.ndarray:
        if self.ctrl is not None:
            # The controller's internal state advances once per tick, however many times the harness asks.
            if self._ctrl_cache is None:
                self._ctrl_cache = self.ctrl.compute()
            return self._ctrl_cache.copy()
        u = self.prior.compute_action(self._raw_obs, self.env.phase_s)
        return np.clip([float(u[:2] @ self._t), float(u[2]), float(u[:2] @ self._n)], -1.0, 1.0)

    def step_info(self) -> Dict[str, Any]:
        progress = (self.env.cumulative_phase - self._cum_start) / (2.0 * math.pi)
        return {
            "s_frac": float(np.clip(progress, 0.0, 0.999999)),
            "step_in_lap": self._step,
            "kappa": float(self._kappa),
            "e_y": float(self._e_y),
            "e_psi": float(self._e_psi),
        }

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        self._step += 1
        a = np.asarray(action, dtype=np.float64)
        low = self.prior.compute_action(self._raw_obs, self.env.phase_s)
        xy = a[0] * self._t + a[2] * self._n
        _, reward, crashed, info = self.env.step(np.array([xy[0], xy[1], a[1], low[3], low[4], low[5], low[6]]))
        self._prev_action = a.copy()
        self._refresh()
        # The source reward charges 30 per crash and 2.2 per lap/s.
        reward += (self.speed_reward - 1.0) * 2.2 * info["lps"]
        if crashed:
            reward -= self.crash_penalty - 30.0
        reason = ""
        if crashed:
            reason = "corridor" if info["cte_m"] > self.cfg.max_cte else ("contact_loss" if info["fz_N"] < self.cfg.min_safe_fz else "over_force")
        progress = self.env.cumulative_phase - self._cum_start
        self._fz_err_sum += float(info["fz_err_N"])
        if (not crashed and self.max_mean_fz_err is not None and progress >= 2.0 * math.pi
                and self._fz_err_sum / self._step > self.max_mean_fz_err):
            crashed, reason = True, "poor_wipe"
            reward -= self.crash_penalty
        e = self.env
        return {
            "reward": float(reward),
            "crashed": bool(crashed),
            "crash_reason": reason,
            "lap_complete": bool(progress >= 2.0 * math.pi),
            "metrics": {
                "cte_cm": float(info["cte"]),
                "speed_m_s": float(info["speed_m_s"]),
                "s_dot_m_s": float(e.ee_vel[:2] @ self._t),
                "tilt_deg": float(info["rpy_err_deg"]),
                "fz_err_n": float(info["fz_err_N"]),
                "x": float(e.ee_pos[0]),
                "y": float(e.ee_pos[1]),
            },
        }

    def recover(self) -> None:
        self._reset()

    def max_steps_per_lap(self) -> int:
        return int(math.ceil(self.timeout_factor * self.track.lap_length / self.cfg.nominal_speed / self.cfg.dt))
