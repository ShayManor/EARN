"""`OnlineEnv` adapters. `SpotSimEnv` wraps `SimSpotFigure8Client` on the walked hardware spline."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from rl_sim2real.online.base import EnvSpec, OnlineEnv
from rl_sim2real.spot_real.controllers import (
    ACT_DIM_SPOT_F8,
    OBS_DIM_SPOT_F8,
    SpotCorridorShield,
    SpotPurePursuitController,
    build_spot_f8_obs,
    compute_step_reward,
)
from rl_sim2real.spot_real.frenet_spline import TrackSpline
from rl_sim2real.spot_real.spot_client import RunFrame, SimSpotFigure8Client

REPO_ROOT = Path(__file__).resolve().parents[3]
HARDWARE_SPLINE = REPO_ROOT / "spot_figure8_results" / "figure8_spline.json"


class _NoJumpDisturbanceClient(SimSpotFigure8Client):
    """Sensitivity variant: removes the simulator's random slip and tilt on large command jumps."""

    def send_velocity(self, vx: float, vy: float, wz: float, duration: Optional[float] = None) -> None:
        v_fwd, v_lat, w_max = self.vel_limits
        self._prev_cmd = np.array(
            [
                float(np.clip(vx, -self.reverse_limit, v_fwd)),
                float(np.clip(vy, -v_lat, v_lat)),
                float(np.clip(wz, -w_max, w_max)),
            ],
            dtype=np.float64,
        )
        super().send_velocity(vx, vy, wz, duration)


class CleanPurePursuit(SpotPurePursuitController):
    """Textbook Pure Pursuit: drops the extra lookahead and yaw attenuation above 0.78 m/s."""

    def compute_action(self, rx, ry, ryaw, s_t, speed_override_m_s=None):
        v_targ = self.v_target_m_s if speed_override_m_s is None else float(speed_override_m_s)
        track_scale = max(1.0, self.spline.lap_length / 8.1)
        L_d = max(0.35, track_scale * (self.lookahead_m + 0.25 * max(0.0, v_targ - 0.40)))
        X_L, Y_L, _, kappa_L = self.spline.query_at_s(float(s_t) + L_d)
        dx, dy = X_L - float(rx), Y_L - float(ry)
        c_psi, s_psi = math.cos(float(ryaw)), math.sin(float(ryaw))
        y_L_body = -dx * s_psi + dy * c_psi
        kappa_pp = (2.0 * y_L_body) / (L_d * L_d)
        slow_factor = max(self.min_speed_factor, 1.0 - self.k_slow * abs(kappa_pp) * track_scale)
        vx_des = v_targ * slow_factor
        wz_des = self.k_omega * kappa_pp * max(0.45, vx_des)
        v_fwd_max, _, w_max = self.vel_limits
        act = np.array(
            [float(np.clip(vx_des / v_fwd_max, -1.0, 1.0)), 0.0, float(np.clip(wz_des / w_max, -1.0, 1.0))],
            dtype=np.float64,
        )
        return act, {"vx_des": vx_des, "wz_des": wz_des, "kappa_pp": kappa_pp, "kappa_L": kappa_L, "lookahead_m": L_d}


class SpotSimEnv(OnlineEnv):
    """Figure-8 task on the 17.04 m hardware spline, with the hardware corridor and reward."""

    def __init__(
        self,
        v_target_m_s: float = 0.70,
        jump_disturbance: bool = True,
        clean_prior: bool = False,
        max_cte_m: float = 0.42,
        spline_path: Optional[str] = None,
        controller: str = "pp",
        controller_kwargs: Optional[Dict[str, Any]] = None,
        hw_calibrated: Any = False,
    ) -> None:
        self.controller = str(controller)
        # False, or the slip extrapolation above the hardware data: "hold" (True) or "rise"; see `_calibrated_send`.
        self.hw_calibrated = "hold" if hw_calibrated is True else hw_calibrated
        self.controller_kwargs = dict(controller_kwargs or {})
        self.spline = TrackSpline.load(str(REPO_ROOT / spline_path) if spline_path else str(HARDWARE_SPLINE))
        self.v_target_m_s = float(v_target_m_s)
        self.jump_disturbance = bool(jump_disturbance)
        self.clean_prior = bool(clean_prior)
        self.shield = SpotCorridorShield(max_cte_m=max_cte_m)
        self.frame = RunFrame((0.0, 0.0, 0.0), tag_id=0)
        hz = 20.0
        self.spec = EnvSpec(
            obs_dim=OBS_DIM_SPOT_F8,
            act_dim=ACT_DIM_SPOT_F8,
            control_hz=hz,
            lap_length_m=float(self.spline.lap_length),
            action_names=("vx", "vy", "wz"),
            action_scale=(1.5, 0.5, 1.5),
            nominal_steps_per_lap=int(round(self.spline.lap_length / 0.58 * hz)),
        )

    def start_run(self, seed: int) -> None:
        cls = SimSpotFigure8Client if self.jump_disturbance else _NoJumpDisturbanceClient
        self.client = cls(seed=seed)
        pp_cls = CleanPurePursuit if self.clean_prior else SpotPurePursuitController
        self.pp = pp_cls(spline=self.spline, vel_limits=self.client.vel_limits, v_target_m_s=self.v_target_m_s)
        if self.controller != "pp":
            from rl_sim2real.online import classical

            cls = {"lqr": classical.SpotFrenetLQR, "mpc": classical.SpotMPC}[self.controller]
            ckw = dict(self.controller_kwargs)
            if self.hw_calibrated:  # identify the plant the controller will run on
                ckw.setdefault("model", classical.identify_spot(hw_calibrated=self.hw_calibrated))
            self.ctrl = cls(self.spline, self.client.vel_limits, v=self.v_target_m_s, **ckw)
        self.rng = np.random.default_rng(seed + 7919)
        self._noise_rng = np.random.default_rng(seed + 104729)
        self._vx_noise = 0.0
        self._prev_action = np.zeros(ACT_DIM_SPOT_F8, dtype=np.float64)
        self._place_at_start()

    def _place_at_start(self) -> None:
        x0, y0, psi0, _ = self.spline.query_at_s(0.0)
        self.client.set_pose(
            x0 + float(self.rng.normal(0.0, 0.012)),
            y0 + float(self.rng.normal(0.0, 0.012)),
            psi0 + float(self.rng.normal(0.0, 0.02)),
        )
        self.spline.reset_tracking(0.0)
        self._read_state()
        self._s_lap_start = float(self.frenet["s_unwrapped"])

    def _read_state(self) -> None:
        self._ctrl_cache = None
        self.state = self.client.get_state()
        self.rx, self.ry, self.ryaw = self.frame.to_run(self.state["x"], self.state["y"], self.state["yaw"])
        self.frenet = self.spline.project(self.rx, self.ry, self.ryaw, self.state["vx"], self.state["vy"])

    def begin_lap(self) -> None:
        self._read_state()
        self._s_lap_start = float(self.frenet["s_unwrapped"])
        self._step = 0

    def observation(self, context: float) -> np.ndarray:
        return build_spot_f8_obs(self.frenet, self.state, self.spline, self._prev_action, context)

    def prior_action(self) -> np.ndarray:
        if getattr(self, "controller", "pp") != "pp":  # `SpotHardwareEnv` skips this class's `__init__`
            # The controller's internal state advances once per tick, however many times the harness asks.
            if self._ctrl_cache is None:
                self._ctrl_cache = self.ctrl.compute(self.frenet, self.state)
            return self._ctrl_cache.copy()
        a, _ = self.pp.compute_action(self.rx, self.ry, self.ryaw, self.frenet["s"])
        return a

    def step_info(self) -> Dict[str, Any]:
        progress = (float(self.frenet["s_unwrapped"]) - self._s_lap_start) / self.spline.lap_length
        return {
            "s_frac": float(np.clip(progress, 0.0, 0.999999)),
            "step_in_lap": self._step,
            "kappa": float(self.frenet["kappa"]),
            "e_y": float(self.frenet["e_y"]),
            "e_psi": float(self.frenet["e_psi"]),
        }

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        self._step += 1
        jump = float(np.max(np.abs(action - self._prev_action)))
        self._prev_action = np.asarray(action, dtype=np.float64).copy()
        if getattr(self, "hw_calibrated", False):
            self._calibrated_send(action)
        else:
            self.client.send_velocity(*self.client.scale_action(action))
        self._read_state()
        violated, reason = self.shield.check_violation(self.frenet, self.state)
        reward = compute_step_reward(self.frenet, self.state, jump, violated)
        complete = (float(self.frenet["s_unwrapped"]) - self._s_lap_start) >= (self.spline.lap_length - 0.05)
        return {
            "reward": reward,
            "crashed": bool(violated),
            "crash_reason": reason if violated else "",
            "lap_complete": bool(complete),
            "metrics": {
                "cte_cm": float(self.frenet["e_y_cm"]),
                "speed_m_s": math.hypot(self.state["vx"], self.state["vy"]),
                "s_dot_m_s": float(self.frenet["s_dot"]),
                "tilt_deg": float(self.state.get("tilt_deg", 0.0)),
                "x": float(self.rx),
                "y": float(self.ry),
            },
        }

    # Outward slip `vy = -c(vx) vx wz` fit per forward-speed bin to the vision pose in all hardware oval runs (rows with
    # no lateral command): 0.102 at 0.6 m/s, 0.061 at 0.8, 0.066 at 1.0, 0.092 at 1.2. Above 1.2 m/s the hardware has
    # 43 samples, too few to fit, so the slip either holds at 0.092 ("hold") or keeps the 1.0-1.2 m/s slope ("rise").
    HW_SLIP = ((0.6, 0.102), (0.8, 0.061), (1.0, 0.066), (1.2, 0.092))
    HW_NOISE = 0.5

    def _hw_slip(self, v: float) -> float:
        xs, cs = zip(*self.HW_SLIP)
        if v > xs[-1] and self.hw_calibrated == "rise":
            return cs[-1] + (cs[-1] - cs[-2]) / (xs[-1] - xs[-2]) * (v - xs[-1])
        return float(np.interp(v, xs, cs))

    def _calibrated_send(self, action: np.ndarray) -> None:
        """One tick of the simulator, corrected to fit hardware telemetry on the oval.

        The simulator's own outward slip (`0.36 vx wz`, growing with speed) is replaced by the hardware slip curve
        `HW_SLIP`. Per-tick body-velocity noise is sized to the one-step residual of a first-order lag fit to hardware
        odometry, scaled by `HW_NOISE`, which is set so simulated Pure Pursuit matches hardware Pure Pursuit.
        """
        c = self.client
        yaw0, speed0 = c.yaw, math.hypot(c.vx, c.vy)
        c.send_velocity(*c.scale_action(action))
        sim_slip = 0.36 * (1.0 + 1.15 * max(0.0, speed0 - 0.55))
        removed = (sim_slip - self._hw_slip(abs(c.vx))) * c.vx * c.wz
        c.x -= math.sin(yaw0) * removed * c.control_period
        c.y += math.cos(yaw0) * removed * c.control_period
        speed = max(abs(c.vx), 0.3)
        e = self._noise_rng.standard_normal(3) * self.HW_NOISE
        self._vx_noise = 0.5 * self._vx_noise + math.sqrt(0.75) * 0.11 * speed * e[0]
        c.vx += self._vx_noise
        c.vy += 0.02 * speed * e[1]
        c.wz += 0.04 * speed * e[2]

    def recover(self) -> None:
        self.client.stop()
        self._prev_action = np.zeros(ACT_DIM_SPOT_F8, dtype=np.float64)
        if hasattr(getattr(self, "ctrl", None), "reset"):
            self.ctrl.reset()
        self._place_at_start()

    def max_steps_per_lap(self) -> int:
        return int(math.ceil(1.65 * self.spline.lap_length / 0.45 * self.spec.control_hz))
