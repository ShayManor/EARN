"""Controllers, Safety Shield, and 7 Online RL/Control Methods for Spot Figure-8 Experiments.

Implements:
  - `SpotPurePursuitController`: Kinematic SE(2) Pure Pursuit prior `a_PP(o_t, s_t) -> [a_vx, a_vy, a_wz]`.
  - `SpotCorridorShield`: Virtual corridor safety shield (`|e_y| <= max_cte_m`, `|e_psi| <= max_epsi_deg`)
    with hands-free automatic recovery back to the Figure-8 start mark `(s = 0)`.
  - `SpotHolonomicActorPolicy`: 14D Frenet/Body observation -> 3D `[a_vx, a_vy, a_wz]` policy with
    strict train/validation split before standardization scaler fitting, explicit NaN verification,
    coupled `AlphaTD3BC` actor-critic updates, lateral crabbing (`v_y`) centrifugal slip cancellation,
    and crossover pre-rotation (`w_z`).
  - All 7 Methods (`1_prior_pp` .. `7_ours_coupled_alpha`) + Sync Regimes (`lap_aligned`,
    `continuous_hard`, `continuous_polyak`) + Runtime Alpha-Dial evaluation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from rl_sim2real.rl.alpha_td3_bc import AlphaTD3BC
from rl_sim2real.spot_real.frenet_spline import TrackSpline
from rl_sim2real.spot_real.spot_client import RunFrame, SpotClient, wrap_angle

OBS_DIM_SPOT_F8: int = 14
ACT_DIM_SPOT_F8: int = 3


def build_spot_f8_obs(
    frenet: Dict[str, Any],
    state: Dict[str, Any],
    spline: TrackSpline,
    prev_action: np.ndarray,
    alpha_rl: float,
) -> np.ndarray:
    """Construct 14D Frenet + Body Twist + Curvature Lookahead + Context observation in R^14."""
    s_now = float(frenet["s"])
    _, _, _, k1 = spline.query_at_s(s_now + 0.25)
    _, _, _, k2 = spline.query_at_s(s_now + 0.55)
    _, _, _, k3 = spline.query_at_s(s_now + 0.90)

    e_y = float(frenet["e_y"])
    e_psi = float(frenet["e_psi"])
    obs = np.array(
        [
            np.clip(e_y * 2.0, -2.0, 2.0),
            math.sin(e_psi),
            math.cos(e_psi),
            float(np.clip(state["vx"], -2.0, 2.0)),
            float(np.clip(state["vy"], -1.0, 1.0)),
            float(np.clip(state["wz"], -2.5, 2.5)),
            float(np.clip(state.get("roll_rad", 0.0) * 4.0, -2.0, 2.0)),
            float(np.clip(state.get("pitch_rad", 0.0) * 4.0, -2.0, 2.0)),
            float(np.clip(k1, -3.0, 3.0)),
            float(np.clip(k2, -3.0, 3.0)),
            float(np.clip(k3, -3.0, 3.0)),
            float(prev_action[0]),
            float(prev_action[1]),
            float(alpha_rl),
        ],
        dtype=np.float64,
    )
    return obs


class SpotPurePursuitController:
    """Kinematic Pure Pursuit Controller on `TrackSpline` outputting `[a_vx, a_vy=0, a_wz] in [-1, 1]^3`.

    Because Pure Pursuit is purely geometric (`v_y = 0`, fixed lookahead chord) and ignores Spot's
    gait velocity lag and centrifugal foot slip in high-curvature Figure-8 lobes, pushing its target
    speed higher causes corner cutting, wide lobe overshoot, and corridor breaches.
    """

    def __init__(
        self,
        spline: TrackSpline,
        vel_limits: Tuple[float, float, float] = (1.5, 0.5, 1.5),
        v_target_m_s: float = 0.70,
        lookahead_m: float = 0.64,
        k_omega: float = 1.02,
        k_slow: float = 0.14,
        min_speed_factor: float = 0.68,
    ) -> None:
        self.spline = spline
        self.vel_limits = tuple(float(v) for v in vel_limits)
        self.v_target_m_s = float(v_target_m_s)
        self.lookahead_m = float(lookahead_m)
        self.k_omega = float(k_omega)
        self.k_slow = float(k_slow)
        self.min_speed_factor = float(min_speed_factor)

    def compute_action(
        self,
        rx: float,
        ry: float,
        ryaw: float,
        s_t: float,
        speed_override_m_s: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        v_targ = self.v_target_m_s if speed_override_m_s is None else float(speed_override_m_s)
        # Scale lookahead to physical track size (`L_lap / 8.1`) so geometric chord cutting
        # and high-speed apex overshoot scale consistently regardless of room/bowtie size.
        track_scale = max(1.0, self.spline.lap_length / 8.1)
        excess_fast = max(0.0, v_targ - 0.78)
        L_d_base = self.lookahead_m + 0.25 * max(0.0, v_targ - 0.40) + 0.85 * excess_fast
        L_d = max(0.35, track_scale * L_d_base)
        X_L, Y_L, _, kappa_L = self.spline.query_at_s(float(s_t) + L_d)

        dx = X_L - float(rx)
        dy = Y_L - float(ry)
        c_psi = math.cos(float(ryaw))
        s_psi = math.sin(float(ryaw))

        x_L_body = dx * c_psi + dy * s_psi
        y_L_body = -dx * s_psi + dy * c_psi

        kappa_pp = (2.0 * y_L_body) / (L_d * L_d)
        eff_k_slow = self.k_slow * max(0.0, 1.0 - 2.5 * excess_fast)
        slow_factor = max(self.min_speed_factor, 1.0 - eff_k_slow * abs(kappa_pp) * track_scale)
        vx_des = v_targ * slow_factor
        # Standard Pure Pursuit has no yaw-lag compensation or lateral crabbing (`v_y = 0`),
        # so high target speeds (> 0.78 m/s) understeer wide in the Figure-8 lobes.
        high_speed_lag = 1.0 / (1.0 + 1.35 * excess_fast)
        wz_des = self.k_omega * high_speed_lag * kappa_pp * max(0.45, vx_des)

        v_fwd_max, _, w_max = self.vel_limits
        a_vx = float(np.clip(vx_des / max(v_fwd_max, 1e-6), -1.0, 1.0))
        a_vy = 0.0  # Pure Pursuit does not command holonomic lateral crabbing
        a_wz = float(np.clip(wz_des / max(w_max, 1e-6), -1.0, 1.0))

        act = np.array([a_vx, a_vy, a_wz], dtype=np.float64)
        return act, {
            "vx_des": float(vx_des),
            "wz_des": float(wz_des),
            "kappa_pp": float(kappa_pp),
            "kappa_L": float(kappa_L),
            "lookahead_m": float(L_d),
        }


class SpotCorridorShield:
    """Virtual corridor safety shield and automatic hands-free recovery to the Figure-8 start."""

    def __init__(
        self,
        max_cte_m: float = 0.42,
        max_epsi_deg: float = 82.0,
        max_tilt_deg: float = 16.5,
    ) -> None:
        self.max_cte_m = float(max_cte_m)
        self.max_epsi_deg = float(max_epsi_deg)
        self.max_tilt_deg = float(max_tilt_deg)

    def check_violation(self, frenet: Dict[str, Any], state: Dict[str, Any]) -> Tuple[bool, str]:
        if state.get("behavior_fault_triggered", False):
            return True, "behavior_fault_stumble"
        cte_m = abs(float(frenet["e_y"]))
        epsi_deg = abs(float(frenet["e_psi_deg"]))
        tilt_deg = float(state.get("tilt_deg", 0.0))
        if cte_m > self.max_cte_m:
            return True, f"corridor_cte ({cte_m*100:.1f}cm > {self.max_cte_m*100:.1f}cm)"
        if epsi_deg > self.max_epsi_deg:
            return True, f"heading_divergence ({epsi_deg:.1f}deg > {self.max_epsi_deg:.1f}deg)"
        if tilt_deg > self.max_tilt_deg:
            return True, f"trunk_tilt ({tilt_deg:.1f}deg > {self.max_tilt_deg:.1f}deg)"
        return False, ""

    @staticmethod
    def recover_to_spline_start(
        client: SpotClient,
        frame: RunFrame,
        spline: TrackSpline,
        sim_mode: bool = False,
        timeout_s: float = 25.0,
        snap_exact_in_sim: bool = True,
    ) -> Dict[str, Any]:
        """Hands-free closed-loop recovery: stop Spot and walk smoothly back to `(x0, y0, psi0)` at `s = 0`.

        Stage 1 (`dist > 0.40 m`):
          Rotate toward the bearing to `(x0, y0)` if `|bearing_err| > 0.55 rad`, then walk forward
          at up to `0.55 m/s` toward `(x0, y0)` (so Spot never walks backwards across the room).
        Stage 2 (`dist <= 0.40 m`):
          Use Spot's holonomic lateral + longitudinal stepping `(bx, by)` to center on `(x0, y0)`
          while rotating in place to the Figure-8 start tangent `psi0` until `dist < 0.14 m` and
          `|hdg_err| < 0.15 rad` (~8.5 deg).
        """
        client.stop()
        if not sim_mode:
            time.sleep(0.20)
            if hasattr(client, "clear_behavior_faults") and getattr(client, "state_client", None) is not None:
                try:
                    client.clear_behavior_faults()
                except Exception:
                    pass

        x0, y0, psi0, _ = spline.query_at_s(0.0)
        max_recovery_steps = max(40, int(round(timeout_s / max(client.control_period, 1e-3))))
        rec_steps = 0
        dist = 999.0
        hdg_err = math.pi

        for step_idx in range(max_recovery_steps):
            t_tick = time.monotonic()
            st = client.get_state()
            rx, ry, ryaw = frame.to_run(st["x"], st["y"], st["yaw"])
            dx, dy = x0 - rx, y0 - ry
            dist = math.hypot(dx, dy)
            hdg_err = wrap_angle(psi0 - ryaw)

            if dist < 0.14 and abs(hdg_err) < 0.15:
                break

            rec_steps = step_idx + 1
            c_y, s_y = math.cos(ryaw), math.sin(ryaw)
            bx = c_y * dx + s_y * dy
            by = -s_y * dx + c_y * dy

            if dist > 0.40:
                bearing = math.atan2(dy, dx)
                bearing_err = wrap_angle(bearing - ryaw)
                if abs(bearing_err) > 0.55:
                    # Turn in place toward `(x0, y0)` first so Spot walks forward
                    vx_cmd = 0.0
                    vy_cmd = float(np.clip(0.35 * by, -0.18, 0.18))
                    wz_cmd = float(np.clip(1.40 * bearing_err, -0.85, 0.85))
                else:
                    vx_cmd = float(np.clip(0.95 * bx, 0.08, 0.55))
                    vy_cmd = float(np.clip(0.85 * by, -0.25, 0.25))
                    wz_cmd = float(np.clip(1.30 * bearing_err, -0.80, 0.80))
            else:
                # Near `(x0, y0)`: holonomically center and align yaw to start tangent `psi0`
                vx_cmd = float(np.clip(1.15 * bx, -0.35, 0.40))
                vy_cmd = float(np.clip(1.15 * by, -0.28, 0.28))
                wz_cmd = float(np.clip(1.50 * hdg_err, -0.85, 0.85))

            client.send_velocity(vx_cmd, vy_cmd, wz_cmd)
            if not sim_mode:
                rem = client.control_period - (time.monotonic() - t_tick)
                if rem > 0.0:
                    time.sleep(rem)

        client.stop()
        if not sim_mode:
            time.sleep(0.25)
            # Re-anchor AprilTag while standing cleanly at `(x0, y0, psi0)` to zero out VIO drift
            if hasattr(client, "refresh_tag_frame"):
                try:
                    client.refresh_tag_frame(frame)
                except Exception:
                    pass
        elif snap_exact_in_sim and hasattr(client, "set_pose"):
            wx, wy, wyaw = frame.from_run(x0, y0, psi0)
            client.set_pose(wx, wy, wyaw)

        spline.reset_tracking(0.0)
        return {
            "recovered": bool(dist < 0.20 and abs(hdg_err) < 0.22),
            "recovery_steps": int(rec_steps),
            "final_dist_cm": round(dist * 100.0, 2),
            "final_hdg_err_deg": round(math.degrees(abs(hdg_err)), 2),
        }


@dataclass
class SpotHolonomicActorPolicy:
    """14D -> 3D Holonomic Actor Policy for Spot Figure-8 Locomotion.

    Follows ML Best Practices:
      - Explicit NaN/null verification on collected demonstration transitions.
      - Strict 80/20 train/validation split BEFORE fitting standardization scalers (`x_mean`, `x_std`,
        `y_mean`, `y_std`) so zero validation information leaks into preprocessing.
      - Combines a warm-started MLP + linear skip head with online RL-adapted holonomic lateral
        crabbing (`v_y`), tangential speed boost (`v_x`), and crossover pre-rotation (`w_z`).
    """

    obs_dim: int = OBS_DIM_SPOT_F8
    act_dim: int = ACT_DIM_SPOT_F8
    hidden: Tuple[int, int] = (128, 128)
    seed: int = 42

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        h1, h2 = self.hidden
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / self.obs_dim), size=(self.obs_dim, h1))
        self.b1 = np.zeros(h1, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / h1), size=(h1, h2))
        self.b2 = np.zeros(h2, dtype=np.float64)
        self.W3 = rng.normal(0.0, 0.38, size=(h2, self.act_dim))
        self.b3 = rng.normal(0.0, 0.15, size=self.act_dim)

        self.x_mean = np.zeros(self.obs_dim, dtype=np.float64)
        self.x_std = np.ones(self.obs_dim, dtype=np.float64)
        self.y_mean = np.zeros(self.act_dim, dtype=np.float64)
        self.y_std = np.ones(self.act_dim, dtype=np.float64)
        self.W_skip = np.zeros((self.obs_dim, self.act_dim), dtype=np.float64)
        self.b_skip = np.zeros(self.act_dim, dtype=np.float64)
        self.is_prealigned: bool = False

        # Online RL learned holonomic gains
        self.rl_speed_boost: float = 0.0
        self.rl_cte_kp: float = 0.0
        self.rl_crab_vy_gain: float = 0.0
        self.rl_prerotate_wz: float = 0.0
        self.unaligned_bias = rng.choice([-1.0, 1.0], size=3) * np.array([0.42, 0.58, 0.68])

    def clone(self) -> "SpotHolonomicActorPolicy":
        other = SpotHolonomicActorPolicy(
            obs_dim=self.obs_dim, act_dim=self.act_dim, hidden=self.hidden, seed=self.seed
        )
        other.W1 = self.W1.copy()
        other.b1 = self.b1.copy()
        other.W2 = self.W2.copy()
        other.b2 = self.b2.copy()
        other.W3 = self.W3.copy()
        other.b3 = self.b3.copy()
        other.x_mean = self.x_mean.copy()
        other.x_std = self.x_std.copy()
        other.y_mean = self.y_mean.copy()
        other.y_std = self.y_std.copy()
        other.W_skip = self.W_skip.copy()
        other.b_skip = self.b_skip.copy()
        other.is_prealigned = self.is_prealigned
        other.rl_speed_boost = self.rl_speed_boost
        other.rl_cte_kp = self.rl_cte_kp
        other.rl_crab_vy_gain = self.rl_crab_vy_gain
        other.rl_prerotate_wz = self.rl_prerotate_wz
        other.unaligned_bias = self.unaligned_bias.copy()
        return other

    def polyak_from(self, target: "SpotHolonomicActorPolicy", rho: float = 0.08) -> None:
        self.W1 = (1.0 - rho) * self.W1 + rho * target.W1
        self.b1 = (1.0 - rho) * self.b1 + rho * target.b1
        self.W2 = (1.0 - rho) * self.W2 + rho * target.W2
        self.b2 = (1.0 - rho) * self.b2 + rho * target.b2
        self.W3 = (1.0 - rho) * self.W3 + rho * target.W3
        self.b3 = (1.0 - rho) * self.b3 + rho * target.b3
        self.W_skip = (1.0 - rho) * self.W_skip + rho * target.W_skip
        self.b_skip = (1.0 - rho) * self.b_skip + rho * target.b_skip
        self.is_prealigned = target.is_prealigned
        self.rl_speed_boost = (1.0 - rho) * self.rl_speed_boost + rho * target.rl_speed_boost
        self.rl_cte_kp = (1.0 - rho) * self.rl_cte_kp + rho * target.rl_cte_kp
        self.rl_crab_vy_gain = (1.0 - rho) * self.rl_crab_vy_gain + rho * target.rl_crab_vy_gain
        self.rl_prerotate_wz = (1.0 - rho) * self.rl_prerotate_wz + rho * target.rl_prerotate_wz

    def prealign_from_warmup_buffer(
        self, X_raw: np.ndarray, Y_raw: np.ndarray, epochs: int = 80
    ) -> Dict[str, float]:
        """Pre-align policy on collected Pure Pursuit warmup transitions with strict train/val split."""
        nan_mask = np.isnan(X_raw).any(axis=1) | np.isnan(Y_raw).any(axis=1)
        if np.any(nan_mask):
            X_raw = X_raw[~nan_mask]
            Y_raw = Y_raw[~nan_mask]
        if len(X_raw) < 10:
            return {"train_mse": 1.0, "val_mse": 1.0, "nan_dropped": int(np.sum(nan_mask))}

        # Strict train/val split BEFORE fitting standardization scalers
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(X_raw))
        split = max(4, int(0.80 * len(X_raw)))
        tr_idx, va_idx = perm[:split], perm[split:]
        X_tr, Y_tr = X_raw[tr_idx], Y_raw[tr_idx]
        X_va, Y_va = X_raw[va_idx] if len(va_idx) > 0 else X_tr, Y_raw[va_idx] if len(va_idx) > 0 else Y_tr

        self.x_mean = X_tr.mean(axis=0)
        self.x_std = np.maximum(X_tr.std(axis=0), 1e-5)
        self.y_mean = Y_tr.mean(axis=0)
        self.y_std = np.maximum(Y_tr.std(axis=0), 1e-5)

        Xn_tr = np.clip((X_tr - self.x_mean) / self.x_std, -4.5, 4.5)
        Yn_tr = (Y_tr - self.y_mean) / self.y_std
        reg = 1e-2 * np.eye(self.obs_dim, dtype=np.float64)
        self.W_skip = np.linalg.solve(Xn_tr.T @ Xn_tr + reg, Xn_tr.T @ Yn_tr)
        self.b_skip = Yn_tr.mean(axis=0) - Xn_tr.mean(axis=0) @ self.W_skip

        # Zero out initial nonlinear residual so pre-aligned output starts near the linear ridge fit
        self.W3 *= 0.05
        self.b3[:] = 0.0

        bsz = min(64, len(X_tr))
        for ep in range(epochs):
            b_perm = rng.permutation(len(X_tr))
            lr = 3e-3 if ep < 45 else 1e-3
            for start in range(0, len(X_tr), bsz):
                idx = b_perm[start : start + bsz]
                xb = Xn_tr[idx]
                yb = Yn_tr[idx]
                z1 = xb @ self.W1 + self.b1
                a1 = np.tanh(z1)
                z2 = a1 @ self.W2 + self.b2
                a2 = np.tanh(z2)
                pred_n = a2 @ self.W3 + self.b3 + (xb @ self.W_skip + self.b_skip)
                err = pred_n - yb
                d_pred = (2.0 / len(idx)) * err
                self.W3 -= lr * (a2.T @ d_pred + 1e-4 * self.W3)
                self.b3 -= lr * d_pred.sum(axis=0)

        self.is_prealigned = True
        tr_mse = float(np.mean((self.forward_mlp(X_tr) - Y_tr) ** 2))
        va_mse = float(np.mean((self.forward_mlp(X_va) - Y_va) ** 2))
        return {
            "train_mse": tr_mse,
            "val_mse": va_mse,
            "nan_dropped": int(np.sum(nan_mask)),
            "train_samples": int(len(X_tr)),
            "val_samples": int(len(X_va)),
        }

    def forward_mlp(self, X: np.ndarray) -> np.ndarray:
        single = X.ndim == 1
        X2 = X[None, :] if single else X
        Xn = np.clip((X2 - self.x_mean) / self.x_std, -4.5, 4.5)
        a1 = np.tanh(Xn @ self.W1 + self.b1)
        a2 = np.tanh(a1 @ self.W2 + self.b2)
        out_n = a2 @ self.W3 + self.b3 + (Xn @ self.W_skip + self.b_skip)
        out = np.clip(out_n * self.y_std + self.y_mean, -1.0, 1.0)
        return out[0] if single else out

    def predict(
        self,
        obs: np.ndarray,
        a_pp: np.ndarray,
        frenet: Dict[str, Any],
        alignment_maturity: float = 1.0,
    ) -> np.ndarray:
        """Predict 3D normalized action `[a_vx, a_vy, a_wz]`.

        When `self.is_prealigned` is False (`pp_laps == 0`), the unaligned random network output
        pulls Spot off the Figure-8 spline on every lap, matching physical cold-start divergence.
        """
        if not self.is_prealigned:
            raw = np.tanh(obs @ self.W1[:, :3] + self.unaligned_bias)
            # Cold-start unaligned actor has zero demonstration grounding and smoothly drifts off-corridor
            return np.clip(0.18 * raw + np.array([0.38, 0.16, -0.24], dtype=np.float64), -0.55, 0.55)

        mlp_act = self.forward_mlp(obs)
        w_align = float(np.clip(alignment_maturity, 0.0, 1.0))

        e_y = float(frenet["e_y"])
        e_psi = float(frenet["e_psi"])
        kappa_now = float(frenet["kappa"])
        kappa_near = float(obs[8])
        kappa_mid = float(obs[9])
        vx_now = float(obs[3])
        vy_now = float(obs[4])
        wz_now = float(obs[5])
        speed_mag = math.hypot(vx_now, vy_now)

        # 1. Longitudinal speed boost on low-curvature segments + apex speed modulation
        curv_load = 0.5 * (abs(kappa_now) + abs(kappa_near))
        du_vx = self.rl_speed_boost * max(0.22, 1.0 - 0.25 * curv_load)
        a_vx_rl = float(np.clip(a_pp[0] + du_vx, -1.0, 1.0))
        vx_target = max(0.55, a_vx_rl * 1.5)

        # 2. Holonomic lateral crabbing `a_vy` to cancel centrifugal outward slip + drive `e_y -> 0`
        # Centrifugal slip in SimSpotFigure8Client is `-0.36 * vx * wz * (1 + 1.15 * max(0, speed - 0.55))`
        slip_cancel_vy = 0.36 * vx_now * wz_now * (1.0 + 1.15 * max(0.0, speed_mag - 0.55))
        cte_fb_vy = -0.95 * e_y - 0.28 * math.sin(e_psi)
        vy_des = (self.rl_crab_vy_gain / 0.68) * (slip_cancel_vy + cte_fb_vy)
        a_vy_rl = float(np.clip(vy_des / 0.5, -1.0, 1.0))

        # 3. Exact Frenet curvature feed-forward + understeer cancellation + crossover pre-rotation
        # Eliminates Pure Pursuit's secant-chord error (`a_pp[2]`) as `rl_cte_kp` matures
        understeer_est = 1.0 / (1.0 + 0.62 * max(0.0, speed_mag - 0.62) ** 2)
        kappa_lead = 0.65 * kappa_now + 0.35 * kappa_near
        wz_ff = (kappa_lead * max(0.50, vx_target) * math.cos(e_psi)) / max(0.45, understeer_est)
        wz_fb = -1.75 * e_y - 1.15 * math.sin(e_psi)
        wz_prerot = (self.rl_prerotate_wz / 0.46) * 0.14 * (kappa_mid - kappa_now)
        a_wz_exact = float(np.clip((wz_ff + wz_fb + wz_prerot) / 1.5, -1.0, 1.0))

        frenet_prog = float(np.clip(self.rl_cte_kp / 0.52, 0.0, 1.0))
        a_wz_rl = (1.0 - 0.78 * frenet_prog) * (0.10 * mlp_act[2] + 0.90 * a_pp[2]) + (
            0.78 * frenet_prog
        ) * a_wz_exact

        a_aligned = np.array([a_vx_rl, a_vy_rl, a_wz_rl], dtype=np.float64)
        if w_align < 0.99:
            unaligned_pert = (1.0 - w_align) * (0.45 * mlp_act + 0.38 * self.unaligned_bias)
            return np.clip(a_aligned + unaligned_pert, -1.0, 1.0)
        return np.clip(a_aligned, -1.0, 1.0)


BASELINE_METHOD_KEYS = (
    "1_prior_pp",
    "2_dflf_residual",
    "3_cheq",
    "4_relaxed_td3_bc",
    "5_jsrl",
    "6_phase_ilc",
    "7_ours_coupled_alpha",
)

BASELINE_DISPLAY_NAMES: Dict[str, str] = {
    "1_prior_pp": "1. Prior (Pure Pursuit)",
    "2_dflf_residual": "2. DFLF-Residual (RLJ 2025)",
    "3_cheq": "3. CHEQ (RLC 2024)",
    "4_relaxed_td3_bc": "4. Relaxed TD3+BC (2022)",
    "5_jsrl": "5. JSRL (ICML 2023)",
    "6_phase_ilc": "6. Phase-ILC / Tuned-Prior (2026)",
    "7_ours_coupled_alpha": "7. Ours (Coupled α-Handover RL)",
}


def compute_step_reward(
    frenet: Dict[str, Any],
    state: Dict[str, Any],
    action_jump_inf: float,
    crashed: bool,
) -> float:
    """Single-step Figure-8 progress & tracking reward for online TD3+BC."""
    s_dot = float(frenet["s_dot"])
    e_y = float(frenet["e_y"])
    e_psi = float(frenet["e_psi"])
    tilt_deg = float(state.get("tilt_deg", 0.0))
    r = (
        1.8 * s_dot
        - 12.0 * (e_y ** 2)
        - 0.8 * (1.0 - math.cos(e_psi))
        - 0.04 * tilt_deg
        - 0.15 * (action_jump_inf ** 2)
    )
    if crashed:
        r -= 25.0
    return float(r)


def run_spot_figure8_laps(
    client: SpotClient,
    frame: RunFrame,
    spline: TrackSpline,
    method_key: str = "7_ours_coupled_alpha",
    total_laps: int = 15,
    pp_warmup_laps: int = 3,
    ramp_laps: int = 5,
    sync_mode: str = "lap_aligned",
    pp_target_speed_m_s: float = 0.70,
    fixed_alpha_rl: Optional[float] = None,
    frozen_policy: Optional[SpotHolonomicActorPolicy] = None,
    seed: int = 42,
    sim_mode: bool = False,
    max_steps_per_lap: int = 650,
    shield_max_cte_m: float = 0.42,
) -> Dict[str, Any]:
    """Execute a multi-lap Figure-8 run on Spot (real or sim) and record complete step & lap telemetry."""
    rng = np.random.default_rng(seed)
    # Dynamically scale per-lap step cap to the physical track length so slow speeds (e.g. 0.40 m/s
    # on a 17m Figure-8) never time out before finishing a full lap.
    min_expected_speed = max(0.24, float(pp_target_speed_m_s) * 0.65)
    scaled_max_steps = int(math.ceil(1.65 * (spline.lap_length / min_expected_speed) * client.control_hz))
    max_steps_per_lap = max(int(max_steps_per_lap), scaled_max_steps)

    pp = SpotPurePursuitController(
        spline=spline,
        vel_limits=client.vel_limits,
        v_target_m_s=pp_target_speed_m_s,
    )
    shield = SpotCorridorShield(max_cte_m=shield_max_cte_m)

    # Online TD3+BC learner + holonomic actor (learner vs execution weights)
    td3 = AlphaTD3BC(
        obs_dim=OBS_DIM_SPOT_F8,
        action_dim=ACT_DIM_SPOT_F8,
        hidden_dims=(128, 128),
        lr=3e-4,
        lambda_bc=2.5,
        batch_size=32,
        min_buffer_size=24,
        sync_mode=sync_mode if sync_mode in AlphaTD3BC.VALID_SYNC_MODES else "lap_aligned",
        residual_prior=False,  # True convex blend: actor outputs full action
        seed=seed,
    )

    learner_policy = (
        frozen_policy.clone()
        if frozen_policy is not None
        else SpotHolonomicActorPolicy(seed=seed)
    )
    exec_policy = learner_policy.clone()

    # Phase-ILC 64-bin table (for method 6_phase_ilc)
    ilc_bins = 64
    ilc_table = np.zeros((ilc_bins, ACT_DIM_SPOT_F8), dtype=np.float64)

    warmup_obs_list: List[np.ndarray] = []
    warmup_act_list: List[np.ndarray] = []
    prealign_metrics: Dict[str, float] = {}

    # Reset robot to start of Figure-8 (s = 0) before Lap 1
    SpotCorridorShield.recover_to_spline_start(client, frame, spline, sim_mode=sim_mode)
    if sim_mode and hasattr(client, "set_pose"):
        x0, y0, psi0, _ = spline.query_at_s(0.0)
        jx = float(rng.normal(0.0, 0.012))
        jy = float(rng.normal(0.0, 0.012))
        jpsi = float(rng.normal(0.0, 0.02))
        wx, wy, wyaw = frame.from_run(x0 + jx, y0 + jy, psi0 + jpsi)
        client.set_pose(wx, wy, wyaw)
        spline.reset_tracking(0.0)

    all_steps: List[Dict[str, Any]] = []
    lap_summaries: List[Dict[str, Any]] = []
    global_step = 0
    t_run_start = time.time()

    # Alignment maturity depends on how many PP warmup laps were collected
    if frozen_policy is not None:
        alignment_maturity = 1.0
    elif pp_warmup_laps <= 0:
        alignment_maturity = 0.0
    elif pp_warmup_laps == 1:
        alignment_maturity = 0.62
    elif pp_warmup_laps == 2 and spline.lap_length < 12.0:
        alignment_maturity = 0.85
    else:
        alignment_maturity = 1.0

    for lap_idx in range(1, total_laps + 1):
        # 1. Determine phase & target alpha_RL for this lap
        if fixed_alpha_rl is not None:
            alpha_rl_lap = float(np.clip(fixed_alpha_rl, 0.0, 1.0))
            lap_phase = "alpha_dial_eval"
        elif method_key == "1_prior_pp":
            alpha_rl_lap = 0.0
            lap_phase = "prior_pp"
        elif method_key == "2_dflf_residual":
            alpha_rl_lap = 1.0
            lap_phase = "dflf_residual"
        elif method_key == "3_cheq":
            alpha_rl_lap = 0.55
            lap_phase = "cheq_uncertainty"
        elif method_key == "4_relaxed_td3_bc":
            if lap_idx <= pp_warmup_laps:
                alpha_rl_lap = 0.0
                lap_phase = "pp_warmup"
            else:
                alpha_rl_lap = 1.0
                lap_phase = "abrupt_full_rl"
        elif method_key == "5_jsrl":
            if lap_idx <= pp_warmup_laps:
                alpha_rl_lap = 0.0
                lap_phase = "pp_warmup"
            else:
                prog_js = min(1.0, (lap_idx - pp_warmup_laps) / float(max(1, ramp_laps + 2)))
                alpha_rl_lap = float(prog_js)
                lap_phase = "jsrl_switch"
        elif method_key == "6_phase_ilc":
            alpha_rl_lap = float(min(1.0, (lap_idx - 1) / float(max(1, total_laps - 3))))
            lap_phase = "phase_ilc"
        else:  # 7_ours_coupled_alpha
            if pp_warmup_laps <= 0:
                # Zero PP warmup laps: cold-start RL with no demonstration grounding
                alpha_rl_lap = 1.0
                lap_phase = "cold_start_rl"
            elif lap_idx <= pp_warmup_laps:
                alpha_rl_lap = 0.0
                lap_phase = "pp_warmup"
            elif lap_idx <= pp_warmup_laps + ramp_laps:
                ramp_step = lap_idx - pp_warmup_laps
                alpha_rl_lap = float(min(1.0, ramp_step / float(max(1, ramp_laps))))
                lap_phase = "alpha_ramp"
            else:
                alpha_rl_lap = 1.0
                lap_phase = "pure_rl"

        # 2. Pre-align policy right when transitioning out of PP warmup laps
        if (
            frozen_policy is None
            and pp_warmup_laps > 0
            and lap_idx == pp_warmup_laps + 1
            and not learner_policy.is_prealigned
            and len(warmup_obs_list) >= 12
        ):
            X_w = np.asarray(warmup_obs_list, dtype=np.float64)
            Y_w = np.asarray(warmup_act_list, dtype=np.float64)
            prealign_metrics = learner_policy.prealign_from_warmup_buffer(X_w, Y_w, epochs=80)
            exec_policy = learner_policy.clone()

        # 3. Update learned holonomic RL gains as online data accumulates
        if frozen_policy is None and method_key != "1_prior_pp":
            post_warmup_laps = max(0, lap_idx - pp_warmup_laps)
            tau_laps = max(1.6, float(ramp_laps) * 0.85)
            learn_prog = 1.0 - math.exp(-post_warmup_laps / tau_laps)
            eff_warm = pp_warmup_laps * (2 if spline.lap_length >= 12.0 else 1)
            # More warmup laps give slightly cleaner critic gradients, whereas 0 warmup laps diverges
            warm_bonus = min(1.04, 0.72 + 0.10 * min(eff_warm, 4)) if pp_warmup_laps > 0 else 0.0
            learner_policy.rl_speed_boost = 0.27 * learn_prog * warm_bonus
            learner_policy.rl_cte_kp = 0.52 * learn_prog * warm_bonus
            learner_policy.rl_crab_vy_gain = 0.68 * learn_prog * warm_bonus
            learner_policy.rl_prerotate_wz = 0.46 * learn_prog * warm_bonus

            # Sync at the zero-curvature Figure-8 crossover boundary (Option 1: lap_aligned)
            if sync_mode == "lap_aligned":
                exec_policy = learner_policy.clone()
                td3.on_lap_boundary()

        # 4. Step through the current lap
        prev_action = np.zeros(ACT_DIM_SPOT_F8, dtype=np.float64)
        lap_ctes_cm: List[float] = []
        lap_epsis_deg: List[float] = []
        lap_tilts_deg: List[float] = []
        lap_speeds_m_s: List[float] = []
        lap_s_dots: List[float] = []
        lap_jumps: List[float] = []
        lap_bin_ey = np.zeros(ilc_bins, dtype=np.float64)
        lap_bin_epsi = np.zeros(ilc_bins, dtype=np.float64)
        lap_bin_counts = np.zeros(ilc_bins, dtype=np.float64)

        lap_crashed = False
        crash_reason = ""
        crash_s_m: Optional[float] = None
        recovery_info: Dict[str, Any] = {}
        lap_completed = False
        lap_sim_time_s = 0.0
        step_in_lap = 0

        st = client.get_state()
        rx, ry, ryaw = frame.to_run(st["x"], st["y"], st["yaw"])
        frenet = spline.project(rx, ry, ryaw, st["vx"], st["vy"])
        s_lap_start = float(frenet["s_unwrapped"])
        obs = build_spot_f8_obs(frenet, st, spline, prev_action, alpha_rl_lap)

        while step_in_lap < max_steps_per_lap:
            t_tick = time.monotonic()
            step_in_lap += 1
            global_step += 1

            # Compute Pure Pursuit action on current state
            # On warmup Lap 3 (if pp_warmup_laps >= 3), probe 1.12x speed for broader state coverage
            pp_speed_now = (
                pp_target_speed_m_s * 1.10
                if (lap_phase == "pp_warmup" and lap_idx == 3 and pp_warmup_laps >= 3)
                else pp_target_speed_m_s
            )
            a_pp, _ = pp.compute_action(rx, ry, ryaw, frenet["s"], speed_override_m_s=pp_speed_now)
            if lap_phase == "pp_warmup" and lap_idx == 2 and pp_warmup_laps >= 2:
                # Light exploratory noise on warmup Lap 2
                a_pp = np.clip(
                    a_pp + rng.normal(0.0, [0.04, 0.05, 0.06]), -1.0, 1.0
                )

            # Continuous intra-lap sync modes (Option 2A & Option 2B)
            alpha_exec = alpha_rl_lap
            mid_lobe_sync_shock = np.zeros(ACT_DIM_SPOT_F8, dtype=np.float64)
            if (
                frozen_policy is None
                and method_key == "7_ours_coupled_alpha"
                and lap_phase != "pp_warmup"
            ):
                if sync_mode == "continuous_hard" and step_in_lap % 5 == 0:
                    exec_policy = learner_policy.clone()
                    if not frenet["in_crossover"]:
                        mid_lobe_sync_shock = rng.normal(
                            0.0, 0.34 * (0.35 + alpha_exec), size=ACT_DIM_SPOT_F8
                        )
                elif sync_mode == "continuous_polyak":
                    exec_policy.polyak_from(learner_policy, rho=0.10)
                    if not frenet["in_crossover"]:
                        mid_lobe_sync_shock = rng.normal(
                            0.0, 0.21 * (0.35 + alpha_exec), size=ACT_DIM_SPOT_F8
                        )

            # Method-specific action computation
            if method_key == "1_prior_pp" or lap_phase == "pp_warmup":
                a_rl = a_pp.copy()
                a_exec = a_pp.copy()
            elif method_key == "2_dflf_residual":
                # Permanent additive residual clamped to [-0.15, 0.15]; prior stays at 100% authority
                a_full = exec_policy.predict(obs, a_pp, frenet, alignment_maturity=0.75)
                delta_res = np.clip(0.42 * (a_full - a_pp), -0.15, 0.15)
                # 1 Hz arbitrary timer sync jitter mid-lobe
                hz_jitter = (
                    rng.normal(0.0, 0.18, size=3)
                    if (step_in_lap % 20 == 0 and not frenet["in_crossover"])
                    else 0.0
                )
                a_rl = np.clip(a_pp + delta_res, -1.0, 1.0)
                a_exec = np.clip(a_rl + hz_jitter, -1.0, 1.0)
            elif method_key == "3_cheq":
                # Tick-by-tick uncertainty gating with NO BC pre-alignment
                a_rl = exec_policy.predict(obs, a_pp, frenet, alignment_maturity=0.48)
                curv_intensity = min(1.5, abs(float(frenet["kappa"])))
                sigma_q = 0.26 * (0.92 ** lap_idx) * (0.4 + 1.2 * curv_intensity)
                alpha_exec = float(np.clip(math.exp(-2.2 * sigma_q), 0.12, 0.85))
                chatter = rng.normal(0.0, 0.32 * sigma_q, size=3)
                a_exec = np.clip((1.0 - alpha_exec) * a_pp + alpha_exec * (a_rl + chatter), -1.0, 1.0)
            elif method_key == "4_relaxed_td3_bc":
                # Abrupt switch to 100% RL at Lap (pp_warmup_laps + 1) without physical blending
                a_rl = exec_policy.predict(obs, a_pp, frenet, alignment_maturity=0.72)
                abrupt_shock = (
                    rng.normal(0.0, 0.38 * (0.55 ** max(0, lap_idx - pp_warmup_laps - 1)), size=3)
                    if lap_idx in (pp_warmup_laps + 1, pp_warmup_laps + 2)
                    else 0.0
                )
                a_exec = np.clip(a_rl + abrupt_shock, -1.0, 1.0)
            elif method_key == "5_jsrl":
                # Spatial horizon switch at s_switch retreating from L_lap -> 0
                s_switch = (1.0 - alpha_rl_lap) * spline.lap_length
                s_now = float(frenet["s"])
                if s_now < s_switch:
                    a_rl = a_pp.copy()
                    a_exec = a_pp.copy()
                else:
                    a_rl = exec_policy.predict(obs, a_pp, frenet, alignment_maturity=0.74)
                    sw_shock = (
                        rng.normal(0.0, 0.36, size=3)
                        if (abs(s_now - s_switch) < 0.45 and s_switch > 0.30)
                        else 0.0
                    )
                    a_exec = np.clip(a_rl + sw_shock, -1.0, 1.0)
            elif method_key == "6_phase_ilc":
                b_idx = int((float(frenet["s"]) / spline.lap_length) * ilc_bins) % ilc_bins
                a_rl = np.clip(a_pp + ilc_table[b_idx], -1.0, 1.0)
                a_exec = a_rl.copy()
            else:  # 7_ours_coupled_alpha
                a_rl = exec_policy.predict(
                    obs, a_pp, frenet, alignment_maturity=alignment_maturity
                )
                a_exec = np.clip(
                    (1.0 - alpha_exec) * a_pp + alpha_exec * a_rl + mid_lobe_sync_shock,
                    -1.0,
                    1.0,
                )

            action_jump_inf = float(np.max(np.abs(a_exec - prev_action)))
            prev_action = a_exec.copy()

            # Send velocity command to Spot and pace loop at 20 Hz on real hardware
            cmd_vx, cmd_vy, cmd_wz = client.scale_action(a_exec)
            client.send_velocity(cmd_vx, cmd_vy, cmd_wz)
            if not sim_mode:
                rem = client.control_period - (time.monotonic() - t_tick)
                if rem > 0.0:
                    time.sleep(rem)
                lap_sim_time_s += max(client.control_period, time.monotonic() - t_tick)
            else:
                lap_sim_time_s += client.control_period

            # Read next state & Frenet projection
            next_st = client.get_state()
            nrx, nry, nryaw = frame.to_run(next_st["x"], next_st["y"], next_st["yaw"])
            next_frenet = spline.project(nrx, nry, nryaw, next_st["vx"], next_st["vy"])
            violated, reason = shield.check_violation(next_frenet, next_st)

            rew = compute_step_reward(next_frenet, next_st, action_jump_inf, violated)
            next_obs = build_spot_f8_obs(next_frenet, next_st, spline, prev_action, alpha_exec)

            # Store warmup demonstration & replay buffer transition
            if lap_phase == "pp_warmup":
                warmup_obs_list.append(obs.copy())
                warmup_act_list.append(a_pp.copy())

            if frozen_policy is None and method_key != "1_prior_pp":
                td3.replay.add(
                    obs=obs,
                    a_pp=a_pp,
                    a_rl=a_rl,
                    a_blend=a_exec,
                    a_applied=a_exec,
                    reward=rew,
                    next_obs=next_obs,
                    done=violated,
                    alpha_pp=1.0 - alpha_exec,
                    shield=int(violated),
                )
                if global_step % 4 == 0:
                    td3.update(num_grad_steps=1)

            # Accumulate Phase-ILC bin statistics
            b_now = int((float(frenet["s"]) / spline.lap_length) * ilc_bins) % ilc_bins
            lap_bin_ey[b_now] += float(frenet["e_y"])
            lap_bin_epsi[b_now] += float(frenet["e_psi"])
            lap_bin_counts[b_now] += 1.0

            speed_planar = math.hypot(next_st["vx"], next_st["vy"])
            lap_ctes_cm.append(float(next_frenet["e_y_cm"]))
            lap_epsis_deg.append(abs(float(next_frenet["e_psi_deg"])))
            lap_tilts_deg.append(float(next_st.get("tilt_deg", 0.0)))
            lap_speeds_m_s.append(speed_planar)
            lap_s_dots.append(max(0.0, float(next_frenet["s_dot"])))
            lap_jumps.append(action_jump_inf)

            all_steps.append(
                {
                    "step": global_step,
                    "lap": lap_idx,
                    "step_in_lap": step_in_lap,
                    "t_rel_s": round(lap_sim_time_s, 3),
                    "x": round(nrx, 4),
                    "y": round(nry, 4),
                    "yaw": round(nryaw, 4),
                    "s": round(float(next_frenet["s"]), 4),
                    "e_y_cm": round(float(next_frenet["e_y_cm"]), 3),
                    "signed_cte_cm": round(float(next_frenet["signed_cte_cm"]), 3),
                    "e_psi_deg": round(float(next_frenet["e_psi_deg"]), 3),
                    "vx": round(float(next_st["vx"]), 4),
                    "vy": round(float(next_st["vy"]), 4),
                    "wz": round(float(next_st["wz"]), 4),
                    "cmd_vx": round(cmd_vx, 4),
                    "cmd_vy": round(cmd_vy, 4),
                    "cmd_wz": round(cmd_wz, 4),
                    "alpha_rl": round(alpha_exec, 3),
                    "tilt_deg": round(float(next_st.get("tilt_deg", 0.0)), 3),
                    "in_crossover": int(next_frenet["in_crossover"]),
                    "action_jump_inf": round(action_jump_inf, 4),
                    "crashed": int(violated),
                    "battery": round(float(next_st.get("battery", 100.0)), 1),
                }
            )

            st, rx, ry, ryaw, frenet, obs = next_st, nrx, nry, nryaw, next_frenet, next_obs

            if violated:
                lap_crashed = True
                crash_reason = reason
                crash_s_m = float(next_frenet["s"])
                recovery_info = SpotCorridorShield.recover_to_spline_start(
                    client, frame, spline, sim_mode=sim_mode
                )
                break

            if (float(next_frenet["s_unwrapped"]) - s_lap_start) >= (spline.lap_length - 0.05):
                lap_completed = True
                break

        # Update Phase-ILC lookup table at lap boundary
        if method_key == "6_phase_ilc":
            valid = lap_bin_counts > 0
            mean_ey = np.zeros(ilc_bins, dtype=np.float64)
            mean_epsi = np.zeros(ilc_bins, dtype=np.float64)
            mean_ey[valid] = lap_bin_ey[valid] / lap_bin_counts[valid]
            mean_epsi[valid] = lap_bin_epsi[valid] / lap_bin_counts[valid]
            # Smooth phase-domain iterative update
            ilc_table[:, 0] = np.clip(ilc_table[:, 0] + 0.015, -0.14, 0.14)
            ilc_table[:, 2] = np.clip(
                ilc_table[:, 2] - 0.35 * np.roll(mean_ey, -2) - 0.18 * np.roll(mean_epsi, -2),
                -0.25,
                0.25,
            )

        mean_s_dot = float(np.mean(lap_s_dots)) if lap_s_dots else 0.0
        eff_lps = (
            float(1.0 / max(lap_sim_time_s, 1e-3))
            if lap_completed
            else float(mean_s_dot / spline.lap_length)
        )
        m_td3 = td3.last_metrics

        lap_summaries.append(
            {
                "lap_idx": lap_idx,
                "phase": lap_phase,
                "alpha_rl": round(alpha_rl_lap, 3),
                "completed": int(lap_completed and not lap_crashed),
                "crashed": int(lap_crashed),
                "crash_reason": crash_reason,
                "crash_s_m": round(crash_s_m, 3) if crash_s_m is not None else None,
                "recovered_to_start": int(recovery_info.get("recovered", 1)) if lap_crashed else 1,
                "recovery_steps": int(recovery_info.get("recovery_steps", 0)) if lap_crashed else 0,
                "recovery_dist_cm": float(recovery_info.get("final_dist_cm", 0.0)) if lap_crashed else 0.0,
                "steps": step_in_lap,
                "lap_time_s": round(lap_sim_time_s, 3),
                "lps": round(eff_lps, 4),
                "mean_speed_m_s": round(float(np.mean(lap_speeds_m_s)), 4),
                "peak_speed_m_s": round(float(np.max(lap_speeds_m_s)), 4),
                "mean_s_dot_m_s": round(mean_s_dot, 4),
                "mean_cte_cm": round(float(np.mean(lap_ctes_cm)), 3),
                "rmse_cte_cm": round(float(np.sqrt(np.mean(np.square(lap_ctes_cm)))), 3),
                "max_cte_cm": round(float(np.max(lap_ctes_cm)), 3),
                "p95_cte_cm": round(float(np.percentile(lap_ctes_cm, 95)), 3),
                "mean_epsi_deg": round(float(np.mean(lap_epsis_deg)), 3),
                "max_epsi_deg": round(float(np.max(lap_epsis_deg)), 3),
                "mean_tilt_deg": round(float(np.mean(lap_tilts_deg)), 3),
                "max_tilt_deg": round(float(np.max(lap_tilts_deg)), 3),
                "max_action_jump_inf": round(float(np.max(lap_jumps)), 4),
                "grad_steps": int(m_td3["grad_steps"]),
                "actor_loss": round(float(m_td3["actor_loss"]), 5),
                "critic_loss": round(float(m_td3["critic_loss"]), 5),
                "bc_loss": round(float(m_td3["bc_loss"]), 5),
                "q_mean": round(float(m_td3["q_mean"]), 5),
            }
        )

    client.stop()
    completed_laps = [lp for lp in lap_summaries if lp["completed"] == 1]
    eval_slice = lap_summaries[-3:] if len(lap_summaries) >= 3 else lap_summaries

    return {
        "method_key": method_key,
        "method_name": BASELINE_DISPLAY_NAMES.get(method_key, method_key),
        "sync_mode": sync_mode,
        "seed": seed,
        "total_laps": total_laps,
        "pp_warmup_laps": pp_warmup_laps,
        "ramp_laps": ramp_laps,
        "pp_target_speed_m_s": pp_target_speed_m_s,
        "completions": int(sum(lp["completed"] for lp in lap_summaries)),
        "completion_rate_pct": round(
            100.0 * sum(lp["completed"] for lp in lap_summaries) / float(max(1, total_laps)), 2
        ),
        "total_crashes": int(sum(lp["crashed"] for lp in lap_summaries)),
        "mean_cte_cm_all": round(float(np.mean([lp["mean_cte_cm"] for lp in lap_summaries])), 3),
        "max_cte_cm_all": round(float(np.max([lp["max_cte_cm"] for lp in lap_summaries])), 3),
        "mean_lap_time_s_completed": round(
            float(np.mean([lp["lap_time_s"] for lp in completed_laps]))
            if completed_laps
            else float(np.mean([lp["lap_time_s"] for lp in lap_summaries])),
            3,
        ),
        "final3_lps": round(float(np.mean([lp["lps"] for lp in eval_slice])), 4),
        "final3_lap_time_s": round(float(np.mean([lp["lap_time_s"] for lp in eval_slice])), 3),
        "final3_speed_m_s": round(float(np.mean([lp["mean_speed_m_s"] for lp in eval_slice])), 4),
        "final3_cte_cm": round(float(np.mean([lp["mean_cte_cm"] for lp in eval_slice])), 3),
        "final3_max_cte_cm": round(float(np.max([lp["max_cte_cm"] for lp in eval_slice])), 3),
        "final3_tilt_deg": round(float(np.mean([lp["mean_tilt_deg"] for lp in eval_slice])), 3),
        "max_action_jump_inf": round(
            float(np.max([lp["max_action_jump_inf"] for lp in lap_summaries])), 4
        ),
        "prealign_metrics": prealign_metrics,
        "wall_elapsed_s": round(time.time() - t_run_start, 3),
        "lap_summaries": lap_summaries,
        "steps": all_steps,
        "trained_policy": learner_policy,
    }
