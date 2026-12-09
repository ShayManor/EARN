"""`OnlineEnv` adapter for Crazyflie racing: `DroneRaceEnv` wraps the 3D figure-8 of `quadrotor_figure8_env.py`.

Reused by import: `QuadrotorFigure8Env`, `Sim2RealPerturbedQuadrotorEnv`, `QuadrotorSim2RealConfig`,
`DSL_PIDPriorController`. Audit of that file: mass, inertia, CoM, motor scale, drag, motor lag, one tick of command
delay, constant wind, a sinusoid in sim time, and velocity sensor noise. None of it reads a method, a lap index, or
an action jump. `rl/rl_quadrotor_figure8.py` holds the scripted `*_maturity` and shock code, and nothing here
imports it.

`_FastPhysics` and `_FastTrack` compute the same numbers as their parents with scalar floats and one vectorised
search, which `tests/test_drone_env.py` checks step by step.

Task: fly laps of the track as fast as possible, inside a tube of radius `tube_radius`. With `n_gates > 0` the radius
narrows to `gate_radius` for `gate_len_m` of arc at evenly spaced gates. Leaving the tube, flipping, or leaving the
flight volume ends the lap as a crash, for every method.

Action, in [-1, 1]^3, is acceleration in the track frame divided by `accel_scale`: axis 0 along the tangent, axis 1
along the normal of the track plane, axis 2 lateral in that plane. The env rotates it to the world frame and the
base env applies its world limits and attitude loop. Axis 2 is `plane_normal x tangent`, the direction of `e_y`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

from rl_sim2real.envs.quadrotor_figure8_env import (
    CF2XQuadrotorPhysics,
    DSL_PIDPriorController,
    Figure8Track3D,
    QuadrotorFigure8Env,
    QuadrotorSim2RealConfig,
    Sim2RealPerturbedQuadrotorEnv,
    wrap_angle,
)
from rl_sim2real.online.base import EnvSpec, OnlineEnv

PLANE_N = np.array([0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], dtype=np.float64)


class _FastPhysics(CF2XQuadrotorPhysics):
    """`step_physics` with scalar floats: same order of operations, about 10x faster. `J` is diagonal in the URDF."""

    def step_physics(self, commanded_rpm):
        scales = self.motor_rpm_scales
        min_rpm = self.PWM2RPM_SCALE * self.MIN_PWM + self.PWM2RPM_CONST
        max_rpm = self.PWM2RPM_SCALE * self.MAX_PWM + self.PWM2RPM_CONST
        cmd = [min(max(float(commanded_rpm[i]) * float(scales[i]), min_rpm), max_rpm) for i in range(4)]
        r0, r1, r2, r3 = (float(v) for v in self.actual_rpm)
        c0, c1, c2, c3 = cmd
        lag = self.motor_tau > 1e-5
        dt = self.sim_dt
        alpha_m = min(1.0, dt / self.motor_tau) if lag else 1.0
        KF, KM = self.KF, self.KM
        m, g = self.mass_override, self.g
        Jx, Jy, Jz = (float(self.J_override[i, i]) for i in range(3))
        arm = self.L / math.sqrt(2.0)
        px, py, pz = (float(v) for v in self.pos)
        vx, vy, vz = (float(v) for v in self.vel)
        wx, wy, wz = (float(v) for v in self.omega_body)
        phi, theta, psi = (float(v) for v in self.rpy)
        fx_ext, fy_ext, fz_ext = (float(v) for v in self.ext_force_world)
        cx, cy, _ = (float(v) for v in self.com_offset_xyz)
        has_com = any(float(v) != 0.0 for v in self.com_offset_xyz)
        dragx, dragy, dragz = (float(v) * self.drag_scale for v in self.DRAG_COEFF)
        ge = self.enable_ground_effect
        half_pi = 0.5 * math.pi
        cos, sin = math.cos, math.sin
        for _ in range(self.substeps):
            if lag:
                r0 += alpha_m * (c0 - r0)
                r1 += alpha_m * (c1 - r1)
                r2 += alpha_m * (c2 - r2)
                r3 += alpha_m * (c3 - r3)
            else:
                r0, r1, r2, r3 = c0, c1, c2, c3
            s0, s1, s2, s3 = r0 * r0, r1 * r1, r2 * r2, r3 * r3
            f0, f1, f2, f3 = s0 * KF, s1 * KF, s2 * KF, s3 * KF
            cphi, sphi = cos(phi), sin(phi)
            cth, sth = cos(theta), sin(theta)
            cpsi, spsi = cos(psi), sin(psi)
            R00, R01, R02 = cpsi * cth, cpsi * sth * sphi - spsi * cphi, cpsi * sth * cphi + spsi * sphi
            R10, R11, R12 = spsi * cth, spsi * sth * sphi + cpsi * cphi, spsi * sth * cphi - cpsi * sphi
            R20, R21, R22 = -sth, cth * sphi, cth * cphi
            T = f0 + f1 + f2 + f3
            if ge and abs(phi) < half_pi and abs(theta) < half_pi:
                h = max(pz, self.GND_EFF_H_CLIP)
                T += (s0 + s1 + s2 + s3) * KF * self.GND_EFF_COEFF * (self.PROP_RADIUS / (4.0 * h)) ** 2
            fx, fy, fz = R02 * T, R12 * T, R22 * T - m * g
            if self.enable_drag:
                omega_sum = 2.0 * math.pi * (r0 + r1 + r2 + r3) / 60.0
                bx = -dragx * omega_sum * (R00 * vx + R10 * vy + R20 * vz)
                by = -dragy * omega_sum * (R01 * vx + R11 * vy + R21 * vz)
                bz = -dragz * omega_sum * (R02 * vx + R12 * vy + R22 * vz)
                fx += R00 * bx + R01 * by + R02 * bz
                fy += R10 * bx + R11 * by + R12 * bz
                fz += R20 * bx + R21 * by + R22 * bz
            fx += fx_ext
            fy += fy_ext
            fz += fz_ext
            tx = arm * (f0 + f1 - f2 - f3)
            ty = arm * (-f0 + f1 + f2 - f3)
            tz = -s0 * KM + s1 * KM - s2 * KM + s3 * KM
            if has_com:
                tx += cy * T
                ty += -cx * T
            gx = wy * (Jz * wz) - wz * (Jy * wy)
            gy = wz * (Jx * wx) - wx * (Jz * wz)
            gz = wx * (Jy * wy) - wy * (Jx * wx)
            vx += dt * (fx / m)
            vy += dt * (fy / m)
            vz += dt * (fz / m)
            px += dt * vx
            py += dt * vy
            pz += dt * vz
            wx += dt * ((tx - gx) / Jx)
            wy += dt * ((ty - gy) / Jy)
            wz += dt * ((tz - gz) / Jz)
            c = max(abs(cth), 1e-4) * (1.0 if cth >= 0 else -1.0)
            tth = sth / c
            phi_dot = wx + sphi * tth * wy + cphi * tth * wz
            theta_dot = cphi * wy - sphi * wz
            psi_dot = (sphi / c) * wy + (cphi / c) * wz
            phi = wrap_angle(phi + dt * phi_dot)
            theta = wrap_angle(theta + dt * theta_dot)
            psi = wrap_angle(psi + dt * psi_dot)
        self.sim_time += self.substeps * dt
        self.actual_rpm = np.array([r0, r1, r2, r3], dtype=np.float64)
        self.pos = np.array([px, py, pz], dtype=np.float64)
        self.vel = np.array([vx, vy, vz], dtype=np.float64)
        self.omega_body = np.array([wx, wy, wz], dtype=np.float64)
        self.rpy = np.array([phi, theta, psi], dtype=np.float64)
        self.last_rpm = self.actual_rpm.copy()


class _FastTrack(Figure8Track3D):
    """`project` with the coarse search vectorised. Same candidates, score, and Newton iterations."""

    def project(self, x, y, z, vx, vy, vz, s_prev, search_window=1.05, n_coarse=45):
        S, yc, zc = self.scale, self.y_center, self.z_center
        cand = np.linspace(s_prev - search_window, s_prev + search_window, n_coarse)
        sn1, cs1 = np.sin(cand), np.cos(cand)
        sn2, cs2 = np.sin(2.0 * cand), np.cos(2.0 * cand)
        dist2 = (x - S * sn1) ** 2 + (y - (yc - 0.25 * S * sn2)) ** 2 + (z - (zc + 0.25 * S * sn2)) ** 2
        v_norm = math.sqrt(vx * vx + vy * vy + vz * vz)
        if v_norm > 0.15:
            dx, dy, dz = S * cs1, -0.5 * S * cs2, 0.5 * S * cs2
            norm1 = np.maximum(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-9)
            cos_align = (vx * dx + vy * dy + vz * dz) / (norm1 * v_norm)
            dist2 = dist2 + 0.025 * (1.0 - cos_align)
        s = float(cand[int(np.argmin(dist2))])
        sin, cos = math.sin, math.cos
        for _ in range(4):
            s2 = 2.0 * s
            ex = S * sin(s) - x
            ey = yc - 0.25 * S * sin(s2) - y
            ez = zc + 0.25 * S * sin(s2) - z
            dx, dy, dz = S * cos(s), -0.5 * S * cos(s2), 0.5 * S * cos(s2)
            ddx, ddy, ddz = -S * sin(s), S * sin(s2), -S * sin(s2)
            f = ex * dx + ey * dy + ez * dz
            df = (dx * dx + dy * dy + dz * dz) + (ex * ddx + ey * ddy + ez * ddz)
            if abs(df) > 1e-8:
                s = s - min(max(f / df, -0.25), 0.25)
        s = min(max(s, s_prev - search_window), s_prev + search_window)
        px, py, pz, tx, ty, tz, nx, ny, nz, curvature, c_vec = self.kinematics(s)
        t_hat = np.array([tx, ty, tz], dtype=np.float64)
        e_vec = np.array([x - px, y - py, z - pz], dtype=np.float64)
        e_perp = e_vec - float(e_vec @ t_hat) * t_hat
        cte_3d = math.sqrt(float(e_perp @ e_perp))
        lat = np.cross(PLANE_N, t_hat)
        lat = lat / max(math.sqrt(float(lat @ lat)), 1e-9)
        return (
            s, cte_3d, float(e_perp @ lat), float(e_perp @ PLANE_N), e_perp,
            np.array([px, py, pz], dtype=np.float64), t_hat, curvature, c_vec,
        )


class DroneRaceEnv(OnlineEnv):
    """Racing a Crazyflie through a 3D tube. Every kwarg is part of the task and applies to all methods alike."""

    OBS_DIM = 24

    def __init__(
        self,
        scale: float = 0.75,
        tube_radius: float = 0.18,
        n_gates: int = 0,
        gate_radius: float = 0.10,
        gate_len_m: float = 0.15,
        v_prior: float = 0.92,
        v_min: float = 0.58,
        prior_lookahead: float = 0.22,
        accel_scale: float = 8.0,
        crash_penalty: float = 10.0,
        cte_weight: float = 2.0,
        mass_scale: float = 1.185,
        drag_scale: float = 3.0,
        wind_force_xyz: Sequence[float] = (-0.022, 0.018, -0.015),
        wind_gust_amp: float = 0.012,
        motor_tau: float = 0.005,
        action_delay_steps: int = 1,
        vel_noise: float = 0.015,
        accel_max: float = 6.5,
        timeout_factor: float = 3.0,
        reward_scale: float = 1.0,
        controller: str = "pid",
        controller_kwargs: Optional[Dict[str, Any]] = None,
        lookahead_m: Sequence[float] = (0.15, 0.30, 0.45),
    ) -> None:
        self.controller = str(controller)
        self.OBS_DIM = 21 + len(lookahead_m)
        self.controller_kwargs = dict(controller_kwargs or {})
        self.reward_scale = float(reward_scale)
        self.tube_radius = float(tube_radius)
        self.n_gates = int(n_gates)
        self.gate_radius = float(gate_radius)
        self.gate_len_m = float(gate_len_m)
        self.accel_scale = float(accel_scale)
        self.crash_penalty = float(crash_penalty)
        self.cte_weight = float(cte_weight)
        self.v_prior = float(v_prior)
        self.timeout_factor = float(timeout_factor)
        self.prior_kwargs = dict(lookahead_dist=float(prior_lookahead), v_nominal=float(v_prior), v_min=float(v_min), accel_max_xy=float(accel_max), accel_max_z=float(accel_max))
        base = QuadrotorFigure8Env(scale=scale, tube_radius=tube_radius, lookahead_distances=tuple(lookahead_m), accel_max_xy=accel_max, accel_max_z=accel_max)
        base.track = _FastTrack(scale=scale, tube_radius=tube_radius)
        base.physics = _FastPhysics(ctrl_dt=base.control_dt, pyb_freq=1000)
        self.cfg = QuadrotorSim2RealConfig(
            mass_scale=float(mass_scale),
            drag_scale=float(drag_scale),
            wind_force_xyz=tuple(float(v) for v in wind_force_xyz),
            wind_gust_amp=float(wind_gust_amp),
            motor_tau=float(motor_tau),
            action_delay_steps=int(action_delay_steps),
            vel_noise_std_mps=float(vel_noise),
        )
        self.env = Sim2RealPerturbedQuadrotorEnv(base, self.cfg)
        self.track = base.track
        self.L = float(self.track.lap_length)
        hz = 1.0 / base.control_dt
        self.spec = EnvSpec(
            obs_dim=self.OBS_DIM,
            act_dim=3,
            control_hz=hz,
            lap_length_m=self.L,
            action_names=("a_tangent", "a_normal", "a_lateral"),
            action_scale=(self.accel_scale,) * 3,
            nominal_steps_per_lap=int(round(self.L / float(v_prior) * hz)),
        )

    def _radius(self, s_unwrapped: float) -> float:
        if self.n_gates <= 0:
            return self.tube_radius
        arc = self.track.s_to_arc_length(s_unwrapped) % self.L
        spacing = self.L / self.n_gates
        d = (arc + 0.5 * spacing) % spacing - 0.5 * spacing
        return self.gate_radius if abs(d) <= 0.5 * self.gate_len_m else self.tube_radius

    def start_run(self, seed: int) -> None:
        self.env.rng = np.random.default_rng(int(seed) + 7919)
        if self.controller == "pid":
            self.prior = DSL_PIDPriorController(self.track, **self.prior_kwargs)
        else:
            from rl_sim2real.online import classical

            cls = {"flat": classical.DroneFlatnessPID, "mpc": classical.DroneMPC}[self.controller]
            self.prior = cls(self.track, v=self.v_prior, accel_max=self.prior_kwargs["accel_max_xy"], **self.controller_kwargs)
        self._reset()

    def _reset(self) -> None:
        self.prior.reset()
        self.o = self.env.reset(s0=0.0)
        self._prev_action = np.zeros(3, dtype=np.float64)
        self._prior_cache: Optional[np.ndarray] = None
        self._s_start = float(self.o["s"])
        self._arc_start = self.track.s_to_arc_length(self._s_start)
        self._step = 0

    def begin_lap(self) -> None:
        self._s_start = float(self.o["s"])
        self._arc_start = self.track.s_to_arc_length(self._s_start)
        self._step = 0

    def _frame(self):
        t = np.asarray(self.o["t_hat"], dtype=np.float64)
        lat = np.cross(PLANE_N, t)
        return t, PLANE_N, lat / max(float(np.linalg.norm(lat)), 1e-9)

    def observation(self, context: float) -> np.ndarray:
        o = self.o
        t, n, lat = self._frame()
        v = np.array([o["vx"], o["vy"], o["vz"]], dtype=np.float64)
        phi, th, psi = o["roll"], o["pitch"], o["yaw"]
        cphi, sphi, cth, sth, cpsi, spsi = math.cos(phi), math.sin(phi), math.cos(th), math.sin(th), math.cos(psi), math.sin(psi)
        body_z = np.array([cpsi * sth * cphi + spsi * sphi, spsi * sth * cphi - cpsi * sphi, cth * cphi], dtype=np.float64)
        la_k = []
        for la in o["lookahead"]:
            la_k.append(float(la["c_vec"] @ lat))
        r = self._radius(o["s"])
        r_next = self._radius(self.track.advance_s_by_distance(o["s"], 0.3))
        return np.array(
            [
                o["cte_inplane"] / self.tube_radius,
                o["cte_outplane"] / self.tube_radius,
                float(v @ t) / 2.0,
                float(v @ lat),
                float(v @ n),
                t[2], lat[2], n[2],
                float(body_z @ t), float(body_z @ lat), float(body_z @ n),
                o["p"] / 5.0, o["q"] / 5.0,
                self._prev_action[0], self._prev_action[1], self._prev_action[2],
                float(o["c_vec"] @ lat) / 3.0,
                *(k / 3.0 for k in la_k),
                math.sin(o["s"]), math.cos(o["s"]),
                r / self.tube_radius - r_next / self.tube_radius,
                float(context),
            ],
            dtype=np.float32,
        )

    def prior_action(self) -> np.ndarray:
        # The prior's integrator advances once per tick, however many times the harness asks.
        if self._prior_cache is None:
            acc = self.prior.compute_accel_cmd(self.o)
            t, n, lat = self._frame()
            self._prior_cache = np.clip(np.array([acc @ t, acc @ n, acc @ lat]) / self.accel_scale, -1.0, 1.0)
        return self._prior_cache.copy()

    def _progress(self) -> float:
        return self.track.s_to_arc_length(float(self.o["s"])) - self._arc_start

    def step_info(self) -> Dict[str, Any]:
        o = self.o
        t, n, lat = self._frame()
        v = np.array([o["vx"], o["vy"], o["vz"]], dtype=np.float64)
        return {
            "s_frac": float(np.clip(self._progress() / self.L, 0.0, 0.999999)),
            "step_in_lap": self._step,
            "kappa": float(o["curvature"]),
            "e_y": float(o["cte_inplane"]),
            "e_psi": math.atan2(float(v @ lat), max(float(v @ t), 1e-3)),
        }

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        self._step += 1
        a = np.asarray(action, dtype=np.float64)
        self._prev_action = a.copy()
        t, n, lat = self._frame()
        acc = self.accel_scale * (a[0] * t + a[1] * n + a[2] * lat)
        before = self._progress()
        self.o, _, flipped, _ = self.env.step(acc)
        self._prior_cache = None
        o = self.o
        dl = self._progress() - before
        cte = float(o["cte_3d"])
        r = self._radius(o["s"])
        left_tube = cte > r
        crashed = bool(flipped or left_tube)
        reward = dl / self.env.control_dt - self.cte_weight * (cte / r) ** 2 - (self.crash_penalty if crashed else 0.0)
        reason = "" if not crashed else ("flipped" if flipped else "left_tube")
        return {
            "reward": self.reward_scale * float(reward),
            "crashed": crashed,
            "crash_reason": reason,
            "lap_complete": self._progress() >= self.L,
            "metrics": {
                "cte_cm": 100.0 * cte,
                "speed_m_s": float(o["speed_3d"]),
                "s_dot_m_s": float(o["v_along"]),
                "tilt_deg": math.degrees(math.acos(max(-1.0, min(1.0, math.cos(o["roll"]) * math.cos(o["pitch"]))))),
                "x": float(o["x"]),
                "y": float(o["y"]),
            },
        }

    def recover(self) -> None:
        self._reset()

    def max_steps_per_lap(self) -> int:
        return int(math.ceil(self.timeout_factor * self.spec.nominal_steps_per_lap))
