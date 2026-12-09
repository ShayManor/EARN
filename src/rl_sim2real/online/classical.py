"""Stronger classical controllers for the controller ablation, two per sim domain.

L1 is model-based feedforward plus feedback; L2 is linear time-varying MPC. Each returns the same normalized action as
the domain's existing prior, so every method reads it unchanged through `env.prior_action()`.

Every controller has one speed knob, the cruise speed `v`, and a curvature slowdown `v_ref = v / (1 + k_slow |kappa|)`
taken over a preview window, the same shape as the existing priors. Models use only nominal parameters plus what a
step-response or steady-turn identification on the robot recovers; no controller reads the simulator's mismatch terms.
MPC input bounds are applied by saturation of the first input.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


def ltv_mpc(A, B, c, x0, xref, Q, R, Rd, uref, u_prev):
    """Condensed least-squares MPC for `x_{k+1} = A_k x_k + B_k u_k + c_k`, k = 0..N-1. Returns the first input.

    Cost: sum_k |x_{k+1} - xref_k|_Q^2 + |u_k - uref_k|_R^2 + |u_k - u_{k-1}|_Rd^2.
    """
    N, n, m = B.shape
    Sx = np.zeros((N * n, n))
    Su = np.zeros((N * n, N * m))
    s0 = np.zeros(N * n)
    Phi = np.eye(n)
    aff = np.zeros(n)
    row = np.zeros((n, N * m))
    for k in range(N):
        Phi = A[k] @ Phi
        aff = A[k] @ aff + c[k]
        row = A[k] @ row
        row[:, k * m:(k + 1) * m] = B[k]
        Sx[k * n:(k + 1) * n] = Phi
        s0[k * n:(k + 1) * n] = aff
        Su[k * n:(k + 1) * n] = row
    Qb = np.kron(np.eye(N), Q)
    Rb = np.kron(np.eye(N), R)
    D = np.eye(N * m) - np.eye(N * m, k=-m)
    Rdb = np.kron(np.eye(N), Rd)
    up = np.zeros(N * m)
    up[:m] = u_prev
    e = xref.reshape(-1) - Sx @ x0 - s0
    H = Su.T @ Qb @ Su + Rb + D.T @ Rdb @ D
    g = Su.T @ Qb @ e + Rb @ uref.reshape(-1) + D.T @ Rdb @ up
    return np.linalg.solve(H, g)[:m]


def _slowdown(kappas: Sequence[float], v: float, k_slow: float) -> float:
    return float(v) / (1.0 + float(k_slow) * max(abs(float(k)) for k in kappas))


# ----------------------------------------------------------------------------------------------------------- Spot


@lru_cache(maxsize=None)
def _identify_spot(seed: int = 0, hw_calibrated=False):
    return tuple(sorted(identify_spot_raw(seed, hw_calibrated).items()))


def identify_spot(seed: int = 0, hw_calibrated=False) -> Dict[str, float]:
    return dict(_identify_spot(seed, hw_calibrated))


def identify_spot_raw(seed: int = 0, hw_calibrated=False) -> Dict[str, float]:
    """Step-response and steady-turn identification on a fresh simulated Spot, as one would run on the robot.

    Returns velocity and yaw lag time constants, steady yaw-rate gain, and the lateral slip coefficient
    `vy_slip = -c_slip * vx * wz`, each at 0.7 m/s.
    """
    from rl_sim2real.online.envs import SpotSimEnv, _NoJumpDisturbanceClient

    if hw_calibrated:
        # The noisy calibrated plant: each test is repeated and averaged, as one would on the robot.
        env = SpotSimEnv(hw_calibrated=hw_calibrated)
        env.start_run(seed)
        cl = env.client
        lim = np.array(cl.vel_limits)
        send, reps = (lambda cmd: env._calibrated_send(np.array(cmd) / lim)), 10
    else:
        cl = _NoJumpDisturbanceClient(seed=seed)
        send, reps = (lambda cmd: cl.send_velocity(*cmd)), 1
    dt = cl.control_period

    def run(cmd, n):
        trs = []
        for _ in range(reps):
            cl.set_pose(0.0, 0.0, 0.0)
            out = []
            for _ in range(n):
                send(cmd)
                out.append((cl.vx, cl.vy, cl.wz, cl.x, cl.y, cl.yaw))
            trs.append(out)
        return np.mean(np.array(trs), axis=0)

    tr = run((0.7, 0.0, 0.0), 60)
    tau_v = dt * float(np.argmax(tr[:, 0] >= (1 - math.exp(-1)) * tr[-1, 0]) + 1)
    tr = run((0.7, 0.0, 0.6), 120)
    i63 = int(np.argmax(tr[:, 2] >= (1 - math.exp(-1)) * tr[-1, 2]) + 1)
    tau_w = dt * i63
    g_w = float(tr[-1, 2] / 0.6)
    # Lateral slip from the world-frame drift of the last 40 ticks, expressed in the body frame.
    d = np.diff(tr[-41:, 3:5], axis=0) / dt
    yaw = tr[-40:, 5]
    vy_body = float(np.mean(-np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1]))
    c_slip = -vy_body / max(tr[-1, 0] * tr[-1, 2], 1e-6)
    return dict(tau_v=tau_v, tau_w=tau_w, g_w=g_w, c_slip=c_slip)


class _SpotBase:
    def __init__(self, spline, vel_limits, v: float, k_slow: float, preview_m: float, model: Optional[Dict[str, float]]):
        self.spline = spline
        self.vel_limits = tuple(float(x) for x in vel_limits)
        self.v = float(v)
        self.k_slow = float(k_slow)
        self.preview_m = float(preview_m)
        self.model = model or identify_spot()

    def v_ref(self, s: float) -> float:
        ks = [self.spline.query_at_s(s + d)[3] for d in np.linspace(0.0, self.preview_m, 6)]
        return _slowdown(ks, self.v, self.k_slow)

    def _norm(self, vx, vy, wz) -> np.ndarray:
        vf, vl, wm = self.vel_limits
        return np.clip(np.array([vx / vf, vy / vl, wz / wm], dtype=np.float64), -1.0, 1.0)


class SpotFrenetLQR(_SpotBase):
    """L1: decoupled Frenet feedback with curvature, lag, slip, and yaw-gain feedforward.

    Heading tracks the path tangent through yaw rate; lateral error is removed by crabbing (`vy`), which Spot supports
    and Pure Pursuit does not use. Feedback gains are the LQR gains of the two decoupled integrators.
    """

    def __init__(self, spline, vel_limits, v=0.7, k_slow=0.25, preview_m=1.0, k_y=2.0, k_psi=2.5, crab=True, model=None):
        super().__init__(spline, vel_limits, v, k_slow, preview_m, model)
        self.k_y, self.k_psi, self.crab = float(k_y), float(k_psi), bool(crab)

    def compute(self, frenet, state) -> np.ndarray:
        s = float(frenet["s"])
        v = self.v_ref(s)
        m = self.model
        kappa_ff = self.spline.query_at_s(s + v * m["tau_w"])[3]
        wz_ff = kappa_ff * v
        if not self.crab:
            # Without crabbing, heading carries both corrections: the nose points into the turn by `c_slip * wz_ff`
            # to cancel the outward slip (`e_y' = v e_psi - c_slip v wz`), and steers onto the path by `k_y e_y`.
            psi_ref = m["c_slip"] * wz_ff - math.atan(self.k_y * float(frenet["e_y"]))
            wz = (wz_ff - self.k_psi * (float(frenet["e_psi"]) - psi_ref)) / max(m["g_w"], 0.3)
            return self._norm(v, 0.0, wz)
        wz = (wz_ff - self.k_psi * float(frenet["e_psi"])) / max(m["g_w"], 0.3)
        vy = -self.k_y * float(frenet["e_y"]) + m["c_slip"] * v * wz_ff
        return self._norm(v, vy, wz)


class SpotMPC(_SpotBase):
    """L2: LTV MPC on the Frenet error model with identified first-order velocity lags, yaw gain, and slip.

    State `[e_y, e_psi, vx, vy, wz]` (actual body velocities), input commanded `[vx, vy, wz]`, horizon `N` ticks.
    """

    def __init__(self, spline, vel_limits, v=0.7, k_slow=0.25, preview_m=1.0, N=20, q_y=60.0, q_psi=4.0,
                 q_v=2.0, r=0.05, rd=0.5, crab=True, model=None, dt=0.05):
        super().__init__(spline, vel_limits, v, k_slow, preview_m, model)
        self.N, self.dt, self.crab = int(N), float(dt), bool(crab)
        self.Q = np.diag([q_y, q_psi, q_v, 0.0, 0.0])
        self.R = r * np.eye(3)
        self.Rd = rd * np.eye(3)
        self.u_prev = np.zeros(3)

    def reset(self):
        self.u_prev = np.zeros(3)

    def compute(self, frenet, state) -> np.ndarray:
        m, dt, N = self.model, self.dt, self.N
        av = dt / (m["tau_v"] + dt)
        aw = dt / (m["tau_w"] + dt)
        c, g = m["c_slip"], m["g_w"]
        A = np.zeros((N, 5, 5))
        B = np.zeros((N, 5, 3))
        cc = np.zeros((N, 5))
        xref = np.zeros((N, 5))
        uref = np.zeros((N, 3))
        s = float(frenet["s"])
        for k in range(N):
            V = self.v_ref(s)
            K = self.spline.query_at_s(s)[3]
            W = K * V
            Ak = np.eye(5)
            # e_y' = V e_psi + vy - c (V wz + W vx - V W)
            Ak[0, 1] += dt * V
            Ak[0, 3] += dt
            Ak[0, 4] += -dt * c * V
            Ak[0, 2] += -dt * c * W
            cc[k, 0] = dt * c * V * W
            # e_psi' = wz - K vx
            Ak[1, 4] += dt
            Ak[1, 2] += -dt * K
            Ak[2, 2] -= av
            Ak[3, 3] -= av
            Ak[4, 4] -= aw
            A[k] = Ak
            B[k, 2, 0] = av
            B[k, 3, 1] = av if self.crab else 0.0
            B[k, 4, 2] = aw * g
            # Without crabbing, the slip is cancelled by pointing the nose into the turn instead.
            xref[k] = [0.0, 0.0 if self.crab else c * W, V, 0.0, 0.0]
            uref[k] = [V, c * V * W if self.crab else 0.0, W / max(g, 0.3)]
            s += V * dt
        x0 = np.array([frenet["e_y"], frenet["e_psi"], state["vx"], state["vy"], state["wz"]], dtype=np.float64)
        u = ltv_mpc(A, B, cc, x0, xref, self.Q, self.R, self.Rd, uref, self.u_prev)
        vf, vl, wm = self.vel_limits
        u = np.array([np.clip(u[0], 0.0, vf), np.clip(u[1], -vl, vl) if self.crab else 0.0, np.clip(u[2], -wm, wm)])
        self.u_prev = u
        return self._norm(*u)


# ---------------------------------------------------------------------------------------------------------- Drone


class _DroneBase:
    def __init__(self, track, v, k_slow, preview_m, accel_max, dt=0.02):
        self.track = track
        self.v, self.k_slow, self.preview_m = float(v), float(k_slow), float(preview_m)
        self.accel_max = float(accel_max)
        self.dt = float(dt)

    def v_ref(self, s: float) -> float:
        ks = [self.track.kinematics(self.track.advance_s_by_distance(s, d))[9] for d in np.linspace(0.0, self.preview_m, 5)]
        return _slowdown(ks, self.v, self.k_slow)

    def ref(self, s: float):
        k = self.track.kinematics(s)
        return np.array(k[0:3]), np.array(k[3:6]), np.asarray(k[10], dtype=np.float64)


class DroneFlatnessPID(_DroneBase):
    """L1: closest-point tracking with full flatness feedforward (centripetal and tangential acceleration, drag), PID
    feedback, and latency compensation by state prediction (Mellinger and Kumar, 2011, with the attitude loop left to the env)."""

    def __init__(self, track, v=0.6, k_slow=0.05, preview_m=0.35, wn=7.0, zeta=0.9, ki=4.0, k_drag=0.0,
                 t_pred=0.02, accel_max=6.5, dt=0.02):
        super().__init__(track, v, k_slow, preview_m, accel_max, dt)
        self.kp, self.kd, self.ki, self.k_drag = wn * wn, 2.0 * zeta * wn, float(ki), float(k_drag)
        self.t_pred = float(t_pred)
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)
        self.last = np.zeros(3)

    def compute_accel_cmd(self, o) -> np.ndarray:
        pos = np.array([o["x"], o["y"], o["z"]])
        vel = np.array([o["vx"], o["vy"], o["vz"]])
        # The command sent now takes effect after the latency and lag: predict the state `t_pred` ahead.
        tp = self.t_pred
        pos = pos + vel * tp + 0.5 * self.last * tp * tp
        vel = vel + self.last * tp
        s = self.track.advance_s_by_distance(float(o["s"]), float(np.dot(vel, o["t_hat"])) * tp)
        p_ref, t, cvec = self.ref(s)
        V = self.v_ref(s)
        dV = (self.v_ref(self.track.advance_s_by_distance(s, 0.05)) - V) / 0.05
        e = p_ref - pos
        e = e - float(e @ t) * t
        self.integral = np.clip(self.integral + e * self.dt, -0.5, 0.5)
        a = V * V * cvec + V * dV * t + self.kp * e + self.kd * (V * t - vel) + self.ki * self.integral + self.k_drag * vel
        a = np.clip(a, -self.accel_max, self.accel_max)
        self.last = a
        return a


@lru_cache(maxsize=None)
def identify_drone(seed: int = 0) -> Tuple[float, float]:
    """Random-step identification of the commanded-to-achieved acceleration on the horizontal axes of a fresh
    simulated drone, as one would fly it under motion capture. Fits `a' = a + alpha (g u_{k-1} - a) + b` and returns
    `(tau_a, g)`. The vertical axis is left out: the hover thrust sag dominates it, and the observer absorbs that."""
    from rl_sim2real.online.drone_env import DroneRaceEnv

    d = DroneRaceEnv()
    d.start_run(seed)
    env = d.env
    env.reset(s0=0.0, initial_speed=0.0)
    rng = np.random.default_rng(seed)
    U, V = [], []
    u = np.zeros(3)
    for k in range(300):
        if k % 8 == 0:
            u = np.array([*rng.choice([-2.0, 2.0], size=2), 0.0])
        env.step(u + np.array([0.0, 0.0, 2.4]))
        U.append(u.copy())
        V.append(env.env.physics.vel.copy())
    U, V = np.array(U), np.array(V)
    acc = np.diff(V, axis=0) / env.control_dt
    taus, gains = [], []
    for ax in range(2):
        X = np.c_[acc[1:-1, ax], U[0:len(acc) - 2, ax], np.ones(len(acc) - 2)]
        th = np.linalg.lstsq(X, acc[2:, ax], rcond=None)[0]
        al = 1.0 - th[0]
        taus.append(env.control_dt * (1.0 - al) / al)
        gains.append(th[1] / al)
    return float(np.mean(taus)), float(np.mean(gains))


class DroneMPC(_DroneBase):
    """L2: linear MPC on a point mass with the identified one-tick latency, first-order acceleration lag and gain,
    linear drag, and an offset-free disturbance observer.

    State `[p, v, a, u_prev]` per world axis (12), input commanded acceleration (3).
    """

    def __init__(self, track, v=0.6, k_slow=0.05, preview_m=0.35, N=20, q_p=400.0, q_v=4.0, r=0.002, rd=0.02,
                 k_drag=0.0, l_obs=0.3, accel_max=6.5, dt=0.02, model=None):
        super().__init__(track, v, k_slow, preview_m, accel_max, dt)
        self.N, self.k_drag, self.l_obs = int(N), float(k_drag), float(l_obs)
        tau, self.g = model or identify_drone()
        al = dt / (tau + dt)
        I3 = np.eye(3)
        A = np.zeros((12, 12))
        A[0:3, 0:3] = I3
        A[0:3, 3:6] = dt * I3
        A[3:6, 3:6] = (1.0 - self.k_drag * dt) * I3
        A[3:6, 6:9] = dt * I3
        A[6:9, 6:9] = (1.0 - al) * I3
        A[6:9, 9:12] = al * self.g * I3
        B = np.zeros((12, 3))
        B[9:12] = I3
        self.A, self.B = A, B
        self.Q = np.diag([q_p] * 3 + [q_v] * 3 + [0.0] * 6)
        self.R = r * I3
        self.Rd = rd * I3
        self.reset()

    def reset(self):
        self.u_prev = np.zeros(3)
        self.a_hat = np.zeros(3)
        self.d_hat = np.zeros(3)
        self.v_pred = None

    def compute_accel_cmd(self, o) -> np.ndarray:
        dt, N = self.dt, self.N
        pos = np.array([o["x"], o["y"], o["z"]])
        vel = np.array([o["vx"], o["vy"], o["vz"]])
        if self.v_pred is not None:
            self.d_hat = np.clip(self.d_hat + self.l_obs * (vel - self.v_pred) / dt, -4.0, 4.0)
        A = np.repeat(self.A[None], N, 0)
        B = np.repeat(self.B[None], N, 0)
        c = np.zeros((N, 12))
        c[:, 3:6] = dt * self.d_hat
        xref = np.zeros((N, 12))
        uref = np.zeros((N, 3))
        s = float(o["s"])
        for k in range(N):
            V = self.v_ref(s)
            s_next = self.track.advance_s_by_distance(s, V * dt)
            p, t, cvec = self.ref(s_next)
            xref[k, 0:3] = p
            xref[k, 3:6] = V * t
            uref[k] = (V * V * cvec - self.d_hat + self.k_drag * V * t) / self.g
            s = s_next
        x0 = np.concatenate([pos, vel, self.a_hat, self.u_prev])
        u = np.clip(ltv_mpc(A, B, c, x0, xref, self.Q, self.R, self.Rd, uref, self.u_prev), -self.accel_max, self.accel_max)
        # Propagate the internal model one tick: the lagged acceleration and the velocity it produces.
        al = self.A[6, 9] / self.g
        self.v_pred = (1.0 - self.k_drag * dt) * vel + dt * (self.a_hat + self.d_hat)
        self.a_hat = (1.0 - al) * self.a_hat + al * self.g * self.u_prev
        self.u_prev = u
        return u


# ------------------------------------------------------------------------------------------------------------ Arm


class _ArmBase:
    F_XY, F_Z = 26.0, 18.0

    def __init__(self, env, v, k_slow, preview_ds, m_hat, mu_hat, b_hat, kp_f, ki_f, dt=0.02):
        self.env = env  # the wrapped wipe env, read for state
        self.track = env.track
        self.cfg = env.cfg
        self.v, self.k_slow, self.preview_ds = float(v), float(k_slow), float(preview_ds)
        self.m_hat, self.mu_hat, self.b_hat = float(m_hat), float(mu_hat), float(b_hat)
        self.kp_f, self.ki_f = float(kp_f), float(ki_f)
        self.dt = float(dt)
        self.reset()

    def reset(self):
        self.int_f = 0.0
        self.int_y = 0.0

    def v_ref(self, s: float) -> float:
        ks = [self.track.eval_point(s + d)[3] for d in np.linspace(0.0, self.preview_ds, 6)]
        return _slowdown(ks, self.v, self.k_slow)

    def frame(self):
        e = self.env
        s = e.phase_s
        _, e_y, _, kappa = self.track.project(e.ee_pos[:2], s)
        _, t, _, _ = self.track.eval_point(s)
        n = np.array([-t[1], t[0]])
        return s, float(e_y), float(kappa), t, n

    def normal_force(self) -> float:
        """Hybrid force/position: PI on contact force (Raibert and Craig, 1981), with velocity damping."""
        e = self.env
        err = self.cfg.target_fz - float(e.contact_force[2])
        self.int_f = float(np.clip(self.int_f + err * self.dt, -40.0, 40.0))
        return (self.kp_f * err + self.ki_f * self.int_f - 20.0 * float(e.ee_vel[2])) / self.F_Z

    def friction_ff(self, v_t: float) -> float:
        fz = max(float(self.env.contact_force[2]), 0.0)
        return self.mu_hat * fz * float(np.tanh(v_t / 0.02)) + self.b_hat * v_t


class ArmHybridFF(_ArmBase):
    """L1: hybrid force/position control with inertia, centripetal, friction, and drag feedforward, PD plus integral on
    lateral error, and a velocity loop along the path."""

    def __init__(self, env, v=0.42, k_slow=0.05, preview_ds=0.4, m_hat=2.45, mu_hat=0.28, b_hat=0.85, k_v=12.0,
                 ki_v=30.0, wn=12.0, zeta=0.9, ki_y=40.0, kp_f=1.0, ki_f=8.0, dt=0.02):
        super().__init__(env, v, k_slow, preview_ds, m_hat, mu_hat, b_hat, kp_f, ki_f, dt)
        self.k_v, self.ki_v = float(k_v), float(ki_v)
        self.kp, self.kd, self.ki_y = wn * wn, 2.0 * zeta * wn, float(ki_y)

    def reset(self):
        super().reset()
        self.int_v = 0.0

    def compute(self) -> np.ndarray:
        e = self.env
        s, e_y, kappa, t, n = self.frame()
        v_t = float(e.ee_vel[:2] @ t)
        ey_dot = float(e.ee_vel[:2] @ n)
        V = self.v_ref(s)
        self.int_y = float(np.clip(self.int_y + e_y * self.dt, -0.05, 0.05))
        self.int_v = float(np.clip(self.int_v + (V - v_t) * self.dt, -0.5, 0.5))
        f_t = self.m_hat * (self.k_v * (V - v_t) + self.ki_v * self.int_v) + self.friction_ff(v_t)
        f_n = self.m_hat * (v_t * v_t * kappa - self.kp * e_y - self.kd * ey_dot - self.ki_y * self.int_y)
        return np.clip([f_t / self.F_XY, self.normal_force(), f_n / self.F_XY], -1.0, 1.0)


class ArmMPC(_ArmBase):
    """L2: in-plane LTV MPC on a point mass with the one-tick command latency, nominal friction and drag, centripetal
    coupling, and an offset-free disturbance observer; PI hybrid force control on the normal axis.

    State `[e_y, e_y_dot, v_t, u_t_prev, u_n_prev]` in newtons of commanded force, input `[u_t, u_n]`.
    """

    def __init__(self, env, v=0.42, k_slow=0.05, preview_ds=0.4, m_hat=2.45, mu_hat=0.28, b_hat=0.85, N=15,
                 q_y=4e4, q_yd=10.0, q_v=50.0, r=1e-4, rd=1e-3, l_obs=0.3, kp_f=1.0, ki_f=8.0, dt=0.02):
        super().__init__(env, v, k_slow, preview_ds, m_hat, mu_hat, b_hat, kp_f, ki_f, dt)
        self.N, self.l_obs = int(N), float(l_obs)
        self.Q = np.diag([q_y, q_yd, q_v, 0.0, 0.0])
        self.R = r * np.eye(2)
        self.Rd = rd * np.eye(2)

    def reset(self):
        super().reset()
        self.u_prev = np.zeros(2)
        self.d_hat = np.zeros(2)
        self.pred = None

    def compute(self) -> np.ndarray:
        e, dt, N, mh = self.env, self.dt, self.N, self.m_hat
        s, e_y, kappa, t, n = self.frame()
        v_t = float(e.ee_vel[:2] @ t)
        ey_dot = float(e.ee_vel[:2] @ n)
        meas = np.array([ey_dot, v_t])
        if self.pred is not None:
            self.d_hat = np.clip(self.d_hat + self.l_obs * mh * (meas - self.pred) / dt, -15.0, 15.0)
        fric = self.friction_ff(v_t)
        A = np.zeros((N, 5, 5))
        B = np.zeros((N, 5, 2))
        c = np.zeros((N, 5))
        xref = np.zeros((N, 5))
        uref = np.zeros((N, 2))
        ss = s
        for k in range(N):
            V = self.v_ref(ss)
            K = self.track.eval_point(ss)[3]
            Ak = np.eye(5)
            Ak[0, 1] = dt
            # Lateral: m e_y'' = u_n - m V^2 K - b e_y' + d_n, linearized with v_t ~ V.
            Ak[1, 1] -= dt * self.b_hat / mh
            Ak[1, 4] = dt / mh
            c[k, 1] = dt * (-V * V * K + self.d_hat[0] / mh)
            # Tangential: m v_t' = u_t - friction - b v_t + d_t.
            Ak[2, 2] -= dt * self.b_hat / mh
            Ak[2, 3] = dt / mh
            c[k, 2] = dt * (-(fric - self.b_hat * v_t) + self.d_hat[1]) / mh
            Ak[3, 3] = 0.0
            Ak[4, 4] = 0.0
            A[k] = Ak
            B[k, 3, 0] = 1.0
            B[k, 4, 1] = 1.0
            xref[k] = [0.0, 0.0, V, 0.0, 0.0]
            uref[k] = [fric - self.b_hat * v_t + self.b_hat * V - self.d_hat[1], mh * V * V * K - self.d_hat[0]]
            ds_dl = 1.0 / max(float(np.hypot(self.track.a * math.cos(ss), self.track.b * math.cos(2 * ss))), 1e-3)
            ss += V * dt * ds_dl
        x0 = np.array([e_y, ey_dot, v_t, self.u_prev[0], self.u_prev[1]])
        u = np.clip(ltv_mpc(A, B, c, x0, xref, self.Q, self.R, self.Rd, uref, self.u_prev), -self.F_XY, self.F_XY)
        a_n = (self.u_prev[1] - mh * v_t * v_t * kappa - self.b_hat * ey_dot) / mh
        a_t = (self.u_prev[0] - fric) / mh
        self.pred = meas + dt * np.array([a_n, a_t])
        self.u_prev = u
        return np.clip([u[0] / self.F_XY, self.normal_force(), u[1] / self.F_XY], -1.0, 1.0)
