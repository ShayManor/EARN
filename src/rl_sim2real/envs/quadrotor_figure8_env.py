"""safe-control-gym 3D Quadrotor Figure-8 (`quadrotor_3D_track`) Environment & Prior Controller.

Faithfully implements UTIAS DSL's `safe-control-gym` 3D Crazyflie 2.x (`cf2x.urdf`)
quadrotor benchmark (`examples/pid/config_overrides/quadrotor_3D/quadrotor_3D_track.yaml`):
  - Physical model: Bitcraze Crazyflie 2.0 X-config (`cf2x.urdf`: M=0.027 kg, L=0.0397 m,
    Ixx=Iyy=1.4e-5, Izz=2.17e-5 kg*m^2, kf=3.16e-10, km=7.94e-12, t2w=2.25,
    1000 Hz sub-stepped SE(3) rigid-body dynamics + blade drag + ground effect).
  - Reference trajectory: 3D Tilted Lemniscate of Gerono (Figure-8) in the plane
    with point [0, 0, 0.5] and normal [0, 1, 1] (`trajectory_scale = 0.75`):
        x_ref(s) = S * sin(s)
        y_ref(s) = -0.25 - (S / 4) * sin(2s)
        z_ref(s) =  0.75 + (S / 4) * sin(2s)
    with arc length L_lap = 4.306 m and 3D safety corridor tube radius r_tube = 0.18 m.
  - Classical Control Prior (`DSL_PIDPriorController`): UTIAS DSL's cascaded SE(3) PID
    controller (`safe_control_gym/controllers/pid/pid.py`: P=[0.4, 0.4, 1.25],
    I=[0.05, 0.05, 0.05], D=[0.2, 0.2, 0.5] outer position loop + SO(3) attitude loop
    P_tor=[70000, 70000, 60000], D_tor=[20000, 20000, 12000]).
"""
import math
import os
import xml.etree.ElementTree as etxml
from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


DEFAULT_URDF_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "external",
        "safe-control-gym",
        "safe_control_gym",
        "envs",
        "gym_pybullet_drones",
        "assets",
        "cf2x.urdf",
    )
)


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians into [-pi, pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def rot_xyz(phi: float, theta: float, psi: float) -> np.ndarray:
    """Extrinsic X-Y-Z (intrinsic Z-Y-X / 3-2-1) rotation matrix R_ob from body to world frame.
    Matches `safe_control_gym.math_and_models.transformations.csRotXYZ`.
    """
    cphi, sphi = math.cos(phi), math.sin(phi)
    cth, sth = math.cos(theta), math.sin(theta)
    cpsi, spsi = math.cos(psi), math.sin(psi)
    return np.array(
        [
            [cpsi * cth, cpsi * sth * sphi - spsi * cphi, cpsi * sth * cphi + spsi * sphi],
            [spsi * cth, spsi * sth * sphi + cpsi * cphi, spsi * sth * cphi - cpsi * sphi],
            [-sth, cth * sphi, cth * cphi],
        ],
        dtype=np.float64,
    )


class Figure8Track3D:
    """3D Tilted Lemniscate of Gerono Figure-8 from `safe-control-gym` (`quadrotor_3D_track.yaml`).

    Planar figure-8 in `xz` with `scale = 0.75`, `offset = [0, 1.0]`, orthogonally projected
    onto the 3D plane defined by `proj_point = [0, 0, 0.5]` and `proj_normal = [0, 1, 1]`:
        x(s) =  S * sin(s)
        y(s) = -0.25 - 0.25 * S * sin(2s)
        z(s) =  0.75 + 0.25 * S * sin(2s)
    for s in [0, 2*pi).
    At s = 0 and s = pi (the central 3D self-intersection at [0, -0.25, 0.75]),
    the second derivative p''(s) = [0, 0, 0], so 3D curvature kappa(0) = kappa(pi) = 0.
    """

    def __init__(
        self,
        scale: float = 0.75,
        y_center: float = -0.25,
        z_center: float = 0.75,
        tube_radius: float = 0.18,
        table_size: int = 2048,
    ):
        self.scale = float(scale)
        self.y_center = float(y_center)
        self.z_center = float(z_center)
        self.tube_radius = float(tube_radius)
        self.half_width = float(tube_radius)

        self._table_n = int(table_size)
        self._s_grid = np.linspace(0.0, 2.0 * math.pi, self._table_n + 1)
        ds = self._s_grid[1] - self._s_grid[0]
        speeds = np.array([self.speed_ds(s) for s in self._s_grid], dtype=np.float64)
        seg_len = 0.5 * (speeds[:-1] + speeds[1:]) * ds
        self._arc_table = np.concatenate([[0.0], np.cumsum(seg_len)])
        self.lap_length = float(self._arc_table[-1])

    def point(self, s: float):
        S = self.scale
        s2 = 2.0 * s
        x = S * math.sin(s)
        y = self.y_center - 0.25 * S * math.sin(s2)
        z = self.z_center + 0.25 * S * math.sin(s2)
        return x, y, z

    def derivatives(self, s: float):
        S = self.scale
        s2 = 2.0 * s
        cs1, sn1 = math.cos(s), math.sin(s)
        cs2, sn2 = math.cos(s2), math.sin(s2)

        dx = S * cs1
        dy = -0.5 * S * cs2
        dz = 0.5 * S * cs2

        ddx = -S * sn1
        ddy = S * sn2
        ddz = -S * sn2

        dddx = -S * cs1
        dddy = 2.0 * S * cs2
        dddz = -2.0 * S * cs2
        return (dx, dy, dz), (ddx, ddy, ddz), (dddx, dddy, dddz)

    def speed_ds(self, s: float) -> float:
        (dx, dy, dz), _, _ = self.derivatives(s)
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def kinematics(self, s: float):
        """Return `(x, y, z, tx, ty, tz, nx, ny, nz, curvature, c_vec)` at phase `s`.

        - `t_hat = (tx, ty, tz)` is the unit 3D tangent vector.
        - `c_vec = d(t_hat)/dl` is the 3D curvature vector pointing toward the center of turn
          (in the tilted track plane), with magnitude `curvature = ||c_vec||_2`.
        """
        x, y, z = self.point(s)
        (dx, dy, dz), (ddx, ddy, ddz), _ = self.derivatives(s)
        d1 = np.array([dx, dy, dz], dtype=np.float64)
        d2 = np.array([ddx, ddy, ddz], dtype=np.float64)

        norm1 = max(float(np.linalg.norm(d1)), 1e-9)
        t_hat = d1 / norm1

        # Curvature vector d(t_hat)/dl = (d2 - (d2 . t_hat) t_hat) / norm1^2
        d2_perp = d2 - float(np.dot(d2, t_hat)) * t_hat
        c_vec = d2_perp / (norm1 * norm1)
        curvature = float(np.linalg.norm(c_vec))
        if curvature > 1e-8:
            n_hat = c_vec / curvature
        else:
            # Default normal in the tilted track plane perpendicular to t_hat
            plane_n = np.array([0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], dtype=np.float64)
            n_hat = np.cross(plane_n, t_hat)
            n_norm = max(float(np.linalg.norm(n_hat)), 1e-9)
            n_hat = n_hat / n_norm

        return (
            x,
            y,
            z,
            float(t_hat[0]),
            float(t_hat[1]),
            float(t_hat[2]),
            float(n_hat[0]),
            float(n_hat[1]),
            float(n_hat[2]),
            curvature,
            c_vec,
        )

    def s_to_arc_length(self, s: float) -> float:
        two_pi = 2.0 * math.pi
        laps = math.floor(s / two_pi)
        rem = s - laps * two_pi
        idx_f = rem / two_pi * self._table_n
        i0 = int(math.floor(idx_f))
        i1 = min(i0 + 1, self._table_n)
        frac = idx_f - i0
        arc_rem = (1.0 - frac) * self._arc_table[i0] + frac * self._arc_table[i1]
        return laps * self.lap_length + float(arc_rem)

    def arc_length_between(self, s0: float, s1: float) -> float:
        return self.s_to_arc_length(s1) - self.s_to_arc_length(s0)

    def advance_s_by_distance(self, s: float, dist_m: float, steps: int = 4) -> float:
        cur_s = float(s)
        dt_step = float(dist_m) / max(int(steps), 1)
        for _ in range(max(int(steps), 1)):
            spd = max(self.speed_ds(cur_s), 1e-6)
            cur_s += dt_step / spd
        return cur_s

    def project(
        self,
        x: float,
        y: float,
        z: float,
        vx: float,
        vy: float,
        vz: float,
        s_prev: float,
        search_window: float = 1.05,
        n_coarse: int = 45,
    ):
        """Project 3D drone position `(x, y, z)` onto the 3D tilted Figure-8 around `s_prev`.

        Unwraps `s` smoothly across the `[0, -0.25, 0.75]` self-intersection (`s = 0` vs `s = pi`)
        using a local phase window + velocity alignment penalty.
        """
        candidates = np.linspace(s_prev - search_window, s_prev + search_window, n_coarse)
        v_vec = np.array([vx, vy, vz], dtype=np.float64)
        v_norm = float(np.linalg.norm(v_vec))

        best_s = float(s_prev)
        best_score = float("inf")
        for sc in candidates:
            px, py, pz, tx, ty, tz, _, _, _, _, _ = self.kinematics(float(sc))
            dist2 = (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2
            if v_norm > 0.15:
                cos_align = (vx * tx + vy * ty + vz * tz) / v_norm
                vel_pen = 0.025 * (1.0 - cos_align)
            else:
                vel_pen = 0.0
            score = dist2 + vel_pen
            if score < best_score:
                best_score = score
                best_s = float(sc)

        # 4 iterations of Newton refinement on f(s) = (p(s) - p) . p'(s) = 0
        s = best_s
        for _ in range(4):
            px, py, pz = self.point(s)
            (dx, dy, dz), (ddx, ddy, ddz), _ = self.derivatives(s)
            ex, ey, ez = px - x, py - y, pz - z
            f = ex * dx + ey * dy + ez * dz
            df = (dx * dx + dy * dy + dz * dz) + (ex * ddx + ey * ddy + ez * ddz)
            if abs(df) > 1e-8:
                step = np.clip(f / df, -0.25, 0.25)
                s = float(s - step)

        s = float(np.clip(s, s_prev - search_window, s_prev + search_window))
        px, py, pz, tx, ty, tz, nx, ny, nz, curvature, c_vec = self.kinematics(s)
        t_hat = np.array([tx, ty, tz], dtype=np.float64)
        e_vec = np.array([x - px, y - py, z - pz], dtype=np.float64)
        # Remove tangential component
        e_perp = e_vec - float(np.dot(e_vec, t_hat)) * t_hat
        cte_3d = float(np.linalg.norm(e_perp))

        # Decompose perpendicular error into:
        #   1) Out-of-plane error along plane normal n_plane = [0, 1, 1] / sqrt(2)
        #   2) In-plane lateral error along binormal b_plane = n_plane x t_hat
        plane_n = np.array([0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], dtype=np.float64)
        inplane_lat_dir = np.cross(plane_n, t_hat)
        lat_norm = max(float(np.linalg.norm(inplane_lat_dir)), 1e-9)
        inplane_lat_dir = inplane_lat_dir / lat_norm

        cte_inplane = float(np.dot(e_perp, inplane_lat_dir))
        cte_outplane = float(np.dot(e_perp, plane_n))

        return (
            s,
            cte_3d,
            cte_inplane,
            cte_outplane,
            e_perp,
            np.array([px, py, pz], dtype=np.float64),
            t_hat,
            curvature,
            c_vec,
        )


class CF2XQuadrotorPhysics:
    """Bitcraze Crazyflie 2.x (`cf2x.urdf`) 1000 Hz 12-DOF rigid-body + aerodynamic physics
    and UTIAS DSL inner-loop SO(3) attitude controller from `safe-control-gym`.
    """

    def __init__(
        self,
        urdf_path: str = DEFAULT_URDF_PATH,
        ctrl_dt: float = 0.02,
        pyb_freq: int = 1000,
        enable_drag: bool = True,
        enable_ground_effect: bool = True,
    ):
        self.ctrl_dt = float(ctrl_dt)
        self.pyb_freq = int(pyb_freq)
        self.sim_dt = 1.0 / float(self.pyb_freq)
        self.substeps = max(1, int(round(self.ctrl_dt * self.pyb_freq)))
        self.enable_drag = bool(enable_drag)
        self.enable_ground_effect = bool(enable_ground_effect)

        self.g = 9.8
        self._load_urdf(urdf_path)

        # Nominal inertial & aerodynamic parameters
        self.nominal_mass = float(self.MASS)
        self.nominal_J = self.J.copy()
        self.nominal_drag_coeff = self.DRAG_COEFF.copy()

        # Inner-loop DSL SO(3) attitude PID parameters (`safe_control_gym/controllers/pid/pid.py`)
        self.P_COEFF_TOR = np.array([70000.0, 70000.0, 60000.0], dtype=np.float64)
        self.I_COEFF_TOR = np.array([0.0, 0.0, 500.0], dtype=np.float64)
        self.D_COEFF_TOR = np.array([20000.0, 20000.0, 12000.0], dtype=np.float64)
        self.MIXER_MATRIX = np.array(
            [[0.5, -0.5, -1.0], [0.5, 0.5, 1.0], [-0.5, 0.5, -1.0], [-0.5, -0.5, 1.0]],
            dtype=np.float64,
        )

        # Runtime modifiable Sim2Real parameters
        self.mass_override = float(self.MASS)
        self.J_override = self.J.copy()
        self.J_inv_override = np.linalg.inv(self.J_override)
        self.drag_scale = 1.0
        self.motor_rpm_scales = np.ones(4, dtype=np.float64)
        self.motor_tau = 0.0  # first-order rotor spin-up lag (s)
        self.com_offset_xyz = np.zeros(3, dtype=np.float64)
        self.ext_force_world = np.zeros(3, dtype=np.float64)

        # State variables
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.rpy = np.zeros(3, dtype=np.float64)  # [phi, theta, psi]
        self.omega_body = np.zeros(3, dtype=np.float64)  # [p, q, r] in body frame
        self.actual_rpm = np.full(4, self.HOVER_RPM, dtype=np.float64)
        self.last_rpm = np.full(4, self.HOVER_RPM, dtype=np.float64)
        self.last_rpy = np.zeros(3, dtype=np.float64)
        self.integral_rpy_e = np.zeros(3, dtype=np.float64)
        self.sim_time = 0.0

    def _load_urdf(self, urdf_path: str):
        if urdf_path and os.path.exists(urdf_path):
            tree = etxml.parse(urdf_path).getroot()
            self.MASS = float(tree[1][0][1].attrib["value"])
            self.L = float(tree[0].attrib["arm"])
            self.THRUST2WEIGHT_RATIO = float(tree[0].attrib["thrust2weight"])
            ixx = float(tree[1][0][2].attrib["ixx"])
            iyy = float(tree[1][0][2].attrib["iyy"])
            izz = float(tree[1][0][2].attrib["izz"])
            self.J = np.diag([ixx, iyy, izz]).astype(np.float64)
            self.KF = float(tree[0].attrib["kf"])
            self.KM = float(tree[0].attrib["km"])
            self.GND_EFF_COEFF = float(tree[0].attrib["gnd_eff_coeff"])
            self.PROP_RADIUS = float(tree[0].attrib["prop_radius"])
            drag_xy = float(tree[0].attrib["drag_coeff_xy"])
            drag_z = float(tree[0].attrib["drag_coeff_z"])
            self.DRAG_COEFF = np.array([drag_xy, drag_xy, drag_z], dtype=np.float64)
            self.PWM2RPM_SCALE = float(tree[0].attrib["pwm2rpm_scale"])
            self.PWM2RPM_CONST = float(tree[0].attrib["pwm2rpm_const"])
            self.MIN_PWM = float(tree[0].attrib["pwm_min"])
            self.MAX_PWM = float(tree[0].attrib["pwm_max"])
        else:
            # Exact cf2x.urdf constants
            self.MASS = 0.027
            self.L = 0.0397
            self.THRUST2WEIGHT_RATIO = 2.25
            self.J = np.diag([1.4e-5, 1.4e-5, 2.17e-5]).astype(np.float64)
            self.KF = 3.16e-10
            self.KM = 7.94e-12
            self.GND_EFF_COEFF = 11.36859
            self.PROP_RADIUS = 2.31348e-2
            self.DRAG_COEFF = np.array([9.1785e-7, 9.1785e-7, 10.311e-7], dtype=np.float64)
            self.PWM2RPM_SCALE = 0.2685
            self.PWM2RPM_CONST = 4070.3
            self.MIN_PWM = 20000.0
            self.MAX_PWM = 65535.0

        self.GRAVITY = self.g * self.MASS
        self.HOVER_RPM = math.sqrt(self.GRAVITY / (4.0 * self.KF))
        self.MAX_RPM = math.sqrt((self.THRUST2WEIGHT_RATIO * self.GRAVITY) / (4.0 * self.KF))
        self.MAX_THRUST = 4.0 * self.KF * (self.MAX_RPM ** 2)
        self.GND_EFF_H_CLIP = 0.25 * self.PROP_RADIUS * math.sqrt(
            (15.0 * (self.MAX_RPM ** 2) * self.KF * self.GND_EFF_COEFF) / self.MAX_THRUST
        )

    def reset_state(self, pos, vel=None, rpy=None, omega_body=None):
        self.pos = np.asarray(pos, dtype=np.float64).copy()
        self.vel = np.zeros(3, dtype=np.float64) if vel is None else np.asarray(vel, dtype=np.float64).copy()
        self.rpy = np.zeros(3, dtype=np.float64) if rpy is None else np.asarray(rpy, dtype=np.float64).copy()
        self.omega_body = (
            np.zeros(3, dtype=np.float64) if omega_body is None else np.asarray(omega_body, dtype=np.float64).copy()
        )
        hover_rpm = math.sqrt((self.mass_override * self.g) / (4.0 * self.KF))
        self.actual_rpm = np.full(4, hover_rpm, dtype=np.float64)
        self.last_rpm = self.actual_rpm.copy()
        self.last_rpy = self.rpy.copy()
        self.integral_rpy_e = np.zeros(3, dtype=np.float64)
        self.sim_time = 0.0

    def accel_cmd_to_rpm(self, accel_world: np.ndarray, target_yaw: float = 0.0) -> np.ndarray:
        """Convert desired 3D world acceleration `accel_world = [ax, ay, az]` (m/s^2, excluding +g)
        into 4 Crazyflie motor RPMs using UTIAS DSL's exact `_dslPIDPositionControl` +
        `_dslPIDAttitudeControl` from `safe_control_gym/controllers/pid/pid.py`.

        Note: The inner loop uses the NOMINAL mass `self.MASS = 0.027 kg` (matching `pid.py`
        line 250 `self.GRAVITY = self.g * self.model.quad_mass`), so any unmodeled payload mass
        must be compensated by the outer controller / RL policy.
        """
        ax, ay, az = float(accel_world[0]), float(accel_world[1]), float(accel_world[2])
        # Desired world-frame thrust vector (N) using nominal mass M_0
        target_thrust = np.array(
            [
                self.MASS * ax,
                self.MASS * ay,
                max(0.15 * self.GRAVITY, self.MASS * az + self.GRAVITY),
            ],
            dtype=np.float64,
        )

        cur_rotation = rot_xyz(self.rpy[0], self.rpy[1], self.rpy[2])
        scalar_thrust = max(0.0, float(np.dot(target_thrust, cur_rotation[:, 2])))
        thrust_pwm = (math.sqrt(scalar_thrust / (4.0 * self.KF)) - self.PWM2RPM_CONST) / self.PWM2RPM_SCALE

        norm_t = max(float(np.linalg.norm(target_thrust)), 1e-8)
        target_z_ax = target_thrust / norm_t
        target_x_c = np.array([math.cos(target_yaw), math.sin(target_yaw), 0.0], dtype=np.float64)
        cross_zx = np.cross(target_z_ax, target_x_c)
        norm_zx = max(float(np.linalg.norm(cross_zx)), 1e-8)
        target_y_ax = cross_zx / norm_zx
        target_x_ax = np.cross(target_y_ax, target_z_ax)
        target_rotation = np.column_stack([target_x_ax, target_y_ax, target_z_ax])

        # SO(3) rotation error from `_dslPIDAttitudeControl` (`pid.py` lines 227-243)
        rot_matrix_e = target_rotation.T @ cur_rotation - cur_rotation.T @ target_rotation
        rot_e = np.array([rot_matrix_e[2, 1], rot_matrix_e[0, 2], rot_matrix_e[1, 0]], dtype=np.float64)

        rpy_rates_e = -(self.rpy - self.last_rpy) / self.ctrl_dt
        self.last_rpy = self.rpy.copy()
        self.integral_rpy_e = self.integral_rpy_e - rot_e * self.ctrl_dt
        self.integral_rpy_e = np.clip(self.integral_rpy_e, -1500.0, 1500.0)
        self.integral_rpy_e[0:2] = np.clip(self.integral_rpy_e[0:2], -1.0, 1.0)

        target_torques = (
            -self.P_COEFF_TOR * rot_e
            + self.D_COEFF_TOR * rpy_rates_e
            + self.I_COEFF_TOR * self.integral_rpy_e
        )
        target_torques = np.clip(target_torques, -3200.0, 3200.0)
        pwm = np.clip(thrust_pwm + self.MIXER_MATRIX @ target_torques, self.MIN_PWM, self.MAX_PWM)
        rpm = self.PWM2RPM_SCALE * pwm + self.PWM2RPM_CONST
        return rpm

    def step_physics(self, commanded_rpm: np.ndarray):
        """Advance 1000 Hz 12-DOF `cf2x` physics for `self.substeps` (= 20 steps = 0.02 s)."""
        cmd_rpm = np.asarray(commanded_rpm, dtype=np.float64) * self.motor_rpm_scales
        min_rpm = self.PWM2RPM_SCALE * self.MIN_PWM + self.PWM2RPM_CONST
        max_rpm = self.PWM2RPM_SCALE * self.MAX_PWM + self.PWM2RPM_CONST
        cmd_rpm = np.clip(cmd_rpm, min_rpm, max_rpm)

        m = self.mass_override
        J = self.J_override
        J_inv = self.J_inv_override
        arm_xy = self.L / math.sqrt(2.0)

        for _ in range(self.substeps):
            if self.motor_tau > 1e-5:
                alpha_m = min(1.0, self.sim_dt / self.motor_tau)
                self.actual_rpm = self.actual_rpm + alpha_m * (cmd_rpm - self.actual_rpm)
            else:
                self.actual_rpm = cmd_rpm.copy()

            rpm = self.actual_rpm
            rpm_sq = rpm * rpm
            forces = rpm_sq * self.KF
            z_torques = rpm_sq * self.KM

            phi, theta, psi = float(self.rpy[0]), float(self.rpy[1]), float(self.rpy[2])
            R_ob = rot_xyz(phi, theta, psi)

            total_thrust_b = float(np.sum(forces))
            # Ground effect (`base_aviary.py` lines 401-417)
            if self.enable_ground_effect and abs(phi) < 0.5 * math.pi and abs(theta) < 0.5 * math.pi:
                h_clip = max(float(self.pos[2]), self.GND_EFF_H_CLIP)
                gnd_force = float(np.sum(rpm_sq)) * self.KF * self.GND_EFF_COEFF * ((self.PROP_RADIUS / (4.0 * h_clip)) ** 2)
                total_thrust_b += gnd_force

            force_world = R_ob @ np.array([0.0, 0.0, total_thrust_b], dtype=np.float64)
            force_world[2] -= m * self.g

            # Aerodynamic blade-flapping drag (`base_aviary.py` lines 421-441)
            if self.enable_drag:
                omega_sum = float(np.sum(2.0 * math.pi * rpm / 60.0))
                drag_factors = -self.drag_scale * self.DRAG_COEFF * omega_sum
                # Transform velocity into body frame, apply drag_factors, rotate to world frame
                vel_body = R_ob.T @ self.vel
                drag_body = drag_factors * vel_body
                force_world += R_ob @ drag_body

            force_world += self.ext_force_world

            # Body torques (`quadrotor.py` lines 555-558)
            tau_x = arm_xy * (forces[0] + forces[1] - forces[2] - forces[3])
            tau_y = arm_xy * (-forces[0] + forces[1] + forces[2] - forces[3])
            tau_z = -z_torques[0] + z_torques[1] - z_torques[2] + z_torques[3]
            # Parasitic torque from CoM offset r_com x F_thrust_body
            if np.any(self.com_offset_xyz != 0.0):
                tau_com = np.cross(self.com_offset_xyz, np.array([0.0, 0.0, total_thrust_b]))
                tau_x += float(tau_com[0])
                tau_y += float(tau_com[1])
                tau_z += float(tau_com[2])

            M_b = np.array([tau_x, tau_y, tau_z], dtype=np.float64)
            gyro = np.cross(self.omega_body, J @ self.omega_body)
            omega_dot = J_inv @ (M_b - gyro)

            acc_world = force_world / m
            self.vel = self.vel + self.sim_dt * acc_world
            self.pos = self.pos + self.sim_dt * self.vel
            self.omega_body = self.omega_body + self.sim_dt * omega_dot

            # Euler kinematics (`quadrotor.py` lines 559-561)
            p_b, q_b, r_b = float(self.omega_body[0]), float(self.omega_body[1]), float(self.omega_body[2])
            cphi, sphi = math.cos(phi), math.sin(phi)
            cth = max(abs(math.cos(theta)), 1e-4) * (1.0 if math.cos(theta) >= 0 else -1.0)
            tth = math.sin(theta) / cth

            phi_dot = p_b + sphi * tth * q_b + cphi * tth * r_b
            theta_dot = cphi * q_b - sphi * r_b
            psi_dot = (sphi / cth) * q_b + (cphi / cth) * r_b

            self.rpy[0] = wrap_angle(phi + self.sim_dt * phi_dot)
            self.rpy[1] = wrap_angle(theta + self.sim_dt * theta_dot)
            self.rpy[2] = wrap_angle(psi + self.sim_dt * psi_dot)
            self.sim_time += self.sim_dt

        self.last_rpm = self.actual_rpm.copy()


class DSL_PIDPriorController:
    """UTIAS DSL Cascaded SE(3) Lookahead PID Prior Controller (`a_prior`).

    Combines `safe-control-gym`'s `PID` position gains (`P=[0.4, 0.4, 1.25]`,
    `I=[0.05, 0.05, 0.05]`, `D=[0.2, 0.2, 0.5]` in force N, equivalent to
    mass-normalized acceleration gains `Kp = P / M_0 = [14.8, 14.8, 46.3] s^-2`,
    `Kd = D / M_0 = [7.4, 7.4, 18.5] s^-1`) with a spatial lookahead target along
    the 3D Tilted Figure-8 so the quadrotor continuously flies laps.
    """

    def __init__(
        self,
        track: Figure8Track3D,
        lookahead_dist: float = 0.22,
        v_nominal: float = 0.92,
        v_min: float = 0.58,
        curvature_speed_gain: float = 0.22,
        centripetal_ff_gain: float = 0.35,
        accel_max_xy: float = 6.5,
        accel_max_z: float = 6.5,
        ctrl_dt: float = 0.02,
    ):
        self.track = track
        self.lookahead_dist = float(lookahead_dist)
        self.v_nominal = float(v_nominal)
        self.v_min = float(v_min)
        self.curvature_speed_gain = float(curvature_speed_gain)
        self.centripetal_ff_gain = float(centripetal_ff_gain)
        self.accel_max_xy = float(accel_max_xy)
        self.accel_max_z = float(accel_max_z)
        self.ctrl_dt = float(ctrl_dt)

        # Exact UTIAS DSL `pid.py` position gains divided by nominal M_0 = 0.027 kg
        m0 = 0.027
        self.kp = np.array([0.40 / m0, 0.40 / m0, 1.25 / m0], dtype=np.float64)
        self.ki = np.array([0.05 / m0, 0.05 / m0, 0.05 / m0], dtype=np.float64)
        self.kd = np.array([0.20 / m0, 0.20 / m0, 0.50 / m0], dtype=np.float64)
        self.integral_pos_e = np.zeros(3, dtype=np.float64)

    def reset(self):
        self.integral_pos_e = np.zeros(3, dtype=np.float64)

    def compute_accel_cmd(self, obs: dict, speed_scale: float = 1.0) -> np.ndarray:
        """Compute desired 3D acceleration `[ax, ay, az]` (m/s^2) in world frame."""
        s = float(obs["s"])
        pos = np.array([obs["x"], obs["y"], obs["z"]], dtype=np.float64)
        vel = np.array([obs["vx"], obs["vy"], obs["vz"]], dtype=np.float64)

        # Lookahead target along the 3D Figure-8
        s_target = self.track.advance_s_by_distance(s, self.lookahead_dist)
        tx, ty, tz, tan_x, tan_y, tan_z, _, _, _, k_target, c_vec_target = self.track.kinematics(s_target)
        s_far = self.track.advance_s_by_distance(s, 0.35)
        _, _, _, _, _, _, _, _, _, k_far, _ = self.track.kinematics(s_far)

        k_eff = max(float(obs["curvature"]), k_target, 0.8 * k_far)
        v_des_mag = (self.v_nominal * float(speed_scale)) / (1.0 + self.curvature_speed_gain * k_eff)
        v_des_mag = float(np.clip(v_des_mag, self.v_min, 1.45))

        target_pos = np.array([tx, ty, tz], dtype=np.float64)
        target_vel = v_des_mag * np.array([tan_x, tan_y, tan_z], dtype=np.float64)

        pos_e = target_pos - pos
        vel_e = target_vel - vel

        # Exact integral clipping from `safe_control_gym/controllers/pid/pid.py` lines 180-182
        self.integral_pos_e = self.integral_pos_e + pos_e * self.ctrl_dt
        self.integral_pos_e = np.clip(self.integral_pos_e, -2.0, 2.0)
        self.integral_pos_e[2] = np.clip(self.integral_pos_e[2], -0.15, 0.15)

        # Partial centripetal feedforward (classical PID lacks full drag & high-speed banking compensation)
        _, _, _, _, _, _, _, _, _, _, c_vec_now = self.track.kinematics(s)
        a_ff = self.centripetal_ff_gain * (v_des_mag * v_des_mag) * c_vec_now

        accel_cmd = self.kp * pos_e + self.ki * self.integral_pos_e + self.kd * vel_e + a_ff
        accel_cmd[0] = np.clip(accel_cmd[0], -self.accel_max_xy, self.accel_max_xy)
        accel_cmd[1] = np.clip(accel_cmd[1], -self.accel_max_xy, self.accel_max_xy)
        accel_cmd[2] = np.clip(accel_cmd[2], -self.accel_max_z, self.accel_max_z)
        return accel_cmd

    def compute_normalized_action(self, obs: dict, speed_scale: float = 1.0) -> np.ndarray:
        """Return normalized action in `[-1, 1]^3`."""
        acc = self.compute_accel_cmd(obs, speed_scale=speed_scale)
        return np.array(
            [
                acc[0] / self.accel_max_xy,
                acc[1] / self.accel_max_xy,
                acc[2] / self.accel_max_z,
            ],
            dtype=np.float32,
        )


class QuadrotorFigure8Env:
    """50 Hz control / 1000 Hz physics 3D Quadrotor Figure-8 benchmark environment
    wrapping `CF2XQuadrotorPhysics` and `Figure8Track3D`.
    """

    QUADRANT_CHECKPOINTS = (0.5 * math.pi, math.pi, 1.5 * math.pi, 2.0 * math.pi)

    def __init__(
        self,
        control_dt: float = 0.02,
        scale: float = 0.75,
        tube_radius: float = 0.18,
        lookahead_distances=(0.15, 0.30, 0.45),
        accel_max_xy: float = 6.5,
        accel_max_z: float = 6.5,
    ):
        self.control_dt = float(control_dt)
        self.track = Figure8Track3D(scale=scale, tube_radius=tube_radius)
        self.physics = CF2XQuadrotorPhysics(ctrl_dt=self.control_dt, pyb_freq=1000)
        self.lookahead_distances = tuple(float(d) for d in lookahead_distances)
        self.accel_max_xy = float(accel_max_xy)
        self.accel_max_z = float(accel_max_z)

        self.unwrapped_s = 0.0
        self.initial_s = 0.0
        self.verified_laps = 0
        self.next_checkpoint_idx = 0
        self.step_count = 0
        self.off_track_steps = 0
        self.max_cte_3d = 0.0
        self.cte_sq_sum = 0.0
        self.prev_norm_action = np.zeros(3, dtype=np.float32)

    def denormalize_action(self, norm_action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(norm_action, dtype=np.float64), -1.0, 1.0)
        return np.array(
            [a[0] * self.accel_max_xy, a[1] * self.accel_max_xy, a[2] * self.accel_max_z],
            dtype=np.float64,
        )

    def normalize_action(self, accel_cmd: np.ndarray) -> np.ndarray:
        acc = np.asarray(accel_cmd, dtype=np.float64)
        return np.clip(
            np.array(
                [acc[0] / self.accel_max_xy, acc[1] / self.accel_max_xy, acc[2] / self.accel_max_z],
                dtype=np.float32,
            ),
            -1.0,
            1.0,
        )

    def reset(self, s0: float = 0.0, initial_speed: float = 0.65):
        px, py, pz, tx, ty, tz, _, _, _, _, _ = self.track.kinematics(s0)
        vel0 = float(initial_speed) * np.array([tx, ty, tz], dtype=np.float64)
        self.physics.reset_state(pos=[px, py, pz], vel=vel0, rpy=[0.0, 0.0, 0.0])

        self.unwrapped_s = float(s0)
        self.initial_s = float(s0)
        self.verified_laps = 0
        self.next_checkpoint_idx = 0
        self.step_count = 0
        self.off_track_steps = 0
        self.max_cte_3d = 0.0
        self.cte_sq_sum = 0.0
        self.prev_norm_action = np.zeros(3, dtype=np.float32)
        return self.get_obs()

    def _update_checkpoints(self):
        progress_s = self.unwrapped_s - self.initial_s
        while True:
            target = (
                self.verified_laps * 2.0 * math.pi
                + self.QUADRANT_CHECKPOINTS[self.next_checkpoint_idx]
            )
            if progress_s >= target:
                self.next_checkpoint_idx += 1
                if self.next_checkpoint_idx >= 4:
                    self.verified_laps += 1
                    self.next_checkpoint_idx = 0
            else:
                break

    def get_obs(self) -> dict:
        x, y, z = float(self.physics.pos[0]), float(self.physics.pos[1]), float(self.physics.pos[2])
        vx, vy, vz = float(self.physics.vel[0]), float(self.physics.vel[1]), float(self.physics.vel[2])
        roll, pitch, yaw = float(self.physics.rpy[0]), float(self.physics.rpy[1]), float(self.physics.rpy[2])
        p_b, q_b, r_b = (
            float(self.physics.omega_body[0]),
            float(self.physics.omega_body[1]),
            float(self.physics.omega_body[2]),
        )

        (
            s_new,
            cte_3d,
            cte_inplane,
            cte_outplane,
            e_perp,
            ref_pos,
            t_hat,
            curvature,
            c_vec,
        ) = self.track.project(x, y, z, vx, vy, vz, self.unwrapped_s)
        self.unwrapped_s = s_new
        self._update_checkpoints()

        v_vec = np.array([vx, vy, vz], dtype=np.float64)
        speed_3d = float(np.linalg.norm(v_vec))
        v_along = float(np.dot(v_vec, t_hat))
        v_perp_vec = v_vec - v_along * t_hat

        lookahead = []
        for dist_m in self.lookahead_distances:
            s_la = self.track.advance_s_by_distance(self.unwrapped_s, dist_m)
            lx, ly, lz, ltx, lty, ltz, _, _, _, lk, lc_vec = self.track.kinematics(s_la)
            lookahead.append(
                {
                    "s": s_la,
                    "pos": np.array([lx, ly, lz], dtype=np.float64),
                    "t_hat": np.array([ltx, lty, ltz], dtype=np.float64),
                    "curvature": lk,
                    "c_vec": lc_vec,
                }
            )

        elapsed = max(self.physics.sim_time, 1e-6)
        continuous_laps = max(0.0, (self.unwrapped_s - self.initial_s) / (2.0 * math.pi))
        max_allowed_laps = self.verified_laps + (self.next_checkpoint_idx + 1) * 0.25
        laps = min(continuous_laps, max_allowed_laps)
        lps = laps / elapsed if self.physics.sim_time > 0.0 else 0.0

        off_track = abs(cte_3d) > self.track.tube_radius
        flipped = (
            abs(roll) > 1.35
            or abs(pitch) > 1.35
            or z < 0.05
            or z > 1.95
            or cte_3d > 0.65
        )

        return {
            "time": self.physics.sim_time,
            "x": x,
            "y": y,
            "z": z,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "speed_3d": speed_3d,
            "v_along": v_along,
            "v_perp_vec": v_perp_vec,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "p": p_b,
            "q": q_b,
            "r": r_b,
            "s": self.unwrapped_s,
            "s_mod": self.unwrapped_s % (2.0 * math.pi),
            "cte": cte_3d,
            "cte_3d": cte_3d,
            "cte_inplane": cte_inplane,
            "cte_outplane": cte_outplane,
            "e_perp": e_perp,
            "ref_pos": ref_pos,
            "t_hat": t_hat,
            "curvature": curvature,
            "c_vec": c_vec,
            "lookahead": lookahead,
            "laps": laps,
            "full_laps": self.verified_laps,
            "laps_per_second": lps,
            "off_track": off_track,
            "flipped": flipped,
            "tipped": flipped,
            "prev_norm_action": self.prev_norm_action.copy(),
        }

    def step(self, accel_cmd: np.ndarray):
        """Step the 3D quadrotor for one 50 Hz control interval (`0.02 s`)."""
        acc = np.asarray(accel_cmd, dtype=np.float64)
        acc_clipped = np.array(
            [
                np.clip(acc[0], -self.accel_max_xy, self.accel_max_xy),
                np.clip(acc[1], -self.accel_max_xy, self.accel_max_xy),
                np.clip(acc[2], -self.accel_max_z, self.accel_max_z),
            ],
            dtype=np.float64,
        )
        self.prev_norm_action = self.normalize_action(acc_clipped)

        s_before = self.unwrapped_s
        rpm_cmd = self.physics.accel_cmd_to_rpm(acc_clipped, target_yaw=0.0)
        self.physics.step_physics(rpm_cmd)

        obs = self.get_obs()
        ds = obs["s"] - s_before
        dl = self.track.arc_length_between(s_before, obs["s"])

        self.step_count += 1
        if obs["off_track"]:
            self.off_track_steps += 1
        self.max_cte_3d = max(self.max_cte_3d, float(obs["cte_3d"]))
        self.cte_sq_sum += float(obs["cte_3d"]) ** 2

        reward = (
            (dl / self.control_dt)
            - 2.0 * (obs["cte_3d"] / self.track.tube_radius) ** 2
            - (2.5 if obs["off_track"] else 0.0)
            - (10.0 if obs["flipped"] else 0.0)
        )
        done = bool(obs["flipped"])
        info = {
            "ds": ds,
            "dl": dl,
            "off_track_fraction": self.off_track_steps / max(1, self.step_count),
            "rms_cte_3d": math.sqrt(self.cte_sq_sum / max(1, self.step_count)),
            "max_cte_3d": self.max_cte_3d,
        }
        return obs, float(reward), done, info


@dataclass
class QuadrotorSim2RealConfig:
    """Parametric Sim2Real hardware perturbations matching `safe-control-gym`'s
    `BASE_INERTIAL_PROP_RAND_INFO` (`M in [0.022, 0.032] kg`, `Ixx, Iyy, Izz`)
    plus battery voltage sag & rotor efficiency asymmetry, blade-flapping drag
    amplification, motor spin-up time constant, 3D wind gusts, and 1-step (20 ms)
    control latency.
    """

    name: str = "sim2real_cf2x_perturbed"
    mass_scale: float = 1.185  # 0.027 * 1.185 = 0.032 kg (upper bound of safe-control-gym rand)
    inertia_scale_xyz: tuple = (1.08, 1.08, 1.05)
    com_offset_xyz: tuple = (0.00015, -0.00012, 0.00020)
    motor_rpm_scales: tuple = (0.973, 0.968, 0.971, 0.969)
    drag_scale: float = 3.00
    motor_tau: float = 0.005  # 5 ms rotor spin-up time constant
    action_delay_steps: int = 1  # 20 ms latency at 50 Hz
    wind_force_xyz: tuple = (-0.022, 0.018, -0.015)  # Constant wind wrench (N)
    wind_gust_amp: float = 0.012  # Sinusoidal turbulence amplitude (N)
    pos_noise_std_m: float = 0.004
    vel_noise_std_mps: float = 0.015


class Sim2RealPerturbedQuadrotorEnv:
    """Wraps `QuadrotorFigure8Env` with `safe-control-gym` Sim2Real physical perturbations."""

    def __init__(self, base_env: QuadrotorFigure8Env, cfg: QuadrotorSim2RealConfig = None, seed: int = 123):
        self.env = base_env
        self.cfg = cfg or QuadrotorSim2RealConfig()
        self.rng = np.random.default_rng(seed)
        self._cmd_queue = deque()
        self._apply_physics_perturbations()

    @property
    def track(self):
        return self.env.track

    @property
    def control_dt(self):
        return self.env.control_dt

    def _apply_physics_perturbations(self):
        p = self.env.physics
        p.mass_override = p.nominal_mass * float(self.cfg.mass_scale)
        p.J_override = p.nominal_J * np.diag(self.cfg.inertia_scale_xyz)
        p.J_inv_override = np.linalg.inv(p.J_override)
        p.com_offset_xyz = np.array(self.cfg.com_offset_xyz, dtype=np.float64)
        p.motor_rpm_scales = np.array(self.cfg.motor_rpm_scales, dtype=np.float64)
        p.drag_scale = float(self.cfg.drag_scale)
        p.motor_tau = float(self.cfg.motor_tau)
        p.ext_force_world = np.array(self.cfg.wind_force_xyz, dtype=np.float64)

    def restore_nominal(self):
        p = self.env.physics
        p.mass_override = p.nominal_mass
        p.J_override = p.nominal_J.copy()
        p.J_inv_override = np.linalg.inv(p.J_override)
        p.com_offset_xyz = np.zeros(3, dtype=np.float64)
        p.motor_rpm_scales = np.ones(4, dtype=np.float64)
        p.drag_scale = 1.0
        p.motor_tau = 0.0
        p.ext_force_world = np.zeros(3, dtype=np.float64)

    def reset(self, s0: float = 0.0, initial_speed: float = 0.65):
        self._apply_physics_perturbations()
        obs = self.env.reset(s0=s0, initial_speed=initial_speed)
        self._cmd_queue.clear()
        for _ in range(max(0, int(self.cfg.action_delay_steps))):
            self._cmd_queue.append(np.zeros(3, dtype=np.float64))
        return obs

    def step(self, accel_cmd: np.ndarray):
        cmd_arr = np.asarray(accel_cmd, dtype=np.float64).copy()
        if self.cfg.action_delay_steps > 0:
            self._cmd_queue.append(cmd_arr)
            delayed_cmd = self._cmd_queue.popleft()
        else:
            delayed_cmd = cmd_arr

        # Update time-varying wind gust in world frame
        t_sim = self.env.physics.sim_time
        gust = self.cfg.wind_gust_amp * np.array(
            [
                math.sin(2.3 * t_sim + 0.4),
                math.cos(1.9 * t_sim - 0.7),
                0.6 * math.sin(3.1 * t_sim),
            ],
            dtype=np.float64,
        )
        self.env.physics.ext_force_world = np.array(self.cfg.wind_force_xyz, dtype=np.float64) + gust

        obs, reward, done, info = self.env.step(delayed_cmd)

        if self.cfg.pos_noise_std_m > 0.0 or self.cfg.vel_noise_std_mps > 0.0:
            obs = dict(obs)
            obs["vx"] = float(obs["vx"] + self.rng.normal(0.0, self.cfg.vel_noise_std_mps))
            obs["vy"] = float(obs["vy"] + self.rng.normal(0.0, self.cfg.vel_noise_std_mps))
            obs["vz"] = float(obs["vz"] + self.rng.normal(0.0, self.cfg.vel_noise_std_mps))
        return obs, reward, done, info
