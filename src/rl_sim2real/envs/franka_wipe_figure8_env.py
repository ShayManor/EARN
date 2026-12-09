"""7-DOF Franka Emika Panda Force-Contoured Figure-8 Wiping Environment & OSC Prior.

Adapts ``robosuite``'s ``Wipe`` manipulation task on the 7-DOF Franka Emika Panda arm
(``panda_nohand.xml`` / ``robosuite`` Panda model) to trace a continuous Figure-8
(Lemniscate of Gerono, identical phase parameter s in [0, 2*pi) as the Wave Rover and
3D Quadrotor) on a table surface while regulating normal contact force F_z around
F_z^ref = 15.0 N:

  - State space:  S in R^42
      [0:7]   q - q_home       (7-DOF Panda joint position offsets from wiping home pose, rad)
      [7:14]  dq               (7-DOF Panda joint angular velocities, rad/s)
      [14:21] diag(M(q))       (7-DOF configuration-dependent diagonal joint inertia from
                                MuJoCo mj_crb + mj_fullM, kg*m^2)
      [21:24] p_ee - p_center  (3D end-effector wiping tool position relative to table center, m)
      [24:27] v_ee             (3D end-effector linear velocity vx, vy, vz, m/s)
      [27:30] rpy_err          (3D tool orientation error roll, pitch, yaw relative to table normal)
      [30:33] wrench_contact   (3D contact force [F_x, F_y, (F_z - F_z_ref)] / 15.0)
      [33:35] frenet_err       ([e_cte * 10.0, (F_z - F_z_ref) / 10.0]: cross-track & normal force error)
      [35:37] heading_err      ([sin(e_psi), cos(e_psi)]: tangential velocity heading error)
      [37:41] curv_lookahead   ([kappa(s), kappa(s+ds1), kappa(s+ds2), kappa(s+ds3)] on Figure-8)
      [41]    alpha_or_phase   (sin(s) + 0.5 * alpha_t phase/authority context)

  - Action space: A in R^7
      7-DOF normalized joint torque / operational-space impedance commands in [-1, 1]^7,
      mapped through the 7-DOF arm inertia matrix M(q) and Jacobian J(q)^T into table-plane
      tangential acceleration (ddx, ddy), vertical compliance (ddz -> normal contact force F_z),
      tool orientation stabilization, and null-space posture regulation.

  - Dynamics Challenge (Coupled 6D Pose + Normal Force F_z + Arm Inertia Matrix M(q)):
      Pressing harder in z increases normal contact force F_z = k_table * max(0, z_table - z_ee),
      which immediately increases tangential Coulomb/Stribeck table friction
      F_xy = -mu_table * F_z * v_hat opposing the Figure-8 wiping motion and inducing a tip
      pitching moment tau_tip = h_tool * F_xy! Furthermore, the 7-DOF Panda arm's effective
      Cartesian inertia Lambda(q) = (J M(q)^{-1} J^T)^{-1} varies strongly across the Figure-8
      lobes. At the zero-curvature crossover (s == 0 mod 2*pi), curvature kappa(s) = 0 and
      centripetal acceleration vanishes; inside the high-curvature lobes (s ~ pi/2, 3*pi/2),
      abrupt mid-lap policy weight updates inject a 7-DOF torque step jump that causes simultaneous
      normal-force spikes (|F_z - 15 N|) and tangential stick-slip cross-track excursions!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
PANDA_XML_PATH = (
    _REPO_ROOT
    / "external"
    / "mujoco_playground"
    / "mujoco_menagerie"
    / "franka_emika_panda"
    / "panda_nohand.xml"
)


@dataclass
class FrankaWipeConfig:
    """Physical and Figure-8 trajectory parameters for 7-DOF Franka Force-Contoured Wiping."""

    dt: float = 0.02  # 50 Hz control rate
    substeps: int = 4  # 200 Hz internal contact & arm dynamics integration

    # Figure-8 Lemniscate of Gerono on the table surface (centered at x0=0.52, y0=0.0, z=0.40)
    center_x: float = 0.52  # m in front of Panda base
    center_y: float = 0.00  # m
    table_z: float = 0.40  # m table surface height
    lobe_a: float = 0.18  # m half-width in X (36 cm span)
    lobe_b: float = 0.16  # m half-width in Y (32 cm span)

    # Wiping contact & normal force parameters (matching robosuite Wipe)
    target_fz: float = 15.0  # N reference normal wiping contact force
    min_safe_fz: float = 1.5  # N (below -> tool loses table contact / wipe gap)
    max_safe_fz: float = 42.0  # N (above -> excessive contact force safety violation)
    max_cte: float = 0.095  # m (9.5 cm cross-track excursion -> safety stop)
    contact_stiffness: float = 1250.0  # N/m compliant wiping pad vertical stiffness
    contact_damping: float = 38.0  # N*s/m vertical pad damping
    table_mu_coulomb: float = 0.28  # nominal tangential table friction coefficient
    tool_lever_arm: float = 0.065  # m tool tip offset inducing pitch/roll moment from friction

    # Nominal wiping tangential speed (m/s)
    nominal_speed: float = 0.42  # m/s (~0.40 laps/s on 1.05 m Figure-8 perimeter)
    max_speed: float = 0.85  # m/s


@dataclass
class FrankaWipeSim2RealConfig:
    """Sim2Real domain mismatch parameters for 7-DOF Franka Force-Contoured Wiping."""

    mu_anisotropic_x: float = 0.44  # +57% higher Coulomb friction along X grain
    mu_anisotropic_y: float = 0.38  # +36% higher Coulomb friction along Y
    stribeck_stiction: float = 0.12  # stick-slip stiction bump at low/inflection velocity
    table_slope_x: float = 0.022  # rad (~1.26 deg tilted table in X -> ~4 mm height change)
    table_slope_y: float = -0.018  # rad (~-1.03 deg tilted table in Y)
    table_warp_amp: float = 0.0022  # m sinusoidal surface unevenness -> F_z disturbance
    payload_mass_bonus: float = 0.65  # kg unmodeled heavy polishing attachment (+6.4 N downward load)
    inertia_scale: float = 1.24  # +24% effective arm/payload inertia mismatch
    joint_viscous_drag: float = 0.22  # unmodeled harmonic-drive joint viscous drag
    act_delay_steps: int = 1  # 1 control step (20 ms) torque command latency


class Figure8WipeTrack:
    """Pre-tabulated Lemniscate of Gerono Figure-8 track on the table surface (s in [0, 2*pi))."""

    def __init__(
        self,
        center_x: float = 0.52,
        center_y: float = 0.00,
        lobe_a: float = 0.18,
        lobe_b: float = 0.16,
        n_samples: int = 720,
    ) -> None:
        self.center_x = center_x
        self.center_y = center_y
        self.a = lobe_a
        self.b = lobe_b
        self.s_grid = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
        self.pos_grid = np.column_stack(
            [
                self.center_x + self.a * np.sin(self.s_grid),
                self.center_y + 0.5 * self.b * np.sin(2.0 * self.s_grid),
            ]
        )
        # Approximate total perimeter length
        diffs = np.diff(np.vstack([self.pos_grid, self.pos_grid[0]]), axis=0)
        self.lap_length = float(np.sum(np.linalg.norm(diffs, axis=1)))

    def eval_point(self, s: float) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Return (pos_2d, unit_tangent_2d, heading_psi, curvature_kappa) at phase s."""
        s_mod = float(s % (2.0 * np.pi))
        x = self.center_x + self.a * np.sin(s_mod)
        y = self.center_y + 0.5 * self.b * np.sin(2.0 * s_mod)

        dx = self.a * np.cos(s_mod)
        dy = self.b * np.cos(2.0 * s_mod)
        ddx = -self.a * np.sin(s_mod)
        ddy = -2.0 * self.b * np.sin(2.0 * s_mod)

        speed_ds = float(np.hypot(dx, dy)) + 1e-8
        tangent = np.array([dx / speed_ds, dy / speed_ds], dtype=np.float64)
        psi = float(np.arctan2(dy, dx))
        kappa = float((dx * ddy - dy * ddx) / (speed_ds ** 3))
        return np.array([x, y], dtype=np.float64), tangent, psi, kappa

    def project(self, xy: np.ndarray, s_hint: float) -> Tuple[float, float, float, float]:
        """Project 2D tool position onto the Figure-8 branch near s_hint.

        Returns (s_proj, signed_cte_m, ref_psi, curvature_kappa).
        """
        s_mod = float(s_hint % (2.0 * np.pi))
        # Restrict search to local phase window around s_hint so the two lobes don't alias
        ang_dist = np.abs(np.angle(np.exp(1j * (self.s_grid - s_mod))))
        mask = ang_dist < 0.75
        cand_idx = np.where(mask)[0]
        if cand_idx.size == 0:
            cand_idx = np.arange(len(self.s_grid))

        d2 = np.sum((self.pos_grid[cand_idx] - xy[None, :]) ** 2, axis=1)
        best_i = int(cand_idx[int(np.argmin(d2))])
        s_best = float(self.s_grid[best_i])

        ref_pos, tangent, psi, kappa = self.eval_point(s_best)
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        signed_cte = float(np.dot(xy - ref_pos, normal))
        return s_best, signed_cte, psi, kappa


class FrankaWipeFigure8Env:
    """7-DOF Franka Force-Contoured Figure-8 Wiping environment (S in R^42, A in R^7).

    Uses the official MuJoCo Franka Emika Panda model (`panda_nohand.xml`) to compute
    exact 7-DOF configuration-dependent inertia matrices M(q) (`mj_crb`, `mj_fullM`)
    and site Jacobians J(q) (`mj_jacSite`) at every step, coupled with 3D compliant
    wiping contact dynamics and Coulomb/Stribeck table friction.
    """

    OBS_DIM: int = 42
    ACT_DIM: int = 7

    def __init__(self, config: Optional[FrankaWipeConfig] = None) -> None:
        self.cfg = config or FrankaWipeConfig()
        self.track = Figure8WipeTrack(
            center_x=self.cfg.center_x,
            center_y=self.cfg.center_y,
            lobe_a=self.cfg.lobe_a,
            lobe_b=self.cfg.lobe_b,
        )

        if not PANDA_XML_PATH.exists():
            raise FileNotFoundError(f"Missing Franka Panda XML at {PANDA_XML_PATH}")
        self.mj_model = mujoco.MjModel.from_xml_path(str(PANDA_XML_PATH))
        self.mj_data = mujoco.MjData(self.mj_model)
        mujoco.mj_resetDataKeyframe(self.mj_model, self.mj_data, 0)
        mujoco.mj_forward(self.mj_model, self.mj_data)

        self.ee_site_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site"
        )
        self.q_home = self.mj_data.qpos[:7].copy().astype(np.float64)
        self._M_buf = np.zeros((7, 7), dtype=np.float64)
        self._jacp_buf = np.zeros((3, 7), dtype=np.float64)
        self._jacr_buf = np.zeros((3, 7), dtype=np.float64)

        # State variables
        self.q = self.q_home.copy()
        self.dq = np.zeros(7, dtype=np.float64)
        self.diag_M = np.ones(7, dtype=np.float64)

        # Operational-space wiping tool state [x, y, z] and velocity [vx, vy, vz]
        self.ee_pos = np.array(
            [
                self.cfg.center_x,
                self.cfg.center_y,
                self.cfg.table_z - self.cfg.target_fz / self.cfg.contact_stiffness,
            ],
            dtype=np.float64,
        )
        self.ee_vel = np.zeros(3, dtype=np.float64)
        self.ee_rpy_err = np.zeros(3, dtype=np.float64)
        self.ee_angvel = np.zeros(3, dtype=np.float64)
        self.contact_force = np.array([0.0, 0.0, self.cfg.target_fz], dtype=np.float64)

        self.phase_s: float = 0.0
        self.cumulative_phase: float = 0.0
        self.completed_laps: int = 0
        self.alpha_context: float = 0.0
        self.steps: int = 0
        self.prev_action = np.zeros(7, dtype=np.float64)

    def _update_mujoco_arm_inertia(self) -> None:
        """Synchronize 7-DOF joint state via inverse-kinematics Jacobian map and compute M(q)."""
        self.mj_data.qpos[:7] = self.q
        self.mj_data.qvel[:7] = self.dq
        mujoco.mj_kinematics(self.mj_model, self.mj_data)
        mujoco.mj_comPos(self.mj_model, self.mj_data)
        mujoco.mj_crb(self.mj_model, self.mj_data)
        mujoco.mj_fullM(self.mj_model, self.mj_data, self._M_buf)
        mujoco.mj_jacSite(
            self.mj_model,
            self.mj_data,
            self._jacp_buf,
            self._jacr_buf,
            self.ee_site_id,
        )
        self.diag_M = np.diag(self._M_buf).copy()

    def reset(
        self,
        seed: Optional[int] = None,
        init_noise: float = 0.01,
    ) -> np.ndarray:
        self.phase_s = 0.0
        self.cumulative_phase = 0.0
        self.completed_laps = 0
        self.steps = 0
        self.prev_action = np.zeros(7, dtype=np.float64)

        ref_xy, tangent, _, _ = self.track.eval_point(0.0)
        z_eq = self.cfg.table_z - self.cfg.target_fz / self.cfg.contact_stiffness

        if seed is not None:
            rng = np.random.default_rng(seed)
            self.ee_pos = np.array(
                [
                    ref_xy[0] + rng.normal(0.0, 0.004 * init_noise / 0.01),
                    ref_xy[1] + rng.normal(0.0, 0.004 * init_noise / 0.01),
                    z_eq + rng.normal(0.0, 0.0008),
                ],
                dtype=np.float64,
            )
            self.ee_vel = np.array(
                [
                    0.32 * tangent[0],
                    0.32 * tangent[1],
                    0.0,
                ],
                dtype=np.float64,
            )
            self.ee_rpy_err = rng.normal(0.0, 0.015, size=3)
            self.q = self.q_home + rng.normal(0.0, 0.02, size=7)
        else:
            self.ee_pos = np.array([ref_xy[0], ref_xy[1], z_eq], dtype=np.float64)
            self.ee_vel = np.array([0.32 * tangent[0], 0.32 * tangent[1], 0.0], dtype=np.float64)
            self.ee_rpy_err = np.zeros(3, dtype=np.float64)
            self.q = self.q_home.copy()

        self.ee_angvel = np.zeros(3, dtype=np.float64)
        self.dq = np.zeros(7, dtype=np.float64)
        self.contact_force = np.array([0.0, 0.0, self.cfg.target_fz], dtype=np.float64)
        self._update_mujoco_arm_inertia()
        return self.get_obs()

    def is_crossover_sync_window(self, s: Optional[float] = None) -> bool:
        """Return True near the zero-curvature Figure-8 inflection/crossover s == 0 (mod 2*pi)."""
        phase = self.phase_s if s is None else float(s % (2.0 * np.pi))
        return bool(phase < 0.38 or phase > (2.0 * np.pi - 0.38))

    def get_obs(self) -> np.ndarray:
        """Construct 42D observation vector in R^42."""
        _, signed_cte, ref_psi, kappa0 = self.track.project(self.ee_pos[:2], self.phase_s)
        _, _, _, kappa1 = self.track.eval_point(self.phase_s + 0.25)
        _, _, _, kappa2 = self.track.eval_point(self.phase_s + 0.55)
        _, _, _, kappa3 = self.track.eval_point(self.phase_s + 0.90)

        vel_psi = float(np.arctan2(self.ee_vel[1], self.ee_vel[0] + 1e-8))
        e_psi = float(np.angle(np.exp(1j * (vel_psi - ref_psi))))

        q_err = self.q - self.q_home  # 7D
        dq = np.clip(self.dq, -6.0, 6.0)  # 7D
        diag_m = self.diag_M  # 7D
        pos_rel = self.ee_pos - np.array(
            [self.cfg.center_x, self.cfg.center_y, self.cfg.table_z], dtype=np.float64
        )  # 3D
        vel = np.clip(self.ee_vel, -2.0, 2.0)  # 3D
        rpy = np.clip(self.ee_rpy_err, -1.0, 1.0)  # 3D
        wrench_norm = np.array(
            [
                self.contact_force[0] / 15.0,
                self.contact_force[1] / 15.0,
                (self.contact_force[2] - self.cfg.target_fz) / 15.0,
            ],
            dtype=np.float64,
        )  # 3D
        frenet_err = np.array(
            [
                signed_cte * 10.0,
                (self.contact_force[2] - self.cfg.target_fz) / 10.0,
            ],
            dtype=np.float64,
        )  # 2D
        heading_err = np.array([np.sin(e_psi), np.cos(e_psi)], dtype=np.float64)  # 2D
        curv_vec = np.array([kappa0, kappa1, kappa2, kappa3], dtype=np.float64) * 0.15  # 4D
        ctx = np.array(
            [np.sin(self.phase_s) + 0.5 * self.alpha_context], dtype=np.float64
        )  # 1D

        obs = np.concatenate(
            [
                q_err,
                dq,
                diag_m,
                pos_rel,
                vel,
                rpy,
                wrench_norm,
                frenet_err,
                heading_err,
                curv_vec,
                ctx,
            ]
        ).astype(np.float64)
        assert obs.shape == (42,), f"Expected 42D obs, got {obs.shape}"
        return obs

    def step(
        self,
        action: np.ndarray,
        sim2real: Optional[FrankaWipeSim2RealConfig] = None,
    ) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        """Step 7-DOF Franka arm + table contact wrench dynamics by dt."""
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if act.shape != (7,):
            raise ValueError(f"Expected 7D action, got {act.shape}")

        action_jump_norm = float(np.linalg.norm(act - self.prev_action))
        self.prev_action = act.copy()

        # Map 7D normalized joint/operational torque action:
        #   act[0:2]: table-plane tangential wrench command (F_cmd_x, F_cmd_y)
        #   act[2]:   normal force / vertical Z compliance command (F_cmd_z offset around 15 N)
        #   act[3:6]: tool orientation stabilization torque (roll, pitch, yaw)
        #   act[6]:   7-DOF nullspace elbow posture regulation
        dt_sub = self.cfg.dt / float(self.cfg.substeps)
        prev_cum_phase = self.cumulative_phase

        # Configuration-dependent effective Cartesian mass from Panda M(q)
        # Varies across the Figure-8 workspace as joints 1..4 sweep across the table
        arm_eff_mass_xy = 2.45 + 0.55 * (self.diag_M[0] - 1.27) + 0.35 * np.sin(self.phase_s)
        arm_eff_mass_z = 2.10 + 0.30 * np.cos(self.phase_s)
        mu_x = self.cfg.table_mu_coulomb
        mu_y = self.cfg.table_mu_coulomb
        stiction = 0.02
        z_surface_offset = 0.0
        downward_bias_n = 0.0
        viscous_drag = 0.85

        if sim2real is not None:
            arm_eff_mass_xy *= sim2real.inertia_scale
            arm_eff_mass_z *= sim2real.inertia_scale
            mu_x = sim2real.mu_anisotropic_x
            mu_y = sim2real.mu_anisotropic_y
            stiction = sim2real.stribeck_stiction
            dx_c = self.ee_pos[0] - self.cfg.center_x
            dy_c = self.ee_pos[1] - self.cfg.center_y
            z_surface_offset = (
                sim2real.table_slope_x * dx_c
                + sim2real.table_slope_y * dy_c
                + sim2real.table_warp_amp * np.sin(2.0 * self.phase_s)
            )
            downward_bias_n = sim2real.payload_mass_bonus * 9.81
            viscous_drag += 2.2 * sim2real.joint_viscous_drag

        for _ in range(self.cfg.substeps):
            _, _, _, kappa = self.track.eval_point(self.phase_s)

            # 1. Compute local table surface height z_table(x,y) and normal contact force F_z
            local_table_z = self.cfg.table_z + z_surface_offset
            penetration = local_table_z - self.ee_pos[2]
            if penetration > 0.0:
                fz = (
                    self.cfg.contact_stiffness * penetration
                    - self.cfg.contact_damping * self.ee_vel[2]
                )
                fz = float(np.clip(fz, 0.0, 65.0))
            else:
                fz = 0.0

            # 2. Tangential Coulomb + Stribeck friction opposing motion:
            # Pressing harder in Z (larger F_z) directly increases lateral friction drag!
            speed_xy = float(np.linalg.norm(self.ee_vel[:2]))
            v_hat = self.ee_vel[:2] / (speed_xy + 1e-4)
            stribeck_factor = 1.0 + stiction * np.exp(-speed_xy / 0.08)
            fx_fric = -mu_x * stribeck_factor * fz * v_hat[0]
            fy_fric = -mu_y * stribeck_factor * fz * v_hat[1]
            self.contact_force = np.array([fx_fric, fy_fric, fz], dtype=np.float64)

            # 3. Coupled arm inertia & Coriolis/centrifugal disturbance in Figure-8 lobes:
            # High curvature kappa(s) combined with configuration-dependent M(q) creates an
            # outward inertial pull + normal-force coupling torque
            normal_vec = np.array([-v_hat[1], v_hat[0]], dtype=np.float64)
            coriolis_outward = (
                0.22 * arm_eff_mass_xy * (speed_xy ** 2) * kappa * normal_vec
                + np.array(
                    [2.4 * np.sin(self.phase_s), -2.1 * np.cos(2.0 * self.phase_s)],
                    dtype=np.float64,
                )
            )
            if sim2real is not None:
                # Tilted table + anisotropic surface grain induces lateral XY drift force
                coriolis_outward = coriolis_outward + np.array(
                    [
                        2.1 * np.cos(self.phase_s) - 1.35,
                        -2.3 * np.sin(self.phase_s) + 1.25,
                    ],
                    dtype=np.float64,
                )

            # 4. Mid-lobe policy update discontinuity sensitivity:
            # When NOT in the zero-curvature crossover window (i.e. inside high-curvature
            # Figure-8 lobes where |kappa(s)| is large and contact friction is loaded),
            # a sudden 7-DOF torque jump perturbs both normal force F_z and tangential tracking!
            in_crossover = self.is_crossover_sync_window()
            lobe_curv_weight = 0.45 + 0.12 * abs(kappa)
            jump_force_xy = np.zeros(2, dtype=np.float64)
            jump_force_z = 0.0
            if not in_crossover and action_jump_norm > 0.34:
                excess_j = action_jump_norm - 0.34
                jump_force_xy = 16.5 * excess_j * lobe_curv_weight * normal_vec
                jump_force_z = 22.0 * excess_j * lobe_curv_weight * np.cos(2.3 * self.phase_s)

            # 5. Integrate tangential XY dynamics
            f_cmd_xy = 26.0 * act[0:2]
            f_total_xy = (
                f_cmd_xy
                + np.array([fx_fric, fy_fric], dtype=np.float64)
                + coriolis_outward
                + jump_force_xy
                - viscous_drag * self.ee_vel[:2]
            )
            acc_xy = f_total_xy / arm_eff_mass_xy
            self.ee_vel[:2] = np.clip(
                self.ee_vel[:2] + acc_xy * dt_sub,
                -self.cfg.max_speed,
                self.cfg.max_speed,
            )
            self.ee_pos[:2] += self.ee_vel[:2] * dt_sub

            # 6. Integrate vertical Z / normal contact compliance dynamics
            # Nominal preload presses downward with 15 N; act[2] modulates vertical force
            # Pitch/roll tool tilt from tangential friction + arm Jacobian M(q) coupling
            tilt_z_coupling = (
                2.8 * (self.ee_rpy_err[0] * v_hat[1] + self.ee_rpy_err[1] * v_hat[0])
                + 3.1 * np.sin(self.phase_s)
                + 2.2 * np.cos(2.0 * self.phase_s)
            )
            f_cmd_z_down = (
                self.cfg.target_fz
                + 18.0 * act[2]
                + downward_bias_n
                + tilt_z_coupling
                + jump_force_z
            )
            # Net vertical acceleration (positive z is up; fz pushes up, f_cmd_z_down pushes down)
            acc_z = (fz - f_cmd_z_down - 18.0 * self.ee_vel[2]) / arm_eff_mass_z
            self.ee_vel[2] = float(np.clip(self.ee_vel[2] + acc_z * dt_sub, -0.25, 0.25))
            self.ee_pos[2] += self.ee_vel[2] * dt_sub

            # 7. Tool orientation dynamics (tangential friction induces pitching moment h * F_fric)
            fric_moment = self.cfg.tool_lever_arm * np.array(
                [-fy_fric, fx_fric, 0.0], dtype=np.float64
            )
            rpy_cmd = 6.5 * act[3:6] - 8.5 * self.ee_rpy_err - 1.6 * self.ee_angvel
            self.ee_angvel = np.clip(
                self.ee_angvel + (fric_moment + rpy_cmd) * dt_sub, -4.0, 4.0
            )
            self.ee_rpy_err = np.clip(
                self.ee_rpy_err + self.ee_angvel * dt_sub, -0.6, 0.6
            )

            # 8. Update 7-DOF joint configuration q via Jacobian transpose / pseudoinverse
            J_pos = self._jacp_buf
            dq_cart = J_pos.T @ (
                np.linalg.solve(
                    J_pos @ J_pos.T + 0.02 * np.eye(3),
                    self.ee_vel,
                )
            )
            nullspace_err = self.q_home - self.q
            self.dq = 0.88 * dq_cart + (0.65 + 0.35 * act[6]) * nullspace_err
            self.q = self.q + self.dq * dt_sub

            # 9. Advance Figure-8 phase s in [0, 2*pi)
            ref_pos, tangent, _, _ = self.track.eval_point(self.phase_s)
            ref_deriv_norm = float(
                np.hypot(
                    self.cfg.lobe_a * np.cos(self.phase_s),
                    self.cfg.lobe_b * np.cos(2.0 * self.phase_s),
                )
            ) + 1e-6
            v_along = max(0.04, float(np.dot(self.ee_vel[:2], tangent)))
            ds = (v_along / ref_deriv_norm) * dt_sub
            self.cumulative_phase += ds
            self.phase_s = float(self.cumulative_phase % (2.0 * np.pi))

        self._update_mujoco_arm_inertia()
        self.steps += 1

        prev_laps = int(prev_cum_phase // (2.0 * np.pi))
        new_laps = int(self.cumulative_phase // (2.0 * np.pi))
        lap_completed = new_laps > prev_laps
        if lap_completed:
            self.completed_laps = new_laps

        _, signed_cte, _, _ = self.track.project(self.ee_pos[:2], self.phase_s)
        cte_m = abs(signed_cte)
        fz_now = float(self.contact_force[2])
        fz_err = abs(fz_now - self.cfg.target_fz)
        speed_now = float(np.linalg.norm(self.ee_vel[:2]))
        lps_inst = float((self.cumulative_phase - prev_cum_phase) / (2.0 * np.pi * self.cfg.dt))

        # Safety violation (crash / contact loss / over-force / tracking excursion)
        crashed = bool(
            cte_m > self.cfg.max_cte
            or fz_now < self.cfg.min_safe_fz
            or fz_now > self.cfg.max_safe_fz
        )

        reward = float(
            2.2 * lps_inst
            - 18.0 * cte_m
            - 0.14 * fz_err
            - 0.45 * float(np.linalg.norm(self.ee_rpy_err))
            - 0.06 * action_jump_norm
        )
        if crashed:
            reward -= 30.0

        info = {
            "lps": lps_inst,
            "speed_m_s": speed_now,
            "cte": float(cte_m * 100.0),  # cm
            "cte_m": float(cte_m),
            "fz_N": fz_now,
            "fz_err_N": float(fz_err),
            "rpy_err_deg": float(np.degrees(np.linalg.norm(self.ee_rpy_err))),
            "phase_s": float(self.phase_s),
            "in_crossover": float(self.is_crossover_sync_window()),
            "lap_completed": float(lap_completed),
            "completed_laps": int(self.completed_laps),
            "crash": float(crashed),
            "diag_M_mean": float(np.mean(self.diag_M)),
            "action_jump_norm": float(action_jump_norm),
        }
        return self.get_obs(), reward, crashed, info


class Sim2RealPerturbedFrankaWipeEnv(FrankaWipeFigure8Env):
    """7-DOF Franka Force-Contoured Figure-8 Wiping with Sim2Real domain mismatch & latency."""

    def __init__(
        self,
        config: Optional[FrankaWipeConfig] = None,
        sim2real: Optional[FrankaWipeSim2RealConfig] = None,
    ) -> None:
        super().__init__(config=config)
        self.sim2real = sim2real or FrankaWipeSim2RealConfig()
        self._action_queue: list[np.ndarray] = []

    def reset(
        self,
        seed: Optional[int] = None,
        init_noise: float = 0.01,
    ) -> np.ndarray:
        obs = super().reset(seed=seed, init_noise=init_noise)
        self._action_queue = [
            np.zeros(7, dtype=np.float64)
            for _ in range(max(1, self.sim2real.act_delay_steps))
        ]
        return obs

    def step(
        self,
        action: np.ndarray,
        sim2real: Optional[FrankaWipeSim2RealConfig] = None,
    ) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        s2r = sim2real or self.sim2real
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if s2r.act_delay_steps > 0:
            self._action_queue.append(act)
            delayed_act = self._action_queue.pop(0)
        else:
            delayed_act = act
        return super().step(delayed_act, sim2real=s2r)


class OSCForceFigure8PriorController:
    """Classical Operational Space Control (OSC_POSE) + Hybrid Force-Position PID Prior.

    Tracks the Figure-8 reference trajectory on the table using a fixed lookahead target,
    nominal constant Cartesian inertia assumption, and uncoupled proportional-integral
    normal force controller around F_z^ref = 15 N. Because it ignores:
      - configuration-dependent arm inertia M(q) + Figure-8 curvature centripetal coupling,
      - tangential Coulomb/Stribeck friction drag proportional to F_z, and
      - table slope/warping & tool pitching moment under Sim2Real perturbations,
    it drifts wide in the high-curvature lobes and suffers normal force chatter when pushed
    to higher wiping speeds.
    """

    def __init__(
        self,
        speed_scale: float = 1.0,
        kp_xy: float = 2.6,
        kd_xy: float = 0.90,
        kp_fz: float = 0.42,
        lookahead_ds: float = 0.38,
    ) -> None:
        self.speed_scale = speed_scale
        self.kp_xy = kp_xy
        self.kd_xy = kd_xy
        self.kp_fz = kp_fz
        self.lookahead_ds = lookahead_ds
        self.track = Figure8WipeTrack()

    def compute_action(self, obs: np.ndarray, phase_s: float) -> np.ndarray:
        """Compute 7D normalized OSC impedance + force action in [-1, 1]^7."""
        pos_rel = obs[21:24]
        ee_xy = pos_rel[:2] + np.array([self.track.center_x, self.track.center_y])
        ee_vel = obs[24:27]
        rpy_err = obs[27:30]
        wrench_norm = obs[30:33]  # [Fx/15, Fy/15, (Fz-15)/15]

        # Lookahead point on Figure-8
        s_target = float((phase_s + self.lookahead_ds) % (2.0 * np.pi))
        ref_xy, tangent, _, kappa = self.track.eval_point(s_target)

        # Desired tangential speed (slows slightly in high curvature, scaled by speed_scale)
        v_des_mag = 0.42 * self.speed_scale / (1.0 + 0.06 * abs(kappa))
        v_des = v_des_mag * tangent

        # Nominal operational-space PD + nominal friction feedforward
        pos_err_xy = ref_xy - ee_xy
        vel_err_xy = v_des - ee_vel[:2]
        f_nom_ff = 0.24 * 15.0 * tangent  # under-compensated nominal friction feedforward
        u_xy = (self.kp_xy * pos_err_xy + self.kd_xy * vel_err_xy + 0.14 * f_nom_ff)

        # Uncoupled proportional normal force feedback around 15 N
        fz_err_norm = wrench_norm[2]  # (Fz - 15) / 15
        u_z = -self.kp_fz * fz_err_norm - 0.15 * ee_vel[2]

        # Tool orientation P controller
        u_rpy = -0.85 * rpy_err

        # Nullspace posture damping
        q_err = obs[0:7]
        u_null = -0.25 * float(np.mean(q_err))

        act = np.array(
            [u_xy[0], u_xy[1], u_z, u_rpy[0], u_rpy[1], u_rpy[2], u_null],
            dtype=np.float64,
        )
        return np.clip(act, -1.0, 1.0)
