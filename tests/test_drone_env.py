"""`_FastPhysics` and `_FastTrack` must match the classes they replace."""
import numpy as np

from rl_sim2real.envs.quadrotor_figure8_env import CF2XQuadrotorPhysics, Figure8Track3D
from rl_sim2real.online.drone_env import DroneRaceEnv, _FastPhysics, _FastTrack


def _configure(p):
    p.mass_override = 0.032
    p.J_override = p.nominal_J * np.diag((1.08, 1.08, 1.05))
    p.J_inv_override = np.linalg.inv(p.J_override)
    p.com_offset_xyz = np.array((0.00015, -0.00012, 0.0002))
    p.motor_rpm_scales = np.array((0.973, 0.968, 0.971, 0.969))
    p.drag_scale = 3.0
    p.motor_tau = 0.005
    p.ext_force_world = np.array((-0.022, 0.018, -0.015))


def test_fast_physics_matches_reference():
    a, b = CF2XQuadrotorPhysics(), _FastPhysics()
    _configure(a), _configure(b)
    for p in (a, b):
        p.reset_state([0.0, -0.25, 0.75], vel=[0.6, -0.2, 0.2])
    rng = np.random.default_rng(0)
    # The attitude loop amplifies round-off by about 10 per 10 ticks, so compare over a short horizon.
    for _ in range(50):
        acc = rng.uniform(-1.5, 1.5, 3)
        ra, rb = a.accel_cmd_to_rpm(acc), b.accel_cmd_to_rpm(acc)
        np.testing.assert_allclose(ra, rb, rtol=1e-9)
        a.step_physics(ra), b.step_physics(rb)
        for name in ("pos", "vel", "rpy", "omega_body", "actual_rpm"):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-9, atol=1e-9)


def test_fast_project_matches_reference():
    a, b = Figure8Track3D(), _FastTrack()
    rng = np.random.default_rng(1)
    for _ in range(300):
        s = rng.uniform(0.0, 12.0)
        p = np.array(a.point(s)) + rng.normal(0.0, 0.1, 3)
        v = rng.normal(0.0, 1.0, 3)
        ra, rb = a.project(*p, *v, s), b.project(*p, *v, s)
        for x, y in zip(ra, rb):
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-9)


def test_prior_flies_a_lap_and_ticks_are_consistent():
    env = DroneRaceEnv()
    env.start_run(0)
    env.begin_lap()
    for _ in range(env.max_steps_per_lap()):
        a0 = env.prior_action()
        np.testing.assert_array_equal(a0, env.prior_action())
        assert env.observation(0.0).shape == (env.spec.obs_dim,)
        res = env.step(a0)
        assert not res["crashed"]
        if res["lap_complete"]:
            return
    raise AssertionError("prior did not finish a lap")
