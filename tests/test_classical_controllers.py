"""The controller-ablation controllers finish a nominal lap without a crash, and stay fixed within a tick."""
import numpy as np
import pytest

from rl_sim2real.online.arm_env import ArmWipeEnv
from rl_sim2real.online.drone_env import DroneRaceEnv
from rl_sim2real.online.envs import SpotSimEnv
from rl_sim2real.online.harness import run_method
from rl_sim2real.online.methods import make_method

OVAL = "results/spot_oval_real/track/figure8_spline.json"
# Tuned configs from `scripts/controller_tune.py`, run at a speed every one of them completes.
SPOT, DRONE, ARM = dict(spline_path=OVAL, v_target_m_s=1.0), dict(tube_radius=0.22, v_prior=1.0), dict(sim2real={"payload_mass_bonus": 1.0}, max_speed=1.5, speed_scale=1.0)
CASES = [
    (SpotSimEnv, SPOT, "lqr", dict(k_psi=8, k_slow=1.5, k_y=1, preview_m=0.25)),
    (SpotSimEnv, SPOT, "mpc", dict(k_slow=0.5, q_psi=10, q_y=10, rd=10)),
    (SpotSimEnv, dict(SPOT, hw_calibrated=True), "lqr", dict(crab=False, k_psi=8, k_slow=1.0, k_y=1, preview_m=0.5)),
    (SpotSimEnv, dict(SPOT, hw_calibrated=True), "mpc", dict(crab=False, k_slow=0.0, q_psi=10, q_y=100, rd=2)),
    (DroneRaceEnv, DRONE, "flat", dict(k_drag=0.3, k_slow=0.08, ki=4, t_pred=0.02, wn=7, zeta=1.0)),
    (DroneRaceEnv, DRONE, "mpc", dict(k_slow=0.06, l_obs=0.3, q_p=100, rd=1.0)),
    (ArmWipeEnv, ARM, "hybrid", dict(k_slow=0.05, k_v=12, ki_v=30, mu_hat=0.4, wn=18)),
    (ArmWipeEnv, ARM, "mpc", dict(k_slow=0.05, l_obs=0.3, q_v=20, q_y=10000)),
]

@pytest.mark.parametrize("Env,kw,controller,ckw", CASES)
def test_controller_finishes_nominal_lap(Env, kw, controller, ckw):
    env = Env(controller=controller, controller_kwargs=ckw, **kw)
    res = run_method(env, make_method("prior"), seed=0, total_laps=1)
    assert res["laps"][0]["completed"] == 1


@pytest.mark.parametrize("Env,kw,controller,ckw", CASES)
def test_prior_action_is_fixed_within_a_tick(Env, kw, controller, ckw):
    env = Env(controller=controller, controller_kwargs=ckw, **kw)
    env.start_run(0)
    env.begin_lap()
    for _ in range(5):
        a = env.prior_action()
        np.testing.assert_array_equal(a, env.prior_action())
        env.step(a)
