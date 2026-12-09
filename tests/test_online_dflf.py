"""Paper-specified mechanics of the DFLF methods (Hildisch et al., RLJ 2025). No performance checks."""
import numpy as np
import pytest

from rl_sim2real.online.base import EnvSpec, Transition
from rl_sim2real.online.envs import SpotSimEnv
from rl_sim2real.online.harness import run_method
from rl_sim2real.online.methods import make_method
from rl_sim2real.online.methods.dflf import DFLFEndToEndSAC, DFLFResidualSAC, HDRAReplay

SPOT = EnvSpec(16, 3, 20.0, 17.0, ("vx", "vy", "wz"), (1.5, 0.5, 1.5), 586)
ROVER = EnvSpec(12, 2, 20.0, 5.0, ("v", "w"), (0.36, 3.0), 200)
GAMMA = 0.96


class _Small(DFLFResidualSAC):
    BUFFER = 5000


class _SmallE2E(DFLFEndToEndSAC):
    BUFFER = 5000


def _method(cls=_Small, spec=SPOT, seed=0):
    m = cls()
    m.begin_run(spec, seed)
    return m


def _tick(m, s_frac=0.0, done=False, truncated=False, a_prior=None, spec=None):
    spec = spec or m.spec
    a_prior = np.zeros(spec.act_dim) if a_prior is None else a_prior
    obs = np.zeros(spec.obs_dim)
    info = {"s_frac": s_frac, "step_in_lap": 0, "lap_idx": 1, "training": True}
    u = m.act(obs, a_prior, info)
    m.observe(
        Transition(obs, u, a_prior, -999.0, obs, a_prior, done=done, truncated=truncated, info=info)
    )
    return u


def _replay(capacity=64, n_step=3):
    return HDRAReplay(capacity, 2, 1, GAMMA, n_step, seed=0)


def _add(r, reward, done=False, truncated=False, tag=0.0):
    return r.add_step([tag, 0.0], [0.0], reward, [tag + 1.0, 0.0], done, truncated)


def test_table6_hyperparameters():
    m = _method()
    assert (DFLFResidualSAC.LR, DFLFResidualSAC.GAMMA, DFLFResidualSAC.TD_STEPS) == (0.003, 0.96, 3)
    assert (DFLFResidualSAC.BUFFER, DFLFResidualSAC.BATCH, DFLFResidualSAC.HIDDEN) == (1_000_000, 256, (256, 256))
    assert (m.REWARD_LAMBDA, m.PENALTY, m.HDRA_N) == (10.0, 10.0, 10)
    assert m.sac.target_entropy == -2.0


def test_residual_ranges_map_to_fractions_of_each_axis():
    m = _method()
    assert m.axes == [0, 2]
    assert m.low == pytest.approx([-0.05, -0.15 / 0.42])
    assert m.high == pytest.approx([0.20, 0.15 / 0.42])
    d = m.diagnostics()
    assert d["axes"] == ["vx", "wz"]
    assert d["physical_low"] == pytest.approx([-0.075, -0.15 / 0.42 * 1.5])
    assert d["physical_high"] == pytest.approx([0.30, 0.15 / 0.42 * 1.5])


def test_two_axis_env_has_no_lacking_axis():
    m = _method(spec=ROVER)
    assert m.axes == [0, 1]
    assert _tick(m, a_prior=np.array([0.3, -0.2])).shape == (2,)


def test_residual_adds_scaled_output_to_prior_and_passes_lateral_through():
    m = _method()
    prior = np.array([0.4, 0.07, -0.1])
    u = m._compose(np.array([1.0, -1.0]), prior)
    assert u == pytest.approx([0.4 + 0.20, 0.07, -0.1 - 0.15 / 0.42])
    u = m._compose(np.array([-1.0, 1.0]), prior)
    assert u == pytest.approx([0.4 - 0.05, 0.07, -0.1 + 0.15 / 0.42])


def test_residual_output_is_clipped_to_action_range():
    m = _method()
    assert m._compose(np.array([1.0, 1.0]), np.array([1.0, 0.0, 1.0])) == pytest.approx([1.0, 0.0, 1.0])


def test_e2e_ignores_prior_and_zeroes_lateral():
    m = _method(_SmallE2E)
    a = np.array([0.3, -0.4])
    assert m._compose(a, np.array([0.9, 0.9, 0.9])) == pytest.approx(m._compose(a, np.zeros(3)))
    assert m._compose(a, np.array([0.9, 0.9, 0.9]))[1] == 0.0
    assert m.authority() == 1.0


def test_e2e_range_full_steering_and_speed_floor_to_cap():
    m = _method(_SmallE2E)
    assert m._compose(np.array([-1.0, -1.0]), np.zeros(3)) == pytest.approx([0.05, 0.0, -1.0])
    assert m._compose(np.array([1.0, 1.0]), np.zeros(3)) == pytest.approx([0.10, 0.0, 1.0])


def _lap(crashed=0):
    return {"crashed": crashed, "completed": 1 - crashed}


def test_e2e_curriculum_needs_three_consecutive_clean_laps():
    m = _method(_SmallE2E)
    m.end_lap(_lap())
    m.end_lap(_lap())
    m.end_lap(_lap(crashed=1))
    m.end_lap(_lap())
    m.end_lap(_lap())
    assert m.alpha_cap == 1.0
    m.end_lap(_lap())
    assert m.alpha_cap == 1.5
    assert m.high[0] == pytest.approx(0.15)
    assert m.low[0] == pytest.approx(0.05)
    assert m.clean_laps == 0


def test_e2e_curriculum_caps_at_seven_and_counts_step_cap_laps_as_clean():
    m = _method(_SmallE2E)
    timed_out = {"crashed": 0, "completed": 0}
    for _ in range(3 * 20):
        m.end_lap(timed_out)
    assert m.alpha_cap == 7.0
    assert m.high[0] == pytest.approx(0.7)


def test_residual_has_no_curriculum():
    m = _method()
    high = m.high.copy()
    for _ in range(9):
        m.end_lap(_lap())
    assert m.high == pytest.approx(high)


def test_observation_appends_base_command_only_in_residual_mode():
    res, e2e = _method(), _method(_SmallE2E)
    assert res.obs_dim == SPOT.obs_dim + 4
    assert e2e.obs_dim == SPOT.obs_dim + 2
    obs = np.full(SPOT.obs_dim, 7.0)
    x = res._features(obs, np.array([0.5, 0.6, 0.7]), np.array([0.1, 0.2]))
    assert x[SPOT.obs_dim :] == pytest.approx([0.5, 0.7, 0.1, 0.2])
    x = e2e._features(obs, np.array([0.5, 0.6, 0.7]), np.array([0.1, 0.2]))
    assert x[SPOT.obs_dim :] == pytest.approx([0.1, 0.2])


def test_next_features_carry_this_tick_rl_output():
    m = _method()
    _tick(m, s_frac=0.1)
    assert m._pending["x_next"][-2:] == pytest.approx(m._last_a.astype(np.float32))
    assert m._prev_rl == pytest.approx(m._last_a)


def test_progress_reward_is_lambda_ds_and_ignores_env_reward():
    m = _method()
    _tick(m, s_frac=0.10)
    assert m.replay.size == 0
    _tick(m, s_frac=0.13)
    assert m.replay.reward[0] == pytest.approx(10.0 * 0.03 * 17.0)


def test_lap_end_reuses_previous_ds_and_terminal_step_gets_penalty_only():
    m = _method()
    _tick(m, s_frac=0.10)
    _tick(m, s_frac=0.13)
    _tick(m, s_frac=0.15, truncated=True)
    assert m.replay.size == 3
    assert m.replay.reward[1] == pytest.approx(10.0 * 0.02 * 17.0)
    assert m.replay.reward[2] == pytest.approx(10.0 * 0.02 * 17.0)
    assert m._pending is None
    _tick(m, s_frac=0.0, done=True)
    assert m.replay.reward[3] == pytest.approx(-10.0)
    assert m.replay.discount[3] == 0.0


def test_hdra_matches_eq1():
    r = _replay()
    old = np.arange(1.0, 13.0)
    for v in old:
        _add(r, v)
    i = _add(r, 0.0, done=True)
    assert r.apply_hdra(i, 10, 10.0) == 10
    for j in range(10):
        expected = 0.0 if j == 0 else old[-j]
        assert r.reward[i - j] == pytest.approx(expected - (10 - j) / 10 * 10.0)
    assert r.reward[i - 10] == old[-10]


def test_hdra_gate_requires_stored_zero_reward():
    r = _replay()
    _add(r, 2.0)
    i = _add(r, 1.0, done=True)
    assert r.apply_hdra(i, 10, 10.0) == 0
    assert r.reward[i] == 1.0


def test_hdra_stops_at_previous_lap_boundary_and_buffer_start():
    r = _replay()
    _add(r, 5.0, truncated=True)
    _add(r, 3.0)
    i = _add(r, 0.0, done=True)
    assert r.apply_hdra(i, 10, 10.0) == 2
    assert r.reward[0] == 5.0
    fresh = _replay()
    _add(fresh, 4.0)
    assert fresh.apply_hdra(_add(fresh, 0.0, done=True), 10, 10.0) == 2


def test_hdra_wraps_around_ring():
    r = _replay(capacity=4)
    for v in (1.0, 2.0, 3.0, 4.0, 5.0):
        _add(r, v)
    i = _add(r, 0.0, done=True)
    assert i == 1
    assert r.apply_hdra(i, 10, 10.0) == 4
    assert r.reward[0] == pytest.approx(5.0 - 9.0)
    assert r.reward[3] == pytest.approx(4.0 - 8.0)
    assert r.reward[2] == pytest.approx(3.0 - 7.0)


def _one(r, idx):
    r.rng = _FixedRng(idx)
    return r.sample(1)


class _FixedRng:
    def __init__(self, idx):
        self.idx = idx

    def integers(self, low, high, size):
        return np.full(size, self.idx)


def test_three_step_return_and_bootstrap_state():
    r = _replay()
    for k, v in enumerate((1.0, 2.0, 4.0, 8.0, 16.0)):
        _add(r, v, tag=float(k))
    b = _one(r, 0)
    assert b["reward"][0] == pytest.approx(1.0 + GAMMA * 2.0 + GAMMA ** 2 * 4.0)
    assert b["discount"][0] == pytest.approx(GAMMA ** 3)
    assert b["next_obs"][0, 0] == 3.0
    assert b["obs"][0, 0] == 0.0


def test_three_step_stops_at_terminal_without_bootstrap():
    r = _replay()
    _add(r, 1.0)
    _add(r, 2.0, done=True)
    _add(r, 100.0)
    _add(r, 100.0)
    b = _one(r, 0)
    assert b["reward"][0] == pytest.approx(1.0 + GAMMA * 2.0)
    assert b["discount"][0] == 0.0


def test_three_step_stops_at_lap_end_and_bootstraps():
    r = _replay()
    _add(r, 1.0, tag=0.0)
    _add(r, 2.0, truncated=True, tag=1.0)
    _add(r, 100.0, tag=2.0)
    _add(r, 100.0, tag=3.0)
    b = _one(r, 0)
    assert b["reward"][0] == pytest.approx(1.0 + GAMMA * 2.0)
    assert b["discount"][0] == pytest.approx(GAMMA ** 2)
    assert b["next_obs"][0, 0] == 2.0


def test_three_step_stops_at_write_pointer():
    r = _replay()
    _add(r, 1.0, tag=0.0)
    _add(r, 2.0, tag=1.0)
    b = _one(r, 1)
    assert b["reward"][0] == pytest.approx(2.0)
    assert b["discount"][0] == pytest.approx(GAMMA)
    assert b["next_obs"][0, 0] == 2.0


def test_three_step_does_not_cross_write_pointer_after_wrap():
    r = _replay(capacity=4)
    for k, v in enumerate((1.0, 2.0, 3.0, 4.0, 5.0)):
        _add(r, v, tag=float(k))
    b = _one(r, 0)  # Slot 0 is the newest; slot 1 holds the oldest, unrelated, transition.
    assert b["reward"][0] == pytest.approx(5.0)
    assert b["discount"][0] == pytest.approx(GAMMA)


def test_hdra_edits_reach_sampled_returns():
    r = _replay()
    _add(r, 1.0)
    _add(r, 1.0)
    i = _add(r, 0.0, done=True)
    r.apply_hdra(i, 10, 10.0)
    b = _one(r, 0)
    expected = (1.0 - 8.0) + GAMMA * (1.0 - 9.0) + GAMMA ** 2 * (-10.0)
    assert b["reward"][0] == pytest.approx(expected)


def test_terminal_tick_applies_hdra_through_observe():
    m = _method()
    for s in (0.1, 0.2, 0.3):
        _tick(m, s_frac=s)
    _tick(m, s_frac=0.4, done=True)
    assert m.hdra_events == 1
    ds = 10.0 * 0.1 * 17.0
    assert m.replay.reward[3] == pytest.approx(-10.0)
    assert m.replay.reward[2] == pytest.approx(ds - 9.0)
    assert m.replay.reward[1] == pytest.approx(ds - 8.0)
    assert m.replay.reward[0] == pytest.approx(ds - 7.0)


def test_learner_runs_at_32hz_of_simulated_time_after_first_batch():
    m = _method()
    m.BATCH = 8
    m.HIDDEN = (8, 8)
    m.begin_run(SPOT, 0)
    for _ in range(99):
        _tick(m, s_frac=0.5)
    assert m.sac.grad_steps == 0
    for _ in range(100):
        _tick(m, s_frac=0.5)
    assert m.updates_per_tick == pytest.approx(1.6)
    assert m.sac.grad_steps == 160


def test_behavior_weights_copied_every_control_hz_ticks():
    m = _method()
    m.BATCH = 8
    m.HIDDEN = (8, 8)
    m.begin_run(SPOT, 0)
    for _ in range(100):
        _tick(m, s_frac=0.5)
    assert m.syncs == 5 and m.sac.grad_steps == 1
    assert np.array_equal(m.behavior.params["W1"], m.sac.actor.params["W1"])
    w = m.behavior.params["W1"].copy()
    for _ in range(19):
        _tick(m, s_frac=0.5)
    assert np.array_equal(m.behavior.params["W1"], w)
    assert not np.array_equal(m.sac.actor.params["W1"], w)
    _tick(m, s_frac=0.5)  # Tick 120.
    assert m.syncs == 6
    assert np.array_equal(m.behavior.params["W1"], m.sac.actor.params["W1"])


def test_warmup_is_uniform_and_stops_at_learning_starts():
    m = _method(_SmallE2E)
    draws = []
    for _ in range(100):
        _tick(m, s_frac=0.5)
        draws.append(m._last_a.copy())
    draws = np.array(draws)
    assert np.all(np.abs(draws) <= 1.0)
    assert abs(draws.mean()) < 0.2
    assert draws.std() == pytest.approx(1.0 / np.sqrt(3.0), abs=0.1)
    state = m.rng.bit_generator.state
    _tick(m, s_frac=0.5)
    assert m.rng.bit_generator.state == state


def test_acting_uses_behavior_weights_not_learner():
    m = _method()
    m.LEARNING_STARTS = 0
    obs = np.zeros(SPOT.obs_dim)
    m.sac.actor.params["b3"][:] += 50.0
    u = m.act(obs, np.zeros(3), {"s_frac": 0.0})
    assert not np.allclose(m._last_a, 1.0, atol=1e-3)
    m.behavior.copy_from(m.sac.actor)
    u = m.act(obs, np.zeros(3), {"s_frac": 0.0})
    assert np.allclose(m._last_a, 1.0, atol=1e-3)
    assert u[0] == pytest.approx(0.20, abs=1e-3)


@pytest.mark.parametrize("cls", [_Small, _SmallE2E])
def test_eval_is_deterministic_and_stateless(cls):
    m = _method(cls)
    m.BATCH = 8
    m.HIDDEN = (8, 8)
    m.begin_run(SPOT, 0)
    for _ in range(120):
        _tick(m, s_frac=0.5)
    m.set_training(False)
    obs = np.linspace(-1.0, 1.0, SPOT.obs_dim)
    prior = np.array([0.4, 0.0, -0.2])
    state = (m.rng.bit_generator.state, m.sac.rng.bit_generator.state)
    size, steps, env_steps = m.replay.size, m.sac.grad_steps, m.env_steps
    a1 = m.act(obs, prior, {"s_frac": 0.2})
    m._prev_rl = np.zeros_like(m._prev_rl)
    a2 = m.act(obs, prior, {"s_frac": 0.7})
    assert np.array_equal(a1, a2)
    assert np.all(np.abs(a1) <= 1.0)
    assert (m.rng.bit_generator.state, m.sac.rng.bit_generator.state) == state
    assert (m.replay.size, m.sac.grad_steps, m.env_steps) == (size, steps, env_steps)


def test_eval_uses_latest_learner_weights():
    m = _method()
    m.sac.actor.params["b3"][:] += 50.0
    m.set_training(False)
    m.act(np.zeros(SPOT.obs_dim), np.zeros(3), {"s_frac": 0.0})
    assert np.allclose(m._prev_rl, 1.0, atol=1e-3)


def test_context_is_zero():
    assert _method().context() == 0.0
    assert _method(_SmallE2E).context() == 0.0


@pytest.mark.parametrize("key", ["dflf", "dflf_e2e"])
def test_runs_through_harness_and_registry(key):
    m = make_method(key)
    m.BUFFER = 5000
    r = run_method(SpotSimEnv(), m, seed=1, total_laps=1, eval_at_laps=(1,), eval_laps=1)
    assert r["method"] == key
    assert len(r["evals"]["1"]) == 1
    assert r["diagnostics"]["env_steps"] == r["laps"][0]["steps"]
