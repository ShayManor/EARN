"""Paper-specified mechanics of JSRL (Uchendu et al., 2023) with QT-Opt (Kalashnikov et al., 2018)."""
import numpy as np
import pytest

from rl_sim2real.online.base import EnvSpec, Transition
from rl_sim2real.online.envs import SpotSimEnv
from rl_sim2real.online.harness import run_method
from rl_sim2real.online.methods import make_method
from rl_sim2real.online.methods.jsrl import JSRL


def _spec(act_dim=2, nominal=200):
    return EnvSpec(
        obs_dim=5,
        act_dim=act_dim,
        control_hz=20.0,
        lap_length_m=10.0,
        action_names=tuple(f"a{i}" for i in range(act_dim)),
        action_scale=(1.0,) * act_dim,
        nominal_steps_per_lap=nominal,
    )


def _method(act_dim=2, seed=0, **kw):
    kw.setdefault("hidden_dims", (16, 16))
    m = JSRL(**kw)
    m.begin_run(_spec(act_dim), seed)
    return m


def _info(step=0, s_frac=0.0):
    return {"step_in_lap": step, "s_frac": s_frac, "lap_idx": 1, "training": True}


def _summary(ret, lap=1, completed=1, steps=100):
    return {"return": ret, "lap": lap, "completed": completed, "steps": steps}


def _transition(m, reward=1.0, done=False, truncated=False):
    d = m.spec.act_dim
    o = np.ones(m.spec.obs_dim)
    return Transition(o, np.zeros(d), np.zeros(d), reward, o, np.zeros(d), done, truncated)


def _batch(m, n=8, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(size=(n, m.spec.obs_dim)).astype(np.float32),
        "action": np.tanh(rng.normal(size=(n, m.spec.act_dim))).astype(np.float32),
        "reward": rng.normal(size=n).astype(np.float32),
        "next_obs": rng.normal(size=(n, m.spec.obs_dim)).astype(np.float32),
        "discount": np.full(n, 0.9, np.float32),
    }


def test_guide_step_sequence_matches_appendix():
    m = _method(h1_steps=100)
    assert [m.stage_h(i) for i in range(1, 11)] == [90, 80, 70, 60, 50, 40, 30, 20, 10, 0]
    assert m.h == 90


def test_switch_is_plain_and_indexed_by_time_step():
    m = _method(h1_steps=100)
    sentinel = np.array([0.5, -0.5])
    m._exploration_action = lambda obs: sentinel
    a_prior = np.array([0.1, 0.2])
    obs = np.zeros(5)
    # Paper steps 1..h are step_in_lap 0..h-1.
    assert np.array_equal(m.act(obs, a_prior, _info(step=89)), a_prior)
    assert m.authority() == 0.0
    assert np.array_equal(m.act(obs, a_prior, _info(step=90)), sentinel)
    assert m.authority() == 1.0


def test_guide_steps_consume_no_randomness():
    m = _method(h1_steps=100)
    state = m.rng.bit_generator.state
    m.act(np.zeros(5), np.zeros(2), _info(step=0))
    assert m.rng.bit_generator.state == state


def test_final_stage_is_all_exploration():
    m = _method(h1_steps=100)
    m.stage, m.h = 10, 0
    m._exploration_action = lambda obs: np.array([0.5, -0.5])
    m.act(np.zeros(5), np.zeros(2), _info(step=0))
    assert m.authority() == 1.0


def test_s_frac_option_is_not_default():
    assert JSRL().switch_on == "step"
    m = _method(h1_steps=100, switch_on="s_frac")
    m._exploration_action = lambda obs: np.array([0.5, -0.5])
    m.act(np.zeros(5), np.zeros(2), _info(step=999, s_frac=0.89))
    assert m.authority() == 0.0
    m.act(np.zeros(5), np.zeros(2), _info(step=0, s_frac=0.91))
    assert m.authority() == 1.0
    with pytest.raises(ValueError):
        JSRL(switch_on="other")


def test_opening_lap_is_guide_only_and_measures_h1():
    m = _method()
    assert m.h1 is None and m.stage == 0
    m._exploration_action = lambda obs: pytest.fail("exploration acted on the opening lap")
    m.act(np.zeros(5), np.zeros(2), _info(step=10_000))
    m.end_lap(_summary(50.0, steps=120))
    assert m.h1 == 120 and m.stage == 1 and m.h == 108
    assert m.best_ma == 50.0


def test_failed_opening_lap_falls_back_to_nominal_without_seed():
    m = _method()
    m.end_lap(_summary(-25.0, completed=0, steps=7))
    assert m.h1 == 200 and m.h == 180
    assert m.best_ma is None


def test_gate_tolerance_and_moving_average():
    m = _method(h1_steps=100)
    m.best_ma = 100.0
    assert not m.gate(95.0)  # window not full
    assert not m.gate(95.0)
    assert m.gate(95.0)  # exactly at 5% tolerance
    m = _method(h1_steps=100)
    m.best_ma = 100.0
    for r in (94.0, 94.0):
        m.gate(r)
    assert not m.gate(94.0)
    assert m.gate(103.0)  # window is the last three: mean 97


def test_gate_uses_absolute_value_for_negative_returns():
    m = _method(h1_steps=100, ma_horizon=1)
    m.best_ma = -100.0
    assert m.gate(-105.0)
    m.best_ma = -100.0
    assert not m.gate(-106.0)


def test_gate_with_no_previous_best_only_records():
    m = _method(h1_steps=100, ma_horizon=1)
    assert not m.gate(10.0)
    assert m.best_ma == 10.0
    assert m.gate(10.0)


def test_best_tracks_the_highest_moving_average():
    m = _method(h1_steps=100, ma_horizon=1)
    m.best_ma = 10.0
    assert m.gate(100.0)
    assert m.best_ma == 100.0
    assert not m.gate(90.0)
    assert m.best_ma == 100.0


def test_h_shrinks_only_on_pass_and_window_resets():
    m = _method(h1_steps=100)
    m.best_ma = 100.0
    for lap in range(1, 8):
        m.end_lap(_summary(50.0, lap=lap))
        assert m.stage == 1 and m.h == 90
    m = _method(h1_steps=100)
    m.best_ma = 100.0
    m.end_lap(_summary(100.0, lap=1))
    m.end_lap(_summary(100.0, lap=2))
    assert m.h == 90
    m.end_lap(_summary(100.0, lap=3))
    assert m.h == 80 and m.window == [] and m.advance_laps == [3]
    # A stage needs its own full window before it can pass.
    m.end_lap(_summary(100.0, lap=4))
    m.end_lap(_summary(100.0, lap=5))
    assert m.h == 80
    m.end_lap(_summary(100.0, lap=6))
    assert m.h == 70


def test_curriculum_stops_at_zero():
    m = _method(h1_steps=100, ma_horizon=1)
    m.best_ma = 1.0
    for lap in range(1, 30):
        m.end_lap(_summary(1.0, lap=lap))
    assert m.stage == 10 and m.h == 0


def test_replay_keeps_guide_steps_and_masks_only_termination():
    m = _method(h1_steps=100)
    m.observe(_transition(m))
    m.observe(_transition(m, truncated=True))
    m.observe(_transition(m, done=True))
    assert m.replay.size == 3
    assert np.allclose(m.replay.discount[:3], [0.9, 0.9, 0.0])


def test_training_runs_after_rollout_at_update_to_data_ratio():
    m = _method(h1_steps=100, utd=2)
    for _ in range(40):
        m.observe(_transition(m))
    assert m.grad_steps == 0
    m.end_lap(_summary(1.0, steps=40))
    assert m.grad_steps == 80
    m.observe(_transition(m))
    m.end_lap(_summary(1.0, steps=1))
    assert m.grad_steps == 82


def test_no_training_before_a_full_batch():
    m = _method(h1_steps=100)
    for _ in range(m.BATCH - 1):
        m.observe(_transition(m))
    m.end_lap(_summary(1.0))
    assert m.grad_steps == 0


def test_bellman_target_is_clipped_double_q_at_targ1_argmax():
    m = _method()
    m.targ2.params["b3"][:] += 3.0  # distinguish the two targets
    batch = _batch(m)
    state = m.rng.bit_generator.state
    y = m.bellman_target(batch)
    m.rng.bit_generator.state = state
    next_a = m._cem(m.targ1, batch["next_obs"], m._cem_noise(8)).astype(np.float32)
    x = np.concatenate([batch["next_obs"], next_a], axis=-1)
    v1, v2 = m.targ1.forward(x), m.targ2.forward(x)
    expected = batch["reward"].reshape(-1, 1) + 0.9 * np.minimum(v1, v2)
    assert np.allclose(y, expected)
    assert np.any(v1 != v2)  # the min is not vacuous


def test_bellman_target_terminal_is_reward_only():
    m = _method()
    batch = _batch(m)
    batch["discount"][:] = 0.0
    assert np.allclose(m.bellman_target(batch), batch["reward"].reshape(-1, 1))


class _QuadraticQ:
    """Q(s, a) = -||a - target||^2, recording call sizes."""

    def __init__(self, target, obs_dim):
        self.target, self.obs_dim, self.sizes = np.asarray(target), obs_dim, []

    def forward(self, x, return_cache=False):
        self.sizes.append(x.shape[0])
        return -np.sum((x[:, self.obs_dim :] - self.target) ** 2, axis=-1, keepdims=True)


def test_cem_uses_paper_sample_counts_and_finds_the_maximum():
    m = _method(act_dim=3)
    target = np.array([0.4, -0.3, 0.2])
    net = _QuadraticQ(target, 5)
    a = m._cem(net, np.zeros((4, 5), np.float32), m._cem_noise(4))
    assert net.sizes == [4 * 64, 4 * 64]
    assert a.shape == (4, 3)
    assert np.max(np.abs(a - target)) < 0.25
    assert m.CEM_N == 64 and m.CEM_M == 6 and m.CEM_ITERS == 2


def test_epsilon_greedy_rate_and_bounds():
    m = _method()
    calls = {"n": 0}
    real = m._cem

    def counted(net, obs, eps):
        calls["n"] += 1
        return real(net, obs, eps)

    m._cem = counted
    total = 2000
    actions = [m._exploration_action(np.zeros(5)) for _ in range(total)]
    assert abs(1.0 - calls["n"] / total - 0.2) < 0.03
    assert np.max(np.abs(actions)) <= 1.0


def test_acting_network_is_the_polyak_target():
    m = _method()
    seen = []
    real = m._cem
    m._cem = lambda net, obs, eps: (seen.append(net), real(net, obs, eps))[1]
    m.EPSILON = 0.0
    m._exploration_action(np.zeros(5))
    assert seen[0] is m.targ1


def test_critic_gradient_matches_finite_difference():
    m = _method()
    batch = _batch(m, n=32)
    y = m.bellman_target(batch)

    def loss():
        x = np.concatenate([batch["obs"], batch["action"]], axis=-1)
        return float(np.mean((m.q.forward(x).astype(np.float64) - y) ** 2))

    _, grads = m.bellman_grads(batch, y)
    rng = np.random.default_rng(0)
    eps = 3e-3  # small enough that few ReLU kinks fall inside the stencil
    for key in ("W1", "W2", "W3"):
        p = m.q.params[key]
        analytic, numeric = [], []
        for i in rng.choice(p.size, size=min(p.size, 30), replace=False):
            idx = np.unravel_index(i, p.shape)
            old = float(p[idx])
            p[idx] = old + eps
            hi = loss()
            p[idx] = old - eps
            lo = loss()
            p[idx] = old
            analytic.append(float(grads[key][idx]))
            numeric.append((hi - lo) / (2 * eps))
        analytic, numeric = np.array(analytic), np.array(numeric)
        assert np.corrcoef(analytic, numeric)[0, 1] > 0.99, key
        assert abs(analytic @ numeric / (analytic @ analytic) - 1.0) < 0.05, key


def test_sgd_momentum_and_l2_formula():
    m = _method()
    w0 = m.q.params["W1"].copy()
    b0 = m.q.params["b1"].copy()
    g = {k: np.ones_like(v) for k, v in m.q.params.items()}
    m._sgd_step(g)
    v1 = 1.0 + 7e-5 * w0
    assert np.allclose(m.q.params["W1"], w0 - 1e-4 * v1)
    assert np.allclose(m.q.params["b1"], b0 - 1e-4)  # no L2 on non-weights
    w1 = m.q.params["W1"].copy()
    m._sgd_step(g)
    v2 = 0.9 * v1 + 1.0 + 7e-5 * w1
    assert np.allclose(m.q.params["W1"], w1 - 1e-4 * v2, atol=1e-6)


def test_polyak_constant():
    m = _method()
    t0 = m.targ1.params["W1"].copy()
    m.q.params["W1"] += 1.0
    q = m.q.params["W1"].copy()
    m.grad_steps = 1
    m._update_targets()
    assert np.allclose(m.targ1.params["W1"], 0.9999 * t0 + 1e-4 * q)


def test_second_target_lags_by_6000_on_average():
    m = _method()
    snapshots = {}
    # Encode the gradient step in a parameter so the lag can be read back.
    for step in range(1, 16001):
        m.grad_steps = step
        m.targ1.params["b3"][:] = float(step)
        m.q.params["b3"][:] = float(step)
        m._update_targets()
        if step > 8000:
            snapshots[step] = step - float(m.targ2.params["b3"][0])
    lags = np.array(list(snapshots.values()))
    assert lags.min() >= 3999 and lags.max() <= 8001
    assert abs(lags.mean() - 6000) < 10


def test_frozen_evaluation_is_deterministic_with_no_updates():
    m = _method(h1_steps=100)
    m.stage, m.h = 10, 0
    m.set_training(False)
    obs = np.linspace(-1, 1, 5)
    state = m.rng.bit_generator.state
    a = m.act(obs, np.zeros(2), _info())
    b = m.act(obs, np.zeros(2), _info())
    assert np.array_equal(a, b)
    assert m.rng.bit_generator.state == state
    assert m.grad_steps == 0 and m.replay.size == 0
    assert np.max(np.abs(a)) <= 1.0


def test_frozen_evaluation_keeps_the_combined_policy():
    m = _method(h1_steps=100)
    m.set_training(False)
    a_prior = np.array([0.1, 0.2])
    assert np.array_equal(m.act(np.zeros(5), a_prior, _info(step=89)), a_prior)
    m.act(np.zeros(5), a_prior, _info(step=90))
    assert m.authority() == 1.0


@pytest.mark.parametrize("act_dim", [2, 3])
def test_action_shape_follows_spec(act_dim):
    m = _method(act_dim=act_dim, h1_steps=100)
    m.stage, m.h = 10, 0
    assert m.act(np.zeros(5), np.zeros(act_dim), _info()).shape == (act_dim,)


def test_registered_and_runs_in_harness():
    m = make_method("jsrl", hidden_dims=(16, 16), utd=1)
    assert isinstance(m, JSRL)
    r = run_method(SpotSimEnv(), m, seed=1, total_laps=2, eval_at_laps=(2,), eval_laps=1)
    assert len(r["laps"]) == 2 and r["laps"][0]["label"] == "guide"
    assert r["laps"][0]["mean_authority"] == 0.0
    assert r["diagnostics"]["h1"] == r["laps"][0]["steps"]
