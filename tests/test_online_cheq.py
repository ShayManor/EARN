"""Paper-specified mechanics of CHEQ (Cramer et al., RLC 2024). Checks formulas and gating, not performance."""
import numpy as np
import pytest

from rl_sim2real.online.base import EnvSpec, Transition
from rl_sim2real.online.envs import SpotSimEnv
from rl_sim2real.online.harness import run_method
from rl_sim2real.online.methods import make_method
from rl_sim2real.online.methods.cheq import CHEQ, MaskedReplay, MaskedSACCore, weight_from_uncertainty

OBS_DIM, ACT_DIM = 6, 3
SPEC = EnvSpec(
    obs_dim=OBS_DIM,
    act_dim=ACT_DIM,
    control_hz=20.0,
    lap_length_m=17.0,
    action_names=("vx", "vy", "wz"),
    action_scale=(1.5, 0.5, 1.5),
    nominal_steps_per_lap=100,
)


def _method(seed=0, **kw):
    kw = {"utd": 2, "batch_size": 8, "replay_size": 200, "random_steps": 5, "adapt_start": 10, "hidden_dims": (16, 16), **kw}
    m = CHEQ(**kw)
    m.begin_run(SPEC, seed)
    return m


def _obs(m, seed=0):
    o = np.random.default_rng(seed).normal(size=OBS_DIM)
    o[-1] = m.context()
    return o


def _tick(m, seed=0, reward=1.0, done=False):
    """One act/observe cycle in harness order. Returns what `act` received and returned."""
    obs = _obs(m, seed)
    a_prior = np.array([0.5, 0.0, -0.3])
    a_mix = m.act(obs, a_prior, {"s_frac": 0.0, "step_in_lap": 0, "lap_idx": 1, "training": True})
    next_obs = _obs(m, seed + 1)
    if m.training:
        m.observe(
            Transition(
                obs=obs,
                action=np.clip(a_mix, -1, 1),
                a_prior=a_prior,
                reward=reward,
                next_obs=next_obs,
                next_a_prior=a_prior,
                done=done,
                truncated=False,
            )
        )
    return obs, a_prior, a_mix, next_obs


def test_defaults_match_appendix_a1_and_table_1():
    m = make_method("cheq")
    assert isinstance(m, CHEQ)
    assert (m.utd, m.batch_size, m.replay_size) == (20, 256, int(1e6))
    assert (m.random_steps, m.adapt_start) == (1000, 5000)
    assert (CHEQ.NUM_CRITICS, CHEQ.TARGET_SUBSET, CHEQ.MASK_RATE) == (5, 2, 0.8)
    assert (CHEQ.LAM_MIN, CHEQ.LAM_MAX, CHEQ.LAM_WARMUP_MAX) == (0.2, 1.0, 0.3)
    assert (CHEQ.U_MIN, CHEQ.U_MAX) == (0.03, 0.15)
    assert (CHEQ.GAMMA, CHEQ.TAU, CHEQ.LR) == (0.99, 0.005, 3e-4)
    core = _method().core
    assert core.num_critics == 5 and core.target_subset == 2 and core.actor_mean_q
    assert core.target_entropy == -ACT_DIM


@pytest.mark.parametrize(
    "u, lam",
    [(0.0, 1.0), (0.029, 1.0), (0.03, 1.0), (0.09, 0.6), (0.15, 0.2), (0.151, 0.2), (5.0, 0.2)],
)
def test_eq5_piecewise_linear_map(u, lam):
    assert weight_from_uncertainty(u, 0.2, 1.0, 0.03, 0.15) == pytest.approx(lam)


def test_eq4_is_population_std_of_online_critics():
    m = _method()
    obs, a = _obs(m), np.array([0.1, -0.2, 0.3])
    q = np.array([c.forward(np.concatenate([obs, a]).astype(np.float32)[None], return_cache=False).item() for c in m.core.critics])
    assert m.uncertainty(obs, a) == pytest.approx(float(np.std(q, ddof=0)), rel=1e-5)


def test_eq2_blend_and_weight_timing_in_adaptive_phase():
    m = _method(random_steps=0, adapt_start=0)
    lam_t = m.context()
    assert lam_t == CHEQ.LAM_MIN  # Alg. 2: lambda_0 = lambda_min
    obs, a_prior, a_mix, _ = _tick(m)
    a_rl = m._a_rl
    assert np.allclose(a_mix, (1 - lam_t) * a_prior + lam_t * a_rl)
    assert m.authority() == lam_t
    # lambda_{t+1} = Lambda(u(s_t, a^RL_t, lambda_t)). `_tick` trained after acting, so u is from before it.
    m2 = _method(random_steps=0, adapt_start=0)
    obs2 = _obs(m2)
    a2 = m2.act(obs2, a_prior, {})
    u = m2.uncertainty(obs2, m2._a_rl)
    assert m2.context() == pytest.approx(weight_from_uncertainty(u, 0.2, 1.0, 0.03, 0.15))
    assert m2.authority() == 0.2 and np.all(np.abs(a2) <= 1.0)


def test_replay_stores_rl_action_and_lambda_t_in_next_obs():
    m = _method(random_steps=100, adapt_start=100)
    m._lam = 0.27
    obs, _, a_mix, next_obs = _tick(m, reward=2.5)
    assert not np.allclose(a_mix, m._a_rl)
    assert np.allclose(m.replay.action[0], m._a_rl, atol=1e-6)  # a^RL, not the mixed action
    assert m.replay.reward[0] == 2.5
    assert m.replay.obs[0, -1] == pytest.approx(0.27)
    # Alg. 2: the target evaluates s' with the stored lambda_t, whatever next_obs carried.
    assert next_obs[-1] != pytest.approx(0.27)
    assert m.replay.next_obs[0, -1] == pytest.approx(0.27)
    assert np.allclose(m.replay.next_obs[0, :-1], next_obs[:-1], atol=1e-6)


def test_discount_zero_only_on_termination():
    m = _method(random_steps=100, adapt_start=100)
    _tick(m, done=False)
    _tick(m, done=True)
    assert m.replay.discount[0] == pytest.approx(0.99) and m.replay.discount[1] == 0.0


def test_critic_input_is_state_context_and_rl_action():
    core = _method().core
    assert core.critics[0].in_dim == OBS_DIM + ACT_DIM
    assert core.actor.in_dim == OBS_DIM


def test_random_phase_uniform_actions_no_updates_then_updates_begin():
    m = _method(random_steps=30, adapt_start=40)
    weights_before = m.core.actor.params["W1"].copy()
    rl = []
    for i in range(30):
        _tick(m, seed=i)
        rl.append(m._a_rl.copy())
        assert m.core.grad_steps == 0
    assert np.array_equal(m.core.actor.params["W1"], weights_before)
    rl = np.array(rl)
    assert rl.min() < -0.5 and rl.max() > 0.5 and np.all(np.abs(rl) <= 1.0)
    _tick(m, seed=30)
    assert m.core.grad_steps == m.utd
    assert not np.array_equal(m.core.actor.params["W1"], weights_before)


def test_low_weight_phase_then_eq5_adaptation():
    m = _method(random_steps=3, adapt_start=12, utd=1)
    seen = []
    for i in range(11):  # lambda for step indices 1..11 comes from the low-weight draw
        _tick(m, seed=i)
        seen.append(m.context())
    assert all(0.2 <= x <= 0.3 for x in seen) and len(set(seen)) > 1
    obs = _obs(m, 99)
    m.act(obs, np.zeros(ACT_DIM), {})  # total_steps + 1 == adapt_start: Eq. 5 takes over
    u = m._u_log[-1]
    assert m.context() == pytest.approx(weight_from_uncertainty(u, 0.2, 1.0, 0.03, 0.15))


def test_utd_counts_critic_updates_per_step_and_one_actor_update():
    m = _method(random_steps=2, adapt_start=2, utd=5)
    actor_calls = []
    original = m.core.actor_step
    m.core.actor_step = lambda o: (actor_calls.append(o.shape[0]), original(o))[1]
    for i in range(3):
        _tick(m, seed=i)
    # total_steps 1, 2 are inside the random phase; only the third tick updates.
    assert m.core.grad_steps == 5 and actor_calls == [m.batch_size]


def test_masks_are_bernoulli_per_critic_at_rate_kappa():
    m = _method(random_steps=10_000, adapt_start=10_000, replay_size=3000)
    for i in range(2000):
        _tick(m, seed=i % 5)
    rates = m.replay.mask[:2000].mean(axis=0)
    assert rates.shape == (5,) and np.all(np.abs(rates - 0.8) < 0.05)
    assert len({tuple(r) for r in m.replay.mask[:2000]}) > 10


def _batch(n=16, seed=0, mask=None):
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(size=(n, OBS_DIM)).astype(np.float32),
        "action": np.tanh(rng.normal(size=(n, ACT_DIM))).astype(np.float32),
        "reward": rng.normal(size=n).astype(np.float32),
        "next_obs": rng.normal(size=(n, OBS_DIM)).astype(np.float32),
        "discount": np.full(n, 0.99, np.float32),
        "mask": (rng.random((n, 5)) < 0.8).astype(np.float32) if mask is None else mask,
    }


def _core():
    return MaskedSACCore(OBS_DIM, ACT_DIM, hidden_dims=(16, 16), num_critics=5, target_subset=2, actor_mean_q=True, seed=0)


def test_fully_masked_critic_gets_no_update():
    core = _core()
    mask = np.ones((16, 5), np.float32)
    mask[:, 2] = 0.0
    batch = _batch(mask=mask)
    before = [c.params["W2"].copy() for c in core.critics]
    core.critic_step(batch)
    assert np.array_equal(core.critics[2].params["W2"], before[2])
    assert not np.array_equal(core.critics[1].params["W2"], before[1])


def test_masked_critic_gradient_matches_finite_difference():
    core = _core()
    batch = _batch()
    state = core.rng.bit_generator.state
    y = core.td_target(batch)
    core.rng.bit_generator.state = state
    captured = {}
    for e, opt in enumerate(core.critic_opts):
        opt.step = lambda params, grads, e=e: captured.__setitem__(e, grads)
    core.critic_step(batch)

    x = np.concatenate([batch["obs"], batch["action"]], axis=-1)
    for e in (0, 3):
        net, m = core.critics[e], batch["mask"][:, e : e + 1]

        def loss():
            return float(np.mean(m.astype(np.float64) * (net.forward(x).astype(np.float64) - y) ** 2))

        p = net.params["W3"]
        for idx in [(0, 0), (3, 0), (7, 0)]:
            old, h = float(p[idx]), 1e-2
            p[idx] = old + h
            hi = loss()
            p[idx] = old - h
            lo = loss()
            p[idx] = old
            assert np.isclose(captured[e]["W3"][idx], (hi - lo) / (2 * h), rtol=0.05, atol=1e-3)


class _RecordingRng:
    """Delegates to a real generator and fixes which critics `choice` returns."""

    def __init__(self, rng):
        self.rng, self.calls = rng, []

    def __getattr__(self, name):
        return getattr(self.rng, name)

    def choice(self, *a, **k):
        self.calls.append((a, k))
        return np.array([1, 4])


def test_target_uses_two_of_five_critics_and_soft_min():
    core = _core()
    real = core.rng
    core.rng = _RecordingRng(real)
    batch = _batch()
    state = real.bit_generator.state
    y = core.td_target(batch)
    assert core.rng.calls[0][0][0] == 5 and core.rng.calls[0][1] == {"size": 2, "replace": False}

    core.rng = real
    real.bit_generator.state = state
    mu, ls, _ = core._dist(batch["next_obs"])
    a, logp, _ = core._sample(mu, ls)
    x = np.concatenate([batch["next_obs"], a], axis=-1)
    q = np.minimum(core.targets[1].forward(x), core.targets[4].forward(x))
    expected = batch["reward"].reshape(-1, 1) + 0.99 * (q - core.ent * logp)
    assert np.allclose(y, expected, atol=1e-4)


def test_actor_gradient_uses_mean_of_all_critics():
    core = _core()
    # Unsaturated tanh: float32 rounding near |a| = 1 swamps finite differences of the log-prob term.
    core.actor.params["W3"] *= 0.3
    obs = _batch()["obs"]
    state = core.rng.bit_generator.state

    def loss():
        core.rng.bit_generator.state = state
        mu, ls, _ = core._dist(obs)
        a, logp, _ = core._sample(mu, ls)
        q = np.mean(core.q_values(obs, a), axis=0)
        return float(np.mean(core.ent * logp.astype(np.float64) - q.astype(np.float64)))

    core.rng.bit_generator.state = state
    _, grads, _ = core.actor_loss_grad(obs)
    p = core.actor.params["W3"]
    for idx in [(0, 0), (5, 1), (9, 2)]:
        old, h = float(p[idx]), 1e-3
        p[idx] = old + h
        hi = loss()
        p[idx] = old - h
        lo = loss()
        p[idx] = old
        assert np.isclose(grads["W3"][idx], (hi - lo) / (2 * h), rtol=0.02, atol=1e-3)


def test_targets_follow_online_critics_slowly():
    core = _core()
    core.critics[0].params["W1"] += 1.0
    t0 = core.targets[0].params["W1"].copy()
    core.update_targets()
    tau = core.tau
    assert np.allclose(core.targets[0].params["W1"], (1 - tau) * t0 + tau * core.critics[0].params["W1"], atol=1e-5)


def test_evaluation_is_greedy_deterministic_no_updates_and_uses_eq5():
    m = _method(random_steps=100, adapt_start=100)  # training would still be in the low-weight phase
    m._lam = 0.25
    m.set_training(False)
    assert m.context() == CHEQ.LAM_MIN
    obs, a_prior = _obs(m), np.array([0.5, 0.0, -0.3])
    rng_state = m.rng.bit_generator.state
    core_rng_state = m.core.rng.bit_generator.state
    a1 = m.act(obs, a_prior, {})
    assert np.allclose(m._a_rl, np.tanh(m.core._dist(obs.astype(np.float32))[0]))
    u = m.uncertainty(obs, m._a_rl)
    assert m.context() == pytest.approx(weight_from_uncertainty(u, 0.2, 1.0, 0.03, 0.15))
    assert m.rng.bit_generator.state == rng_state and m.core.rng.bit_generator.state == core_rng_state
    m._lam = CHEQ.LAM_MIN
    assert np.array_equal(m.act(obs, a_prior, {}), a1)
    assert m.total_steps == 0 and m.core.grad_steps == 0
    m.set_training(True)
    assert m.context() == 0.25  # training weight restored
    m.set_training(True)
    assert m.context() == 0.25  # idempotent


def test_weight_resets_after_failed_lap_and_carries_across_completed_lap():
    m = _method()
    m._lam = 0.7
    m.end_lap({"completed": 1})
    m.begin_lap(2)
    assert m.context() == 0.7
    m.end_lap({"completed": 0})
    assert m.context() == CHEQ.LAM_MIN


def test_masked_replay_sample_keeps_mask_aligned_with_transition():
    r = MaskedReplay(10, 2, 1, 5, seed=0)
    for i in range(10):
        r.add_masked(np.full(2, i), np.array([i]), i, np.full(2, i), 0.99, np.full(5, i % 2))
    b = r.sample(32)
    assert np.array_equal(b["mask"][:, 0], b["reward"] % 2)


def test_runs_through_harness_on_spot_with_context_in_observation():
    m = CHEQ(utd=1, batch_size=8, replay_size=3000, random_steps=20, adapt_start=40, hidden_dims=(16, 16))
    r = run_method(SpotSimEnv(), m, seed=1, total_laps=1, eval_at_laps=(1,), eval_laps=1)
    assert r["method"] == "cheq" and r["evals"]["1"][0]["steps"] > 0
    assert r["diagnostics"]["env_steps"] == r["laps"][0]["steps"]
    assert 0.2 <= r["laps"][0]["mean_authority"] <= 1.0
    n = m.total_steps
    assert np.all(m.replay.obs[:n, -1] >= 0.2) and np.all(m.replay.obs[:n, -1] <= 1.0)
    assert np.array_equal(m.replay.obs[:n, -1], m.replay.next_obs[:n, -1])
