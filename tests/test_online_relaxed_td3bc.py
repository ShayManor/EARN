"""Mechanics of the Beeson & Montana (2022) online fine-tuning implementation. No performance checks."""
import numpy as np

from rl_sim2real.online.base import EnvSpec, Transition
from rl_sim2real.online.envs import SpotSimEnv
from rl_sim2real.online.harness import run_method
from rl_sim2real.online.methods import make_method
from rl_sim2real.online.methods.relaxed_td3bc import RelaxedTD3BC, TD3BCCore

SPEC = EnvSpec(
    obs_dim=5,
    act_dim=2,
    control_hz=20.0,
    lap_length_m=10.0,
    action_names=("v", "w"),
    action_scale=(1.0, 1.0),
    nominal_steps_per_lap=100,
)


class Small(RelaxedTD3BC):
    HIDDEN = (16, 16)
    BATCH = 8
    REPLAY_CAPACITY = 5000


def _transition(rng, done=False):
    return Transition(
        obs=rng.normal(size=5),
        action=np.tanh(rng.normal(size=2)),
        a_prior=np.tanh(rng.normal(size=2)),
        reward=float(rng.normal()),
        next_obs=rng.normal(size=5),
        next_a_prior=np.tanh(rng.normal(size=2)),
        done=done,
        truncated=False,
    )


def _online_method(n=1000, **kwargs):
    """Method past warmup, with offline training skipped unless `offline_steps_per_transition` is given."""
    kwargs.setdefault("offline_steps_per_transition", 0.0)
    m = Small(warmup_laps=1, **kwargs)
    m.begin_run(SPEC, 0)
    rng = np.random.default_rng(0)
    m.begin_lap(1)
    for _ in range(n):
        m.observe(_transition(rng))
    m.begin_lap(2)
    return m, rng


def _batch(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(size=(n, 5)),
        "action": np.tanh(rng.normal(size=(n, 2))),
        "reward": rng.normal(size=n),
        "next_obs": rng.normal(size=(n, 5)),
        "discount": np.full(n, 0.99),
    }


def _float64(net):
    net.params = {k: v.astype(np.float64) for k, v in net.params.items()}


def _params(net):
    return {k: v.copy() for k, v in net.params.items()}


def _same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)


def test_registry_key_and_default_warmup():
    m = make_method("relaxed_td3bc")
    assert isinstance(m, RelaxedTD3BC) and m.warmup_laps == 2


def test_paper_constants():
    m = RelaxedTD3BC
    assert (m.LR, m.BATCH, m.GAMMA, m.TAU) == (3e-4, 256, 0.99, 0.005)
    assert (m.POLICY_NOISE, m.NOISE_CLIP, m.POLICY_DELAY) == (0.2, 0.5, 2)
    assert (m.SIGMA, m.ALPHA_START, m.ALPHA_END, m.STATE_EPS) == (0.1, 0.4, 0.2, 1e-3)
    assert m.HIDDEN == (256, 256)
    d = RelaxedTD3BC()
    assert d.offline_steps_per_transition == 1_000_000 / 1_000_000
    assert d.decay_steps_per_transition == 245_000 / 1_000_000
    assert d.prefill_per_transition == 5_000 / 1_000_000


def test_warmup_returns_prior_and_runs_no_updates():
    m = Small(warmup_laps=2)
    m.begin_run(SPEC, 0)
    rng = np.random.default_rng(0)
    actor = _params(m.core.actor)
    a_prior = np.array([0.3, -0.7])
    for lap in (1, 2):
        m.begin_lap(lap)
        for _ in range(5):
            assert np.array_equal(m.act(rng.normal(size=5), a_prior, {}), a_prior)
            m.observe(_transition(rng))
        assert m.authority() == 0.0
    assert m.core.critic_steps == 0 and _same(actor, m.core.actor.params)
    assert len(m.dataset) == 10 and m.replay.size == 0


def test_pretraining_runs_at_first_online_lap_with_scaled_length_and_two_to_one_ratio():
    m = Small(warmup_laps=1, offline_steps_per_transition=0.5)
    m.begin_run(SPEC, 0)
    rng = np.random.default_rng(0)
    m.begin_lap(1)
    for _ in range(40):
        m.observe(_transition(rng))
    assert m.core.critic_steps == 0
    m.begin_lap(2)
    assert m.core.critic_steps == 20 and m.core.actor_steps == 10
    assert m.alpha == 0.4


def test_scaling_follows_dataset_size_and_constructor_args():
    m, _ = _online_method(n=1000)
    assert (m.dataset_size, m.decay_steps, m.prefill_steps) == (1000, 245, 5)
    m, _ = _online_method(n=1000, decay_steps_per_transition=0.1, prefill_per_transition=0.02)
    assert (m.decay_steps, m.prefill_steps) == (100, 20)
    m, _ = _online_method(n=40)
    assert m.prefill_steps == 1 and m.decay_steps == 10


def test_new_replay_buffer_holds_only_online_transitions():
    m, rng = _online_method(n=200, offline_steps_per_transition=0.1)
    assert m.replay.size == 0 and m.dataset == []
    for _ in range(3):
        m.observe(_transition(rng))
    assert m.replay.size == 3


def test_prefill_gating_then_one_update_per_interaction():
    m, rng = _online_method(n=1000)
    for i in range(m.prefill_steps):
        m.observe(_transition(rng))
        assert m.core.critic_steps == 0 and m.alpha == 0.4
    for i in range(1, 11):
        m.observe(_transition(rng))
        assert m.core.critic_steps == i
    assert m.core.actor_steps == 5


def test_exponential_decay_matches_equation_2():
    m, rng = _online_method(n=400)
    assert np.isclose(m.kappa, np.exp(np.log(0.2 / 0.4) / m.decay_steps))
    for _ in range(m.prefill_steps):
        m.observe(_transition(rng))
    alphas = [m.alpha]
    for _ in range(m.decay_steps):
        m.observe(_transition(rng))
        alphas.append(m.alpha)
    assert np.allclose(np.array(alphas[1:]) / np.array(alphas[:-1]), m.kappa)
    assert np.isclose(alphas[0], 0.4) and np.isclose(alphas[-1], 0.2)
    critic_steps = m.core.critic_steps
    m.observe(_transition(rng))
    assert np.isclose(m.alpha, 0.2) and m.core.critic_steps == critic_steps + 1


def test_alpha_used_in_actor_step_is_the_current_decayed_value():
    m, rng = _online_method(n=100)
    seen = []
    original = m.core.actor_loss_grad

    def spy(obs, action, alpha):
        seen.append(alpha)
        return original(obs, action, alpha)

    m.core.actor_loss_grad = spy
    expected = []
    for _ in range(m.prefill_steps):
        m.observe(_transition(rng))
    for i in range(8):
        if m.core.critic_steps % 2 == 1:
            expected.append(m.alpha)
        m.observe(_transition(rng))
    assert seen == expected


def test_state_normalization_uses_dataset_stats():
    m = Small(warmup_laps=1, offline_steps_per_transition=0.0)
    m.begin_run(SPEC, 0)
    rng = np.random.default_rng(1)
    m.begin_lap(1)
    obs = rng.normal(2.0, 3.0, size=(100, 5))
    obs[:, 3] = 0.0
    obs[:, 4] = 0.7
    for o in obs:
        t = _transition(rng)
        t.obs = o
        m.observe(t)
    m.begin_lap(2)
    x = np.array([1.0, 2.0, 3.0, 0.5, 0.9])
    mu, sigma = obs.mean(axis=0), obs.std(axis=0)
    expected = (x - mu) / (sigma + 1e-3)
    assert np.allclose(m._normalize(x)[:3], expected[:3], atol=1e-5)
    # Exactly constant dimensions use the documented divisor rather than sigma + 1e-3.
    assert np.allclose(m._normalize(x)[3:], [0.5, 0.2], atol=1e-5)


def test_literal_paper_divisor_is_available_for_constant_dimensions():
    class Literal(Small):
        ZERO_VAR_DIVISOR = 1e-3

    m = Literal(warmup_laps=1, offline_steps_per_transition=0.0)
    m.begin_run(SPEC, 0)
    rng = np.random.default_rng(1)
    m.begin_lap(1)
    for _ in range(20):
        t = _transition(rng)
        t.obs = t.obs.copy()
        t.obs[3] = 0.0
        m.observe(t)
    m.begin_lap(2)
    x = np.zeros(5)
    x[3] = 0.1
    assert np.isclose(m._normalize(x)[3], 100.0)


def test_online_action_is_actor_alone_with_exploration_noise_sigma():
    m, rng = _online_method(n=200)
    obs = rng.normal(size=5)
    base = m.core.actor.forward(m._normalize(obs), return_cache=False)
    assert np.abs(base).max() < 0.5
    samples = np.stack([m.act(obs, np.array([1.0, -1.0]), {}) for _ in range(4000)])
    assert np.allclose(samples.mean(axis=0), base, atol=0.012)
    assert np.allclose(samples.std(axis=0), 0.1, atol=0.008)
    assert m.authority() == 1.0


def test_eval_is_deterministic_independent_of_prior_and_runs_no_updates():
    m, rng = _online_method(n=200)
    m.set_training(False)
    obs = rng.normal(size=5)
    a = m.act(obs, np.array([0.1, 0.2]), {})
    b = m.act(obs, np.array([-0.9, 0.9]), {})
    assert np.array_equal(a, b)
    expected = m.core.actor.forward(m._normalize(obs), return_cache=False)
    assert np.allclose(a, expected)
    actor, steps, size = _params(m.core.actor), m.core.critic_steps, m.replay.size
    m.observe(_transition(rng))
    assert _same(actor, m.core.actor.params) and m.core.critic_steps == steps and m.replay.size == size


def test_termination_zeroes_discount_and_truncation_bootstraps():
    m, rng = _online_method(n=200)
    m.observe(_transition(rng, done=False))
    m.observe(_transition(rng, done=True))
    t = _transition(rng)
    t.truncated = True
    m.observe(t)
    assert np.allclose(m.replay.discount[:3], [0.99, 0.0, 0.99])


def test_target_action_noise_is_clipped_with_published_scale():
    core = TD3BCCore(5, 2, hidden_dims=(16, 16), seed=0)
    next_obs = np.random.default_rng(0).normal(size=(20000, 5)).astype(np.float32)
    base = core.actor_target.forward(next_obs, return_cache=False)
    noise = core.target_action(next_obs) - base
    assert np.abs(base).max() < 0.4
    assert noise.max() <= 0.5 + 1e-5 and noise.min() >= -0.5 - 1e-5
    assert np.isclose(np.mean(np.abs(noise) >= 0.5 - 1e-5), 2 * 0.00621, atol=0.005)
    assert 0.19 < noise.std() < 0.2

    core.actor_target.params["b3"][:] = 10.0
    a = core.target_action(next_obs)
    assert a.max() <= 1.0 and a.min() >= -1.0


def test_bellman_target_is_reward_plus_discounted_min_of_target_critics():
    core = TD3BCCore(5, 2, hidden_dims=(16, 16), seed=0)
    b = _batch()
    b["discount"][3] = 0.0
    state = core.rng.bit_generator.state
    y = core.bellman_target(b)
    core.rng.bit_generator.state = state
    a2 = core.target_action(b["next_obs"])
    x = np.concatenate([b["next_obs"], a2], axis=-1)
    q1, q2 = (t.forward(x, return_cache=False) for t in core.critic_targets)
    expected = b["reward"].reshape(-1, 1) + b["discount"].reshape(-1, 1) * np.minimum(q1, q2)
    assert np.allclose(y, expected)
    assert np.isclose(y[3, 0], b["reward"][3])
    assert np.any(q1 != q2)


def test_targets_and_actor_update_only_on_delayed_steps_with_polyak_tau():
    core = TD3BCCore(5, 2, hidden_dims=(16, 16), seed=0)
    b = _batch()
    actor0, actor_t0, critic_t0 = _params(core.actor), _params(core.actor_target), _params(core.critic_targets[0])
    core.gradient_step(b, 0.4)
    assert core.critic_steps == 1 and core.actor_steps == 0
    assert _same(actor0, core.actor.params) and _same(actor_t0, core.actor_target.params)
    assert _same(critic_t0, core.critic_targets[0].params)
    core.gradient_step(b, 0.4)
    assert core.critic_steps == 2 and core.actor_steps == 1
    assert not _same(actor0, core.actor.params)
    for k in actor_t0:
        assert np.allclose(core.actor_target.params[k], 0.995 * actor_t0[k] + 0.005 * core.actor.params[k], atol=1e-6)
    for k in critic_t0:
        assert np.allclose(
            core.critic_targets[0].params[k], 0.995 * critic_t0[k] + 0.005 * core.critics[0].params[k], atol=1e-6
        )


def test_optimizers_do_not_clip_gradients():
    core = TD3BCCore(5, 2, hidden_dims=(16, 16), seed=0)
    assert core.actor_opt.max_grad_norm == 0.0
    assert all(o.max_grad_norm == 0.0 for o in core.critic_opts)


def test_actor_gradient_matches_finite_difference():
    core = TD3BCCore(5, 2, hidden_dims=(16, 16), seed=0)
    _float64(core.actor)
    _float64(core.critics[0])
    core.critics[0].params["b3"][:] = 3.0
    b = _batch()
    alpha = 0.3
    _, grads, q_scale = core.actor_loss_grad(b["obs"], b["action"], alpha)

    def loss():
        pi = core.actor.forward(b["obs"], return_cache=False)
        q = core.critics[0].forward(np.concatenate([b["obs"], pi], axis=-1), return_cache=False)
        return float(-np.mean(q) / q_scale + alpha * np.mean((pi - b["action"]) ** 2))

    assert np.isclose(core.actor_loss_grad(b["obs"], b["action"], alpha)[0], loss())
    for key, idx in [("W1", (0, 0)), ("W2", (1, 2)), ("W3", (3, 1)), ("b3", (1,)), ("g2", (4,))]:
        p = core.actor.params[key]
        old = float(p[idx])
        eps = 1e-3  # the critic casts pi to float32, which swamps smaller steps
        p[idx] = old + eps
        hi = loss()
        p[idx] = old - eps
        lo = loss()
        p[idx] = old
        assert np.isclose(grads[key][idx], (hi - lo) / (2 * eps), rtol=1e-3, atol=1e-6), key


def test_q_normalization_makes_rl_term_invariant_to_q_scale():
    core = TD3BCCore(5, 2, hidden_dims=(16, 16), seed=0)
    _float64(core.actor)
    _float64(core.critics[0])
    b = _batch()
    _, g1, s1 = core.actor_loss_grad(b["obs"], b["action"], 0.0)
    core.critics[0].params["W3"] = core.critics[0].params["W3"] * 50.0
    core.critics[0].params["b3"] = core.critics[0].params["b3"] * 50.0
    _, g2, s2 = core.actor_loss_grad(b["obs"], b["action"], 0.0)
    assert np.isclose(s2, 50.0 * s1)
    for k in g1:
        assert np.allclose(g1[k], g2[k], rtol=1e-6, atol=1e-9)


def test_critic_gradient_matches_finite_difference():
    core = TD3BCCore(5, 2, hidden_dims=(16, 16), seed=0)
    c = core.critics[1]
    _float64(c)
    b = _batch()
    y = np.random.default_rng(3).normal(size=(12, 1))
    x = np.concatenate([b["obs"], b["action"]], axis=-1)
    q, cache = c.forward(x, return_cache=True)
    _, grads = c.backward((2.0 / 12.0) * (q - y), cache, compute_weight_grad=True)

    def loss():
        return float(np.mean((c.forward(x, return_cache=False) - y) ** 2))

    for key, idx in [("W1", (1, 1)), ("W2", (0, 3)), ("W3", (2, 0)), ("b3", (0,))]:
        p = c.params[key]
        old = float(p[idx])
        eps = 1e-5
        p[idx] = old + eps
        hi = loss()
        p[idx] = old - eps
        lo = loss()
        p[idx] = old
        assert np.isclose(grads[key][idx], (hi - lo) / (2 * eps), rtol=1e-3, atol=1e-6), key


def test_critic_step_uses_one_critic_loss_per_network_toward_shared_target():
    core = TD3BCCore(5, 2, hidden_dims=(16, 16), seed=0)
    b = _batch()
    state = core.rng.bit_generator.state
    y = core.bellman_target(b)
    core.rng.bit_generator.state = state
    x = np.concatenate([b["obs"], b["action"]], axis=-1).astype(np.float32)
    expected = np.mean([np.mean((c.forward(x, return_cache=False) - y) ** 2) for c in core.critics])
    assert np.isclose(core.critic_step(b), expected, rtol=1e-5)


def test_runs_through_harness_with_warmup_then_online_laps():
    m = Small(warmup_laps=1)
    r = run_method(SpotSimEnv(), m, seed=1, total_laps=2, eval_at_laps=(1, 2), eval_laps=1)
    assert r["laps"][0]["label"] == "warmup" and r["laps"][0]["mean_authority"] == 0.0
    assert r["laps"][1]["label"] == "online" and r["laps"][1]["mean_authority"] == 1.0
    assert r["diagnostics"]["dataset_size"] == r["laps"][0]["steps"]
    assert r["diagnostics"]["online_transitions"] == r["laps"][1]["steps"]
