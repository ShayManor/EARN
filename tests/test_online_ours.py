"""Mechanics of the coupled alpha handover: schedule, blend, target, actor loss, and sync cadence."""
import numpy as np
import pytest

from rl_sim2real.online.base import EnvSpec, Transition
from rl_sim2real.online.envs import SpotSimEnv
from rl_sim2real.online.harness import run_method
from rl_sim2real.online.methods import make_method
from rl_sim2real.online.methods.ours import CoupledAlphaHandover, CoupledLearner, CoupledReplay

OBS_DIM, ACT_DIM = 6, 2
SPEC = EnvSpec(OBS_DIM, ACT_DIM, 20.0, 10.0, ("v", "w"), (1.0, 1.0), 200)


def _method(**kw):
    m = make_method("ours", **kw)
    m.begin_run(SPEC, 3)
    return m


def _transition(rng, alpha):
    obs = np.append(rng.normal(size=OBS_DIM - 1), alpha)
    next_obs = np.append(rng.normal(size=OBS_DIM - 1), alpha)
    return Transition(
        obs=obs,
        action=np.tanh(rng.normal(size=ACT_DIM)),
        a_prior=np.tanh(rng.normal(size=ACT_DIM)),
        reward=float(rng.normal()),
        next_obs=next_obs,
        next_a_prior=np.tanh(rng.normal(size=ACT_DIM)),
        done=False,
        truncated=False,
    )


def _batch(n=16, seed=0, alpha=None):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.0, 1.0, size=(n, 1)) if alpha is None else np.full((n, 1), float(alpha))
    return {
        "obs": np.hstack([rng.normal(size=(n, OBS_DIM - 1)), a]).astype(np.float32),
        "action": np.tanh(rng.normal(size=(n, ACT_DIM))).astype(np.float32),
        "a_prior": np.tanh(rng.normal(size=(n, ACT_DIM))).astype(np.float32),
        "reward": rng.normal(size=(n, 1)).astype(np.float32),
        "next_obs": np.hstack([rng.normal(size=(n, OBS_DIM - 1)), a]).astype(np.float32),
        "next_a_prior": np.tanh(rng.normal(size=(n, ACT_DIM))).astype(np.float32),
        "done": rng.integers(0, 2, size=(n, 1)).astype(np.float32),
        "alpha": a.astype(np.float32),
    }


def _params(net):
    return {k: v.copy() for k, v in net.params.items()}


def _same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)


def _learner_64(hidden=(16, 16)):
    """Double-precision weights so central differences resolve the analytic gradient tightly."""
    l = CoupledLearner(OBS_DIM, ACT_DIM, hidden_dims=hidden, seed=0)
    for net in (l.actor, l.critic1, l.critic2):
        net.params = {k: v.astype(np.float64) for k, v in net.params.items()}
    return l


def _check_fd(p, grad, loss, indices, eps=1e-6, rtol=1e-4, atol=1e-7):
    for idx in indices:
        old = float(p[idx])
        p[idx] = old + eps
        hi = loss()
        p[idx] = old - eps
        lo = loss()
        p[idx] = old
        assert np.isclose(grad[idx], (hi - lo) / (2 * eps), rtol=rtol, atol=atol), idx


# Schedule


@pytest.mark.parametrize(
    "warmup,ramp,expected",
    [
        (2, 2, [0.0, 0.0, 0.5, 1.0, 1.0]),
        (0, 2, [0.5, 1.0, 1.0, 1.0, 1.0]),
        (2, 0, [0.0, 0.0, 1.0, 1.0, 1.0]),
        (1, 4, [0.0, 0.25, 0.5, 0.75, 1.0]),
    ],
)
def test_schedule_steps_only_at_lap_boundaries(warmup, ramp, expected):
    m = _method(warmup_laps=warmup, ramp_laps=ramp)
    rng = np.random.default_rng(0)
    for k, a in enumerate(expected, start=1):
        m.begin_lap(k)
        assert m.context() == a and m.authority() == a
        for _ in range(9):
            m.observe(_transition(rng, m.context()))
        assert m.context() == a


def test_invalid_sync_mode_is_rejected():
    with pytest.raises(ValueError):
        CoupledAlphaHandover(sync_mode="inline_jitter")


# Acting


def test_warmup_action_is_exactly_the_prior_and_draws_no_noise():
    m = _method()
    m.begin_lap(1)
    state = m.rng.bit_generator.state
    prior = np.array([0.3, -0.4])
    obs = np.append(np.ones(OBS_DIM - 1), m.context())
    assert np.array_equal(m.act(obs, prior, {}), prior)
    assert m.rng.bit_generator.state == state


def test_action_is_the_convex_blend_of_prior_and_acting_policy():
    m = _method(exploration_std=0.0)
    m.begin_lap(3)
    assert m.context() == 0.5
    prior = np.array([0.8, -0.2])
    obs = np.append(np.linspace(-1, 1, OBS_DIM - 1), m.context())
    pi = m.acting.forward(obs.astype(np.float32), return_cache=False)
    assert np.allclose(m.act(obs, prior, {}), 0.5 * prior + 0.5 * pi)


def test_exploration_applies_to_the_policy_before_blending():
    m = _method(exploration_std=0.1)
    m.begin_lap(3)
    prior = np.zeros(ACT_DIM)
    obs = np.append(np.zeros(OBS_DIM - 1), m.context())
    pi = m.acting.forward(obs.astype(np.float32), return_cache=False)
    ref = np.random.default_rng(3).normal(0.0, 0.1, size=ACT_DIM)
    assert np.allclose(m.act(obs, prior, {}), 0.5 * np.clip(pi + ref, -1, 1))


def test_eval_is_deterministic_and_uses_the_latest_alpha():
    m = _method()
    m.begin_lap(3)
    m.set_training(False)
    assert m.context() == 0.5 and m.authority() == 0.5
    obs = np.append(np.ones(OBS_DIM - 1), m.context())
    assert np.array_equal(m.act(obs, np.zeros(ACT_DIM), {}), m.act(obs, np.zeros(ACT_DIM), {}))


def test_fixed_alpha_is_a_runtime_dial_that_applies_only_during_eval():
    m = _method(fixed_alpha=0.25)
    m.begin_lap(5)
    assert m.context() == 1.0
    m.set_training(False)
    assert m.context() == 0.25 and m.authority() == 0.25
    prior = np.array([0.5, 0.5])
    obs = np.append(np.ones(OBS_DIM - 1), m.context())
    pi = m.acting.forward(obs.astype(np.float32), return_cache=False)
    assert np.allclose(m.act(obs, prior, {}), 0.75 * prior + 0.25 * pi)
    m.set_training(True)
    assert m.context() == 1.0


def test_eval_observe_stores_nothing_and_updates_nothing():
    m = _method()
    m.MIN_REPLAY = 1
    m.set_training(False)
    before = _params(m.learner.actor)
    rng = np.random.default_rng(0)
    for _ in range(8):
        m.observe(_transition(rng, 0.0))
    assert m.replay.size == 0 and m.learner.grad_steps == 0 and _same(before, m.learner.actor.params)


# Replay


def test_replay_stores_the_transitions_alpha_and_next_prior():
    m = _method()
    t = _transition(np.random.default_rng(0), 0.5)
    m.observe(t)
    assert m.replay.alpha[0] == 0.5
    assert np.allclose(m.replay.next_a_prior[0], t.next_a_prior)
    assert np.allclose(m.replay.action[0], t.action)


def test_replay_mixes_uniform_and_recent_and_wraps():
    r = CoupledReplay(capacity=50, recent_window=5, obs_dim=OBS_DIM, act_dim=ACT_DIM, seed=0)
    for i in range(70):
        r.add(np.zeros(OBS_DIM), np.zeros(ACT_DIM), np.zeros(ACT_DIM), float(i), np.zeros(OBS_DIM), np.zeros(ACT_DIM), False, 0.0)
    rewards = r.sample(64)["reward"].ravel()
    assert np.all(rewards[32:] >= 65) and rewards[:32].min() >= 20
    assert rewards[:32].min() < 65


# Critic target


def test_target_action_is_the_next_step_blend_with_the_stored_alpha():
    l = CoupledLearner(OBS_DIM, ACT_DIM, hidden_dims=(16, 16), seed=0)
    l.policy_noise = 0.0
    b = _batch(alpha=0.25)
    pi = l.actor_target.forward(b["next_obs"], return_cache=False)
    expected = 0.75 * b["next_a_prior"] + 0.25 * pi
    assert np.allclose(l.target_action(b["next_obs"], b["next_a_prior"], b["alpha"]), expected)


def test_target_action_is_the_next_prior_at_alpha_0_and_ignores_it_at_alpha_1():
    l = CoupledLearner(OBS_DIM, ACT_DIM, hidden_dims=(16, 16), seed=0)
    b0, b1 = _batch(alpha=0.0), _batch(alpha=1.0)
    assert np.array_equal(l.target_action(b0["next_obs"], b0["next_a_prior"], b0["alpha"]), b0["next_a_prior"])
    l.policy_noise = 0.0
    pi = l.actor_target.forward(b1["next_obs"], return_cache=False)
    assert np.allclose(l.target_action(b1["next_obs"], b1["next_a_prior"], b1["alpha"]), pi)


def test_td_target_uses_min_q_and_stops_bootstrapping_only_on_done():
    l = CoupledLearner(OBS_DIM, ACT_DIM, hidden_dims=(16, 16), seed=0)
    l.policy_noise = 0.0
    b = _batch(alpha=0.5)
    next_a = l.target_action(b["next_obs"], b["next_a_prior"], b["alpha"])
    x = np.concatenate([b["next_obs"], next_a], axis=-1)
    qmin = np.minimum(l.critic1_target.forward(x), l.critic2_target.forward(x))
    assert np.allclose(l.td_target(b), b["reward"] + 0.98 * (1.0 - b["done"]) * qmin)


def test_truncation_bootstraps_and_crash_does_not():
    m = _method()
    rng = np.random.default_rng(0)
    t = _transition(rng, 0.0)
    t.truncated = True
    m.observe(t)
    t2 = _transition(rng, 0.0)
    t2.done = True
    m.observe(t2)
    assert m.replay.done[0] == 0.0 and m.replay.done[1] == 1.0


# Gradients


ACTOR_FD_ENTRIES = [
    ("W1", [(0, 0), (1, 2), (5, 7)]),
    ("W2", [(3, 4), (8, 1)]),
    ("W3", [(2, 0), (9, 1)]),
    ("g1", [(4,)]),
    ("beta2", [(6,)]),
    ("b3", [(1,)]),
]


def test_actor_gradient_matches_finite_difference():
    # LayerNormMLP casts its input to float32, which limits resolution through the critic's action input.
    l = _learner_64()
    b = _batch()
    _, grads = l.actor_loss_grads(b)
    for key, idx in ACTOR_FD_ENTRIES:
        _check_fd(l.actor.params[key], grads[key], lambda: l.actor_loss_grads(b)[0], idx, eps=1e-3, rtol=0.02, atol=1e-4)


def test_bc_only_actor_gradient_matches_finite_difference_tightly():
    l = _learner_64()
    b = _batch(alpha=0.0)
    _, grads = l.actor_loss_grads(b)
    for key, idx in ACTOR_FD_ENTRIES:
        _check_fd(l.actor.params[key], grads[key], lambda: l.actor_loss_grads(b)[0], idx)


def test_critic_gradient_matches_finite_difference():
    l = _learner_64()
    b = _batch()
    target = l.td_target(b)
    _, g1, g2 = l.critic_loss_grads(b, target)
    for key, idx in [("W1", [(0, 0), (6, 3)]), ("W3", [(2, 0)]), ("beta1", [(3,)])]:
        _check_fd(l.critic1.params[key], g1[key], lambda: l.critic_loss_grads(b, target)[0], idx)
        _check_fd(l.critic2.params[key], g2[key], lambda: l.critic_loss_grads(b, target)[0], idx)


def test_actor_loss_value_matches_the_written_formula():
    l = CoupledLearner(OBS_DIM, ACT_DIM, hidden_dims=(16, 16), seed=0)
    b = _batch()
    pi = l.actor.forward(b["obs"])
    q = l.critic1.forward(np.concatenate([b["obs"], pi], axis=-1))
    scale = max(float(np.mean(np.abs(l.critic1.forward(np.concatenate([b["obs"], b["a_prior"]], axis=-1))))), 1.0)
    bc = np.sum((pi - b["a_prior"]) ** 2, axis=-1, keepdims=True)
    expected = np.mean(-b["alpha"] * q / scale + 2.5 * (1.0 - b["alpha"]) * bc)
    assert np.isclose(l.actor_loss_grads(b)[0], expected, rtol=1e-5)


def test_alpha_0_actor_gradient_is_independent_of_the_critic():
    a, b = CoupledLearner(OBS_DIM, ACT_DIM, hidden_dims=(16, 16), seed=0), CoupledLearner(OBS_DIM, ACT_DIM, hidden_dims=(16, 16), seed=0)
    b.critic1 = CoupledLearner(OBS_DIM, ACT_DIM, hidden_dims=(16, 16), seed=77).critic1
    batch = _batch(alpha=0.0)
    ga, gb = a.actor_loss_grads(batch)[1], b.actor_loss_grads(batch)[1]
    assert all(np.array_equal(ga[k], gb[k]) for k in ga)


def test_alpha_1_actor_gradient_is_independent_of_the_prior():
    l = CoupledLearner(OBS_DIM, ACT_DIM, hidden_dims=(16, 16), seed=0)
    batch = _batch(alpha=1.0)
    scale = l.q_scale(batch)
    l.q_scale = lambda _: scale
    g1 = l.actor_loss_grads(batch)[1]
    shifted = dict(batch, a_prior=-batch["a_prior"])
    g2 = l.actor_loss_grads(shifted)[1]
    assert all(np.array_equal(g1[k], g2[k]) for k in g1)


def test_warmup_training_clones_the_prior():
    m = _method()
    rng = np.random.default_rng(1)
    m.begin_lap(1)
    obs_probe = np.hstack([rng.normal(size=(64, OBS_DIM - 1)), np.zeros((64, 1))])
    prior = lambda o: np.tanh(np.stack([0.5 * o[..., 0], -0.5 * o[..., 1]], axis=-1))
    err0 = np.mean(np.abs(m.learner.actor.forward(obs_probe) - prior(obs_probe)))
    for _ in range(1500):
        o, n = rng.normal(size=OBS_DIM - 1), rng.normal(size=OBS_DIM - 1)
        t = Transition(
            obs=np.append(o, 0.0),
            action=prior(o),
            a_prior=prior(o),
            reward=float(rng.normal()),
            next_obs=np.append(n, 0.0),
            next_a_prior=prior(n),
            done=False,
            truncated=False,
        )
        m.observe(t)
    err1 = np.mean(np.abs(m.learner.actor.forward(obs_probe) - prior(obs_probe)))
    assert err1 < 0.5 * err0, (err0, err1)


# Sync cadence


def _drive(mode, ticks=40, seed=0):
    """Feeds one scripted transition stream; returns the method and its acting weights after each tick."""
    m = _method(sync_mode=mode)
    m.MIN_REPLAY = 8
    m.begin_lap(3)
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(ticks):
        m.observe(_transition(rng, m.context()))
        history.append(_params(m.acting))
    return m, history


@pytest.mark.parametrize("mode", ["lap_aligned", "continuous_hard", "continuous_polyak"])
def test_gradient_updates_run_every_update_every_ticks_in_all_modes(mode):
    m, _ = _drive(mode, ticks=40)
    assert m.learner.grad_steps == 2 * (40 // 4 - 1)  # first update at tick 8, when replay reaches MIN_REPLAY


def test_lap_aligned_acting_weights_are_frozen_mid_lap_while_the_learner_trains():
    m, history = _drive("lap_aligned")
    assert m.learner.grad_steps > 0
    assert all(_same(history[0], h) for h in history)
    assert not _same(history[-1], m.learner.actor.params)
    alpha = m.context()
    m.begin_lap(4)
    assert _same(m.acting.params, m.learner.actor.params)
    assert m.context() != alpha


def test_continuous_hard_copies_exactly_at_each_update_and_not_between():
    m, history = _drive("continuous_hard", ticks=20)
    for i in range(1, len(history)):
        changed = not _same(history[i - 1], history[i])
        tick = i + 1
        assert changed == (tick % 4 == 0 and tick >= 8), tick
    assert _same(m.acting.params, m.learner.actor.params)


def test_continuous_polyak_moves_toward_the_learner_every_tick_with_beta_015():
    m = _method(sync_mode="continuous_polyak")
    m.MIN_REPLAY = 8
    m.begin_lap(3)
    rng = np.random.default_rng(0)
    for tick in range(1, 25):
        old = _params(m.acting)
        m.observe(_transition(rng, m.context()))
        for k in old:
            assert np.allclose(m.acting.params[k], 0.85 * old[k] + 0.15 * m.learner.actor.params[k], atol=1e-6), tick


def test_sync_modes_differ_solely_by_acting_weight_cadence():
    runs = {mode: _drive(mode)[0] for mode in ("lap_aligned", "continuous_hard", "continuous_polyak")}
    ref = runs["lap_aligned"]
    for mode, m in runs.items():
        # Same data and same learner rng give identical learners whatever the acting weights do.
        for a, b in [
            (ref.learner.actor, m.learner.actor),
            (ref.learner.critic1, m.learner.critic1),
            (ref.learner.critic2, m.learner.critic2),
            (ref.learner.actor_target, m.learner.actor_target),
        ]:
            assert _same(a.params, b.params), mode
        assert np.array_equal(ref.replay.obs, m.replay.obs)
        # Setting the acting weights equal makes every mode emit the identical action and noise.
        m.acting.copy_from(ref.learner.actor)
    obs = np.append(np.linspace(-1, 1, OBS_DIM - 1), 0.5)
    prior = np.array([0.2, -0.3])
    acts = {}
    for mode, m in runs.items():
        m.rng = np.random.default_rng(11)
        acts[mode] = [m.act(obs, prior, {}) for _ in range(5)]
        m.set_training(False)
        acts[mode].append(m.act(obs, prior, {}))
    assert all(np.array_equal(acts["lap_aligned"], acts[k]) for k in acts)


def test_alpha_schedule_is_shared_by_all_sync_modes():
    for mode in ("lap_aligned", "continuous_hard", "continuous_polyak"):
        m = _method(sync_mode=mode)
        assert [m.alpha_for_lap(k) for k in range(1, 6)] == [0.0, 0.0, 0.5, 1.0, 1.0]


# Harness


def test_runs_through_the_harness_with_valid_transition_alpha():
    m = make_method("ours")
    seen = []
    observe = m.observe

    def spy(t):
        seen.append((float(t.obs[-1]), float(t.next_obs[-1]), m.a_k))
        observe(t)

    m.observe = spy
    r = run_method(SpotSimEnv(), m, seed=1, total_laps=1, eval_at_laps=(1,), eval_laps=1)
    assert r["method"] == "ours" and r["laps"][0]["label"] == "warmup"
    assert seen and all(o == a and n == a for o, n, a in seen)
    assert r["laps"][0]["mean_authority"] == 0.0


def test_il_stage_matches_prior_at_every_alpha():
    from rl_sim2real.online.envs import SpotSimEnv
    from rl_sim2real.online.harness import _run_lap
    from rl_sim2real.online.methods import make_method

    env = SpotSimEnv()
    m = make_method("ours", warmup_laps=1, ramp_laps=4, il_epochs=80)
    env.start_run(0)
    m.begin_run(env.spec, 0)
    m.set_training(True)
    m.begin_lap(1)
    m.end_lap(_run_lap(env, m, 1, True, False))
    m.begin_lap(2)
    n = m.replay.size
    for a in (0.0, 0.5, 1.0):
        o = m.replay.obs[:n].copy()
        o[:, -1] = a
        assert np.mean(np.abs(m.acting.forward(o) - m.replay.a_prior[:n])) < 0.03


def test_crash_spread_charges_preceding_steps_only_within_the_lap():
    from rl_sim2real.online.methods.ours import CoupledReplay

    r = CoupledReplay(50, 10, 3, 2, seed=0)
    z3, z2 = np.zeros(3), np.zeros(2)
    for _ in range(20):
        r.add(z3, z2, z2, 1.0, z3, z2, False, 0.5)
    r.spread_penalty(10, 25.0, available=4)
    assert r.reward[19] == 1.0
    assert np.isclose(r.reward[18], 1.0 - 22.5)
    assert np.isclose(r.reward[16], 1.0 - 17.5)
    assert r.reward[15] == 1.0


def test_latched_alpha_stays_full_after_a_crash():
    from rl_sim2real.online.base import EnvSpec
    from rl_sim2real.online.methods import make_method

    spec = EnvSpec(5, 2, 20.0, 10.0, ("a", "b"), (1.0, 1.0), 100)
    for latch, expected in ((True, 1.0), (False, 0.0)):
        m = make_method("ours", warmup_laps=0, ramp_laps=1, gated_alpha=True, latch_full_alpha=latch)
        m.begin_run(spec, 0)
        m.end_lap({"lap": 1, "completed": 1})
        assert m.a_gate == 1.0
        m.end_lap({"lap": 2, "completed": 0})
        assert m.a_gate == expected
