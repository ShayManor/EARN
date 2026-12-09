"""Mechanics of the Hu, Mirchandani & Sadigh (2024) IBRL implementation. No performance checks."""
import numpy as np

from rl_sim2real.online.base import EnvSpec, Transition
from rl_sim2real.online.envs import SpotSimEnv
from rl_sim2real.online.harness import run_method
from rl_sim2real.online.methods import make_method
from rl_sim2real.online.methods.ibrl import IBRL, DropoutLayerNormMLP, IBRLCore

SPEC = EnvSpec(
    obs_dim=5,
    act_dim=2,
    control_hz=20.0,
    lap_length_m=10.0,
    action_names=("v", "w"),
    action_scale=(1.0, 1.0),
    nominal_steps_per_lap=100,
)


class Small(IBRL):
    HIDDEN = (16, 16)
    BATCH = 8
    IL_BATCH = 8
    BC_STEPS = 50
    REPLAY_CAPACITY = 5000


def _transition(rng, done=False):
    a = np.tanh(rng.normal(size=2))
    return Transition(
        obs=rng.normal(size=5),
        action=a,
        a_prior=a.copy(),
        reward=float(rng.normal()),
        next_obs=rng.normal(size=5),
        next_a_prior=np.tanh(rng.normal(size=2)),
        done=done,
        truncated=False,
    )


def _online_method(n=40, seed=0, **kwargs):
    kwargs.setdefault("selection", "greedy")
    m = Small(warmup_laps=1, **kwargs)
    m.begin_run(SPEC, seed)
    rng = np.random.default_rng(seed)
    m.begin_lap(1)
    for _ in range(n):
        m.observe(_transition(rng))
    m.begin_lap(2)
    return m, rng


def _batch(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(size=(n, 5)).astype(np.float32),
        "action": np.tanh(rng.normal(size=(n, 2))).astype(np.float32),
        "reward": rng.normal(size=n).astype(np.float32),
        "next_obs": rng.normal(size=(n, 5)).astype(np.float32),
        "discount": np.full(n, 0.99, dtype=np.float32),
    }


def _params(net):
    return {k: v.copy() for k, v in net.params.items()}


def _same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)


def _float64(net):
    net.params = {k: v.astype(np.float64) for k, v in net.params.items()}


class _Stub:
    """Critic stand-in whose value is `slope * a[0]`, so a test sets which proposal each critic prefers."""

    def __init__(self, slope, obs_dim=5):
        self.slope, self.obs_dim = float(slope), obs_dim

    def forward(self, x, return_cache=False):
        return self.slope * x[..., self.obs_dim : self.obs_dim + 1]


def _prefer(m, il):
    """Force the target critics to favor one proposal at any state where the two differ on axis 0."""
    obs = np.ones(5, dtype=np.float32)
    a_il = m.core.il.forward(obs, return_cache=False)
    a_rl = m.core.actor.forward(obs, return_cache=False)
    sign = np.sign(a_il[0] - a_rl[0]) * (1.0 if il else -1.0)
    m.core.critic_targets = [_Stub(sign), _Stub(sign)]
    return obs, a_il, a_rl


def test_registry_key_and_default_warmup():
    m = make_method("ibrl")
    assert isinstance(m, IBRL) and m.warmup_laps == 3
    assert m.selection == "soft" and m.dropout == 0.5


def test_table_ii_constants_and_budget():
    m = IBRL
    assert (m.LR, m.BATCH, m.GAMMA, m.TAU) == (1e-4, 256, 0.99, 0.01)
    assert (m.SIGMA, m.NOISE_CLIP, m.BETA) == (0.1, 0.3, 10.0)
    assert (m.IL_LR, m.IL_BATCH) == (1e-4, 256)
    assert m.HIDDEN == (128, 128) and (m.UPDATE_EVERY, m.CRITIC_UPDATES) == (1, 2)


def test_warmup_drives_prior_fills_replay_and_runs_no_updates():
    m = Small(warmup_laps=2)
    m.begin_run(SPEC, 0)
    rng = np.random.default_rng(0)
    actor, il, critic = _params(m.core.actor), _params(m.core.il), _params(m.core.critics[0])
    a_prior = np.array([0.3, -0.7])
    for lap in (1, 2):
        m.begin_lap(lap)
        for _ in range(5):
            assert np.array_equal(m.act(rng.normal(size=5), a_prior, {}), a_prior)
            m.observe(_transition(rng))
        assert m.authority() == 0.0
    assert m.replay.size == 10 and not m.online
    assert m.core.critic_steps == m.core.actor_steps == m.core.il_steps == 0
    assert _same(actor, m.core.actor.params) and _same(il, m.core.il.params) and _same(critic, m.core.critics[0].params)


def test_il_trains_once_at_first_online_lap_on_demos_only():
    m, rng = _online_method(n=40)
    assert m.online and m.core.il_steps == Small.BC_STEPS and m.demo_transitions == 40
    assert m.core.critic_steps == 0 and m.core.actor_steps == 0  # Alg. 1 has no pretraining of RL networks.
    il = _params(m.core.il)
    m.begin_lap(3)
    for _ in range(5):
        m.observe(_transition(rng))
    assert m.core.il_steps == Small.BC_STEPS and _same(il, m.core.il.params)


def test_demos_stay_in_replay_with_no_oversampling():
    m, _ = _online_method(n=40)
    assert m.replay.size == 40
    # The first online transition lands after the demos in the same uniformly sampled buffer.
    m.observe(_transition(np.random.default_rng(1)))
    assert m.replay.size == 41


def test_actor_proposal_picks_higher_min_target_q():
    core = IBRLCore(5, 2, hidden_dims=(16, 16))
    obs = np.ones(5, dtype=np.float32)
    hi, lo = np.array([0.5, 0.0], np.float32), np.array([-0.5, 0.0], np.float32)
    core.critic_targets = [_Stub(1.0), _Stub(1.0)]
    assert core.select_il(obs, hi, lo) and not core.select_il(obs, lo, hi)
    # Slopes 1.0 and 0.1: the min is 0.05 at `hi` and -0.5 at `lo`, so the lower critic sets each value.
    core.critic_targets = [_Stub(1.0), _Stub(0.1)]
    assert np.allclose(core.target_q(obs[None], hi[None]), 0.05)
    assert np.allclose(core.target_q(obs[None], lo[None]), -0.5)
    assert core.select_il(obs, hi, lo)
    # Equal Q goes to a_RL.
    core.critic_targets = [_Stub(0.0), _Stub(0.0)]
    assert not core.select_il(obs, hi, lo)


def test_selection_reads_target_critics_and_not_online_critics():
    m, _ = _online_method()
    obs, a_il, a_rl = _prefer(m, il=True)
    for c in m.core.critics:
        c.params["W3"][:] = 1e6
    assert m.core.select_il(obs, a_il, a_rl)
    _prefer(m, il=False)
    assert not m.core.select_il(obs, a_il, a_rl)


def test_exploration_noise_applies_to_rl_proposal_only():
    m, _ = _online_method()
    obs, a_il, a_rl = _prefer(m, il=True)
    out = m.act(obs, np.zeros(2), {})
    assert np.allclose(out, a_il) and m.authority() == 0.0

    m, _ = _online_method()
    m.set_training(True)
    obs, a_il, a_rl = _prefer(m, il=False)
    twin = np.random.default_rng(m.seed)
    twin.bit_generator.state = m.rng.bit_generator.state
    out = m.act(obs, np.zeros(2), {})
    assert np.allclose(out, np.clip(a_rl + twin.normal(0.0, 0.1, size=2), -1, 1), atol=1e-6)
    assert not np.allclose(out, a_rl) and m.authority() == 1.0


def test_frozen_eval_is_deterministic_and_keeps_critic_selection():
    m, _ = _online_method()
    m.set_training(False)
    obs, a_il, a_rl = _prefer(m, il=True)
    state = m.rng.bit_generator.state
    assert np.allclose(m.act(obs, np.zeros(2), {}), a_il) and m.authority() == 0.0
    _prefer(m, il=False)
    first = m.act(obs, np.zeros(2), {})
    assert np.allclose(first, a_rl) and m.authority() == 1.0
    assert np.array_equal(first, m.act(obs, np.zeros(2), {}))
    assert m.rng.bit_generator.state == state
    assert len(m.tick_ms[False]) == 3 and m.il_picks[False] == 1


def test_frozen_eval_makes_no_updates():
    m, rng = _online_method()
    m.set_training(False)
    m.observe(_transition(rng))
    assert m.core.critic_steps == 0 and m.replay.size == 40


def test_bellman_target_bootstraps_from_higher_q_proposal():
    core = IBRLCore(5, 2, hidden_dims=(16, 16), selection="greedy", seed=3)
    b = _batch()
    core.critic_targets = [_Stub(1.0), _Stub(0.5)]
    state = core.rng.bit_generator.state
    a_rl = core.target_action(b["next_obs"])
    core.rng.bit_generator.state = state
    a_il = core.il.forward(b["next_obs"], return_cache=False)
    q = lambda a: np.minimum(1.0 * a[:, :1], 0.5 * a[:, :1])
    y = core.bellman_target(b)
    want = b["reward"].reshape(-1, 1) + b["discount"].reshape(-1, 1) * np.maximum(q(a_il), q(a_rl))
    assert np.allclose(y, want, atol=1e-5)
    # A true termination zeroes the bootstrap.
    core.rng.bit_generator.state = state
    b["discount"][:] = 0.0
    assert np.allclose(core.bellman_target(b), b["reward"].reshape(-1, 1))


def test_soft_probability_matches_boltzmann_formula_and_cannot_overflow():
    core = IBRLCore(5, 2, hidden_dims=(16, 16), beta=10.0)
    q_il, q_rl = np.array([0.3, -1.0, 2.0, 0.5]), np.array([0.2, -0.9, 2.0, -0.5])
    want = np.exp(10.0 * q_il) / (np.exp(10.0 * q_il) + np.exp(10.0 * q_rl))
    assert np.allclose(core.il_probability(q_il, q_rl), want)
    assert np.isclose(core.il_probability(0.0, np.log(3.0) / 10.0), 0.25)
    assert core.il_probability(1e6, -1e6) == 1.0 and core.il_probability(-1e6, 1e6) == 0.0


def _stub_for_probability(core, a_il, a_rl, p_il):
    """Target critics that give the IL proposal probability `p_il` at beta 10, through axis 0 of the actions."""
    slope = np.log(p_il / (1.0 - p_il)) / (core.beta * (a_il[0] - a_rl[0]))
    core.critic_targets = [_Stub(slope), _Stub(slope)]
    return slope


def test_soft_actor_proposal_samples_at_boltzmann_frequency():
    m, _ = _online_method(selection="soft")
    obs = np.ones(5, dtype=np.float32)
    a_il = m.core.il.forward(obs, return_cache=False)
    a_rl = m.core.actor.forward(obs, return_cache=False)
    m.core.critic_targets = [_Stub(0.0), _Stub(0.0)]
    picks = [m.core.soft_select_il(obs, a_il, a_rl, m.rng) for _ in range(4000)]
    assert abs(np.mean(picks) - 0.5) < 0.03
    _stub_for_probability(m.core, a_il, a_rl, 0.75)
    picks = [m.core.soft_select_il(obs, a_il, a_rl, m.rng) for _ in range(4000)]
    assert abs(np.mean(picks) - 0.75) < 0.03
    # act() goes through the same draw while training.
    for _ in range(50):
        m.act(obs, np.zeros(2), {})
    assert 0 < m.il_picks[True] < 50


def test_soft_bootstrap_samples_per_element_at_boltzmann_frequency():
    core = IBRLCore(5, 2, hidden_dims=(16, 16), sigma=0.0, selection="soft", beta=10.0, seed=3)
    n = 8000
    next_obs = np.tile(np.ones(5, dtype=np.float32), (n, 1))
    a_il = core.il.forward(next_obs[0], return_cache=False)
    a_rl = core.actor_target.forward(next_obs[0], return_cache=False)
    slope = _stub_for_probability(core, a_il, a_rl, 0.75)
    b = {
        "next_obs": next_obs,
        "reward": np.zeros(n, np.float32),
        "discount": np.ones(n, np.float32),
    }
    y = core.bellman_target(b).ravel()
    q_il, q_rl = slope * a_il[0], slope * a_rl[0]
    is_il = np.isclose(y, q_il, atol=1e-6)
    assert np.all(is_il | np.isclose(y, q_rl, atol=1e-6))
    assert abs(np.mean(is_il) - 0.75) < 0.02  # Eq. 4 draws a' per sample; Eq. 2 would give one value everywhere.


def test_soft_frozen_eval_uses_argmax_and_consumes_no_randomness():
    m, _ = _online_method(selection="soft")
    m.set_training(False)
    obs, a_il, a_rl = _prefer(m, il=True)
    state = m.rng.bit_generator.state
    assert all(np.allclose(m.act(obs, np.zeros(2), {}), a_il) for _ in range(20))
    _prefer(m, il=False)
    assert all(np.allclose(m.act(obs, np.zeros(2), {}), a_rl) for _ in range(20))
    assert m.rng.bit_generator.state == state


def test_dropout_argument_reaches_both_networks_and_zero_disables_it():
    m, _ = _online_method(dropout=0.0)
    assert m.core.actor.keep == 1.0 and m.core.il.keep == 1.0
    x = np.random.default_rng(0).normal(size=(20, 5)).astype(np.float32)
    out, cache = m.core.actor.forward_dropout(x, m.core.rng)
    assert np.all(cache["s1"] == 1.0) and np.all(cache["s2"] == 1.0)
    assert np.allclose(out, m.core.actor.forward(x, return_cache=False))
    m, _ = _online_method()
    assert m.core.actor.keep == 0.5 and m.core.il.keep == 0.5


def test_constructor_rejects_unknown_selection_and_bad_dropout():
    for kwargs in (dict(selection="boltzmann"), dict(dropout=1.0), dict(dropout=-0.1)):
        try:
            IBRL(**kwargs)
        except ValueError:
            continue
        raise AssertionError(kwargs)


def test_target_action_uses_clipped_noise_around_target_actor():
    core = IBRLCore(5, 2, hidden_dims=(16, 16), sigma=0.1, noise_clip=0.3, seed=1)
    next_obs = np.random.default_rng(0).normal(size=(4000, 5)).astype(np.float32)
    mu = core.actor_target.forward(next_obs, return_cache=False)
    d = core.target_action(next_obs) - mu
    assert np.max(np.abs(d)) <= 0.3 + 1e-6
    assert abs(float(np.std(d)) - 0.1) < 0.01
    core_c = IBRLCore(5, 2, hidden_dims=(16, 16), sigma=1.0, noise_clip=0.3, seed=1)
    assert np.max(np.abs(core_c.target_action(next_obs) - core_c.actor_target.forward(next_obs, return_cache=False))) <= 0.3 + 1e-6
    assert np.max(np.abs(core.target_action(next_obs))) <= 1.0


def test_per_tick_cadence_is_two_critic_steps_then_one_actor_step():
    m, rng = _online_method(n=40)
    last = []
    real = m.core.actor_step
    real_critic = m.core.critic_step
    critic_batches = []
    m.core.critic_step = lambda b: (critic_batches.append(b), real_critic(b))[1]
    m.core.actor_step = lambda obs: (last.append(obs), real(obs))[1]
    for i in range(1, 6):
        m.act(rng.normal(size=5), np.zeros(2), {})
        m.observe(_transition(rng))
        assert m.core.critic_steps == 2 * i and m.core.actor_steps == i
    # Alg. 1 line 21: the actor step reuses the last critic minibatch.
    assert np.array_equal(last[-1], critic_batches[-1]["obs"])


def test_ema_targets_follow_alg1_lines_19_and_22():
    core = IBRLCore(5, 2, hidden_dims=(16, 16), tau=0.01, seed=2)
    b = _batch()
    t_old = _params(core.critic_targets[0])
    core.critic_step(b)
    for k, v in core.critics[0].params.items():
        assert np.allclose(core.critic_targets[0].params[k], 0.99 * t_old[k] + 0.01 * v, atol=1e-6)
    a_old = _params(core.actor_target)
    core.actor_step(b["obs"])
    for k, v in core.actor.params.items():
        assert np.allclose(core.actor_target.params[k], 0.99 * a_old[k] + 0.01 * v, atol=1e-6)


def test_actor_objective_has_no_imitation_term_and_uses_min_of_critics():
    core = IBRLCore(5, 2, hidden_dims=(16, 16), seed=4)
    b = _batch()
    state = core.rng.bit_generator.state
    loss, _ = core.actor_loss_grad(b["obs"])
    core.rng.bit_generator.state = state
    pi, _ = core.actor.forward_dropout(b["obs"], core.rng)
    x = np.concatenate([b["obs"], pi], axis=-1)
    qs = np.stack([c.forward(x, return_cache=False) for c in core.critics])
    assert np.isclose(loss, -np.mean(qs.min(axis=0)), atol=1e-5)
    # The IL policy takes no part in the actor update.
    il = _params(core.il)
    core.actor_step(b["obs"])
    assert _same(il, core.il.params)


def test_dropout_mask_statistics_and_inference_free_of_dropout():
    net = DropoutLayerNormMLP(5, (64, 64), 2, 0.5, seed=0)
    x = np.random.default_rng(0).normal(size=(200, 5)).astype(np.float32)
    assert np.array_equal(net.forward(x, return_cache=False), net.forward(x, return_cache=False))
    rng = np.random.default_rng(1)
    a, _ = net.forward_dropout(x, rng)
    b, cache = net.forward_dropout(x, rng)
    assert not np.array_equal(a, b)
    assert set(np.unique(cache["s1"])) == {0.0, 2.0}  # keep 0.5, scaled by 1 / keep
    assert abs(float(np.mean(cache["s1"] > 0)) - 0.5) < 0.02
    assert type(net.copy()) is not DropoutLayerNormMLP


def _check_grads(net, loss_fn, grads, eps=1e-6, rtol=1e-3, atol=1e-5, per_key=4, seed=0):
    rng = np.random.default_rng(seed)
    for k, v in net.params.items():
        for _ in range(per_key):
            i = tuple(rng.integers(0, s) for s in v.shape)
            old = v[i]
            v[i] = old + eps
            up = loss_fn()
            v[i] = old - eps
            down = loss_fn()
            v[i] = old
            assert np.isclose(grads[k][i], (up - down) / (2 * eps), rtol=rtol, atol=atol), k


def test_il_gradient_matches_finite_difference_with_mask_fixed():
    # 64 wide: at 16 wide, dropout can zero a whole hidden row, which leaves a ReLU exactly on its kink.
    core = IBRLCore(5, 2, hidden_dims=(64, 64), seed=5)
    _float64(core.il)
    b = _batch(n=32)

    def loss_fn():
        core.rng = np.random.default_rng(9)
        return core.il_loss_grad(b["obs"], b["action"])[0]

    core.rng = np.random.default_rng(9)
    _, grads = core.il_loss_grad(b["obs"], b["action"])
    _check_grads(core.il, loss_fn, grads)


def test_actor_gradient_matches_finite_difference_with_mask_fixed():
    core = IBRLCore(5, 2, hidden_dims=(64, 64), seed=6)
    _float64(core.actor)
    for c in core.critics:
        _float64(c)
    # A non-trivial output layer, since the init scale of 0.015 leaves gradients small.
    core.actor.params["W3"] *= 10.0
    b = _batch(n=32)

    def loss_fn():
        core.rng = np.random.default_rng(9)
        return core.actor_loss_grad(b["obs"])[0]

    core.rng = np.random.default_rng(9)
    _, grads = core.actor_loss_grad(b["obs"])
    _check_grads(core.actor, loss_fn, grads, eps=1e-4, rtol=0.02, atol=5e-4)  # float32 pi in the critic, kinks above 1e-4


def test_critic_loss_descends_toward_fixed_target():
    core = IBRLCore(5, 2, hidden_dims=(16, 16), seed=7, lr=1e-3)
    b = _batch(n=64)
    b["discount"][:] = 0.0  # Target is the reward alone.
    first = core.critic_step(b)
    for _ in range(200):
        last = core.critic_step(b)
    assert last < first


def test_diagnostics_report_inference_params_and_time():
    m, rng = _online_method()
    d0 = m.diagnostics()
    assert d0["inference_ms_per_tick"] is None and d0["inference_ms_per_tick_frozen"] is None
    for _ in range(3):
        m.act(rng.normal(size=5), np.zeros(2), {})
    m.set_training(False)
    for _ in range(3):
        m.act(rng.normal(size=5), np.zeros(2), {})
    d = m.diagnostics()
    # Per 16x16 net: W1 + b1 + g1 + beta1 + W2 + b2 + g2 + beta2 + W3 + b3.
    size = lambda i, o: i * 16 + 16 + 32 + 16 * 16 + 16 + 32 + 16 * o + o
    p = d["inference_params"]
    assert p == {
        "critics": 2 * size(7, 1),
        "actor": size(5, 2),
        "il": size(5, 2),
        "total": 2 * size(7, 1) + 2 * size(5, 2),
    }
    assert d["inference_ms_per_tick"] > 0.0 and d["inference_ms_per_tick_frozen"] > 0.0
    assert 0.0 <= d["il_pick_fraction_frozen"] <= 1.0 and 0.0 <= d["il_pick_fraction_train"] <= 1.0


def test_actions_bounded_and_runs_end_to_end_on_spot_env():
    class Tiny(Small):
        BC_STEPS = 5

    res = run_method(SpotSimEnv(), Tiny(warmup_laps=1), seed=1, total_laps=2, eval_at_laps=(2,), eval_laps=1)
    assert res["method"] == "ibrl" and res["laps"][0]["label"] == "warmup" and res["laps"][1]["label"] == "online"
    assert res["diagnostics"]["inference_ms_per_tick_frozen"] > 0.0
