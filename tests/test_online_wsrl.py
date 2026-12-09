"""Paper-specified mechanics of WSRL (Zhou et al., ICLR 2025). Checks formulas and gating, not performance."""
import numpy as np
import pytest

from rl_sim2real.online.base import EnvSpec, Transition
from rl_sim2real.online.envs import SpotSimEnv
from rl_sim2real.online.harness import run_method
from rl_sim2real.online.methods import make_method
from rl_sim2real.online.methods.wsrl import WSRL, WSRLCore, cql_regularizer, critic_loss_and_grads
from rl_sim2real.rl.alpha_td3_bc import LayerNormMLP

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
ROVER_SPEC = EnvSpec(
    obs_dim=OBS_DIM,
    act_dim=2,
    control_hz=20.0,
    lap_length_m=5.0,
    action_names=("v", "w"),
    action_scale=(1.0, 1.0),
    nominal_steps_per_lap=100,
)
PRIOR = np.array([0.5, 0.0, -0.3])


def _method(seed=0, spec=SPEC, **kw):
    kw = {"warmup_laps": 1, "utd": 2, "batch_size": 8, "replay_size": 500, "hidden_dims": (16, 16), **kw}
    m = WSRL(**kw)
    m.begin_run(spec, seed)
    return m


def _tick(m, seed=0, a_prior=PRIOR, done=False):
    rng = np.random.default_rng(seed)
    obs, next_obs = rng.normal(size=OBS_DIM), rng.normal(size=OBS_DIM)
    a = m.act(obs, a_prior, {"s_frac": 0.0, "step_in_lap": 0, "lap_idx": 1, "training": m.training})
    if m.training:
        m.observe(
            Transition(
                obs=obs,
                action=np.clip(a, -1, 1),
                a_prior=a_prior,
                reward=1.0,
                next_obs=next_obs,
                next_a_prior=a_prior,
                done=done,
                truncated=False,
            )
        )
    return a


def _pretrained(n_demo=20, **kw):
    m = _method(**kw)
    for i in range(n_demo):
        _tick(m, seed=i)
    m.end_lap({"lap": m.warmup_laps})
    return m


def _batch(n=4, act_dim=ACT_DIM, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(size=(n, OBS_DIM)).astype(np.float32),
        "action": rng.uniform(-1, 1, size=(n, act_dim)).astype(np.float32),
        "reward": rng.normal(size=n).astype(np.float32),
        "next_obs": rng.normal(size=(n, OBS_DIM)).astype(np.float32),
        "discount": np.full(n, 0.99, np.float32),
    }


def _core(**kw):
    kw = {"hidden_dims": (16, 16), "num_critics": 10, "target_subset": 2, "seed": 0, **kw}
    return WSRLCore(OBS_DIM, ACT_DIM, **kw)


def test_defaults_match_section_4_and_appendix_i():
    m = make_method("wsrl")
    assert isinstance(m, WSRL)
    assert m.warmup_laps == 3
    assert (m.utd, m.batch_size, m.hidden_dims) == (4, 256, (256, 256))
    assert m.cql_alpha == 5.0
    assert (WSRL.NUM_CRITICS, WSRL.TARGET_SUBSET) == (10, 2)
    assert (WSRL.GAMMA, WSRL.TAU) == (0.99, 5e-3)
    assert (WSRL.ACTOR_LR, WSRL.CRITIC_LR, WSRL.TEMP_LR) == (1e-4, 3e-4, 1e-4)
    assert WSRL.CQL_N_ACTIONS == 10
    assert (m.offline_updates_per_transition, m.warmup_per_offline_update) == (1.0, 0.25)
    core = _method().core
    assert core.num_critics == 10 and core.target_subset == 2 and not core.actor_mean_q
    assert core.target_entropy == -ACT_DIM
    assert core.actor_opt.lr == 1e-4 and core.critic_opts[0].lr == 3e-4 and core._ent_lr == 1e-4


def test_edge_variant_is_128x128_with_two_updates_per_tick():
    m = WSRL(edge=True)
    assert (m.hidden_dims, m.utd) == ((128, 128), 2)
    m.begin_run(SPEC, 0)
    assert m.core.num_critics == 10 and m.core.critics[0].h1 == 128


def test_rejects_empty_offline_dataset():
    with pytest.raises(ValueError):
        WSRL(warmup_laps=0)


def test_demo_laps_are_the_prior_with_no_updates():
    m = _method(warmup_laps=2)
    for i in range(5):
        assert np.array_equal(_tick(m, seed=i), PRIOR)
    m.end_lap({"lap": 1})
    assert not m.pretrained and m.core.grad_steps == 0 and m.replay.size == 0
    assert m.authority() == 0.0 and m.lap_label() == "demo" and len(m.dataset) == 5


def test_pretraining_runs_at_the_stated_ratios_and_discards_the_dataset():
    m = _pretrained(n_demo=20, offline_updates_per_transition=1.5, warmup_per_offline_update=0.2)
    assert (m.dataset_size, m.offline_steps, m.warmup_steps) == (20, 30, 6)
    assert m.core.grad_steps == 30
    assert m.dataset is None and m.replay.size == 0 and m.online_steps == 0
    assert m.pretrained and m.authority() == 1.0 and m.lap_label() == "warmup"


def test_warmup_rolls_out_frozen_stochastic_policy_then_updates_at_step_k_plus_1():
    m = _pretrained(n_demo=20, warmup_per_offline_update=0.25)  # K = 5
    assert m.warmup_steps == 5
    frozen = m.core.actor.params["W1"].copy()
    critic = m.core.critics[0].params["W1"].copy()
    offline_updates = m.core.grad_steps
    a0 = _tick(m, seed=0)
    a1 = _tick(m, seed=0)
    assert not np.allclose(a0, PRIOR) and not np.array_equal(a0, a1)
    for i in range(3):
        _tick(m, seed=i)
    assert m.online_steps == 5 and m.replay.size == 5 and m.core.grad_steps == offline_updates
    assert np.array_equal(m.core.actor.params["W1"], frozen)
    assert np.array_equal(m.core.critics[0].params["W1"], critic)
    _tick(m, seed=9)
    assert m.core.grad_steps == offline_updates + m.utd
    assert not np.array_equal(m.core.actor.params["W1"], frozen)
    assert m.lap_label() == "online"


def test_online_tick_is_m_critic_updates_and_one_actor_update_on_their_union():
    m = _pretrained(n_demo=8, warmup_per_offline_update=0.0, utd=4, batch_size=6)
    critic_sizes, actor_sizes, polyak = [], [], []
    real_c, real_a, real_t = m.core.critic_step, m.core.actor_step, m.core.update_targets
    m.core.critic_step = lambda b: critic_sizes.append(b["obs"].shape[0]) or real_c(b)
    m.core.actor_step = lambda o: actor_sizes.append(o.shape[0]) or real_a(o)
    m.core.update_targets = lambda: polyak.append(1) or real_t()
    t0 = m.core.critic_opts[0].t
    _tick(m)
    assert critic_sizes == [6, 6, 6, 6] and actor_sizes == [24] and len(polyak) == 4
    assert m.core.critic_opts[0].t == t0 + 4  # optimizer state continues from pre-training, App. I


def test_online_buffer_holds_only_post_pretraining_transitions():
    m = _pretrained(n_demo=8, warmup_per_offline_update=10.0)
    obs = np.full(OBS_DIM, 7.0)
    a = m.act(obs, PRIOR, {})
    m.observe(Transition(obs, a, PRIOR, 2.0, obs + 1.0, PRIOR, done=True, truncated=False))
    assert m.replay.size == 1
    assert np.allclose(m.replay.obs[0], obs) and np.allclose(m.replay.action[0], a, atol=1e-6)
    assert m.replay.reward[0] == 2.0
    assert m.replay.discount[0] == 0.0  # done
    m.observe(Transition(obs, a, PRIOR, 2.0, obs + 1.0, PRIOR, done=False, truncated=True))
    assert m.replay.discount[1] == pytest.approx(0.99)  # truncation bootstraps


def test_cql_regularizer_formula_and_gradient():
    rng = np.random.default_rng(0)
    q, q_ood, log_d = rng.normal(size=4), rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
    val, dq, dood = cql_regularizer(q, q_ood, log_d)
    manual = np.mean(np.log(np.sum(np.exp(q_ood - log_d), axis=1)) - q)
    assert val == pytest.approx(manual)
    h = 1e-6
    for b, j in [(0, 0), (2, 3), (3, 5)]:
        up, dn = q_ood.copy(), q_ood.copy()
        up[b, j] += h
        dn[b, j] -= h
        fd = (cql_regularizer(q, up, log_d)[0] - cql_regularizer(q, dn, log_d)[0]) / (2 * h)
        assert dood[b, j] == pytest.approx(fd, rel=1e-5)
    up = q.copy()
    up[1] += h
    assert dq[1] == pytest.approx((cql_regularizer(up, q_ood, log_d)[0] - val) / h, rel=1e-5)


@pytest.mark.parametrize("regularized", [False, True])
def test_critic_gradient_matches_finite_difference(regularized):
    rng = np.random.default_rng(1)
    in_dim, n, m = OBS_DIM + ACT_DIM, 5, 4
    net = LayerNormMLP(in_dim, (16, 16), 1, tanh_output=False, seed=3)
    x = rng.normal(size=(n, in_dim)).astype(np.float32)
    y = rng.normal(size=(n, 1)).astype(np.float32)
    x_ood = rng.normal(size=(n * m, in_dim)).astype(np.float32) if regularized else None
    log_d = rng.normal(size=(n, m)).astype(np.float32) if regularized else None
    kw = dict(alpha=5.0, num_regularized=2, x_ood=x_ood, log_density=log_d)
    _, grads = critic_loss_and_grads(net, x, y, 10, **kw)

    def loss():
        return critic_loss_and_grads(net, x, y, 10, **kw)[0]

    for name, idx in [("W3", (3, 0)), ("W2", (2, 5)), ("W1", (1, 4)), ("g2", (7,)), ("beta1", (2,)), ("b3", (0,))]:
        p = net.params[name]
        old, h = float(p[idx]), 1e-2
        p[idx] = old + h
        hi = loss()
        p[idx] = old - h
        lo = loss()
        p[idx] = old
        assert np.isclose(grads[name][idx], (hi - lo) / (2 * h), rtol=0.05, atol=2e-3), name


def test_regularized_loss_adds_alpha_over_subset_size_times_r():
    rng = np.random.default_rng(2)
    in_dim = OBS_DIM + ACT_DIM
    net = LayerNormMLP(in_dim, (16, 16), 1, tanh_output=False, seed=3)
    x = rng.normal(size=(5, in_dim)).astype(np.float32)
    y = rng.normal(size=(5, 1)).astype(np.float32)
    x_ood = rng.normal(size=(10, in_dim)).astype(np.float32)
    log_d = rng.normal(size=(5, 2)).astype(np.float32)
    base = critic_loss_and_grads(net, x, y, 10)[0]
    full = critic_loss_and_grads(net, x, y, 10, alpha=5.0, num_regularized=2, x_ood=x_ood, log_density=log_d)[0]
    q = net.forward(x)[:, 0]
    q_ood = net.forward(x_ood)[:, 0].reshape(5, 2)
    assert full - base == pytest.approx(2.5 * cql_regularizer(q, q_ood, log_d)[0], rel=1e-4)
    assert base == pytest.approx(float(np.mean((net.forward(x) - y) ** 2)) / 10, rel=1e-5)


def test_online_target_has_no_entropy_term_and_uses_subset_min():
    core = _core()
    batch = _batch()
    core.log_ent = 2.0  # a large temperature would dominate if the entropy were backed up
    seen = []
    real = core._subset_min

    def spy(x):
        out = real(x)
        seen.append(out.copy())
        return out

    core._subset_min = spy
    y = core.td_target(batch)
    expected = batch["reward"].reshape(-1, 1) + batch["discount"].reshape(-1, 1) * seen[0]
    assert np.allclose(y, expected, atol=1e-5)


def test_subset_min_draws_two_distinct_target_critics():
    core = _core()
    x = np.random.default_rng(0).normal(size=(3, OBS_DIM + ACT_DIM)).astype(np.float32)
    all_q = np.stack([t.forward(x) for t in core.targets])
    drawn = []
    real = core.rng

    class SpyRng:
        def choice(self, *a, **k):
            drawn.append(real.choice(*a, **k))
            assert k == {"size": 2, "replace": False}
            return drawn[-1]

    core.rng = SpyRng()
    out = core._subset_min(x)
    assert len(set(drawn[0].tolist())) == 2
    assert np.allclose(out, np.min(all_q[drawn[0]], axis=0))


def test_max_backup_target_takes_max_over_sampled_actions():
    core = _core()
    batch = _batch(n=3)
    forced = np.array([[1.0], [5.0], [3.0], [2.0], [0.0], [-1.0], [-7.0], [-2.0], [-9.0]], np.float32)
    core._subset_min = lambda x: forced
    y = core.max_backup_target(batch, n_actions=3)
    best = np.array([[5.0], [2.0], [-2.0]])
    assert np.allclose(y, batch["reward"].reshape(-1, 1) + 0.99 * best, atol=1e-5)


def test_cql_step_regularizes_two_of_ten_critics_on_thirty_actions_per_state():
    core = _core()
    calls = []
    import rl_sim2real.online.methods.wsrl as mod

    real = mod.critic_loss_and_grads

    def spy(c, x, y, e, **kw):
        calls.append(kw)
        return real(c, x, y, e, **kw)

    mod.critic_loss_and_grads = spy
    try:
        core.cql_critic_step(_batch(n=4), alpha=5.0, n_actions=10)
    finally:
        mod.critic_loss_and_grads = real
    reg = [k for k in calls if k["x_ood"] is not None]
    assert len(calls) == 10 and len(reg) == 2
    assert reg[0]["x_ood"].shape == (4 * 30, OBS_DIM + ACT_DIM)
    assert reg[0]["log_density"].shape == (4, 30)
    assert reg[0]["alpha"] == 5.0 and reg[0]["num_regularized"] == 2
    # Uniform density on [-1, 1]^3 occupies the first 10 entries for each state.
    assert np.allclose(reg[0]["log_density"][:, :10], 3 * np.log(0.5))


def test_ood_samples_stay_aligned_with_their_density_and_state():
    core = _core()
    batch = _batch(n=2)
    calls = []
    import rl_sim2real.online.methods.wsrl as mod

    real = mod.critic_loss_and_grads
    mod.critic_loss_and_grads = lambda c, x, y, e, **kw: calls.append(kw) or real(c, x, y, e, **kw)
    samples = []
    real_policy = core._policy_samples

    def policy_spy(obs, n):
        a, logp = real_policy(obs, n)
        samples.append((a.copy(), logp.copy()))
        return a, logp

    core._policy_samples = policy_spy
    try:
        core.cql_critic_step(batch, alpha=5.0, n_actions=3)
    finally:
        mod.critic_loss_and_grads = real
    kw = next(k for k in calls if k["x_ood"] is not None)
    x_ood = kw["x_ood"].reshape(2, 9, OBS_DIM + ACT_DIM)
    assert np.allclose(x_ood[0, :, :OBS_DIM], batch["obs"][0]) and np.allclose(x_ood[1, :, :OBS_DIM], batch["obs"][1])
    cur_a, cur_logp = samples[0]
    next_a, next_logp = samples[1]
    # State 1: entries 3..5 are pi(s) samples, entries 6..8 are pi(s') samples evaluated at s.
    assert np.allclose(x_ood[1, 3:6, OBS_DIM:], cur_a[3:6])
    assert np.allclose(x_ood[1, 6:9, OBS_DIM:], next_a[3:6])
    assert np.allclose(kw["log_density"][1, 3:6], cur_logp[1])
    assert np.allclose(kw["log_density"][1, 6:9], next_logp[1])


def test_set_training_false_is_deterministic_with_no_updates():
    m = _pretrained(n_demo=8, warmup_per_offline_update=0.0)
    m.set_training(False)
    steps, updates = m.online_steps, m.core.grad_steps
    obs = np.random.default_rng(0).normal(size=OBS_DIM)
    a0, a1 = m.act(obs, PRIOR, {}), m.act(obs, PRIOR, {})
    assert np.array_equal(a0, a1) and np.all(np.abs(a0) <= 1.0)
    assert (m.online_steps, m.core.grad_steps) == (steps, updates)


def test_evaluation_before_pretraining_returns_the_prior():
    m = _method()
    m.set_training(False)
    assert np.array_equal(m.act(np.zeros(OBS_DIM), PRIOR, {}), PRIOR)


def test_two_axis_env_and_action_bounds():
    prior = np.array([0.4, -0.2])
    m = _pretrained(n_demo=0, spec=ROVER_SPEC)
    assert m.core.target_entropy == -2.0
    m = _method(spec=ROVER_SPEC)
    for i in range(6):
        _tick(m, seed=i, a_prior=prior)
    m.end_lap({"lap": 1})
    for i in range(5):
        a = _tick(m, seed=i, a_prior=prior)
        assert a.shape == (2,) and np.all(np.abs(a) <= 1.0)
    assert m.core.grad_steps > m.offline_steps


def test_diagnostics_report_tick_time():
    m = _pretrained(n_demo=8, warmup_per_offline_update=0.0)
    _tick(m)
    d = m.diagnostics()
    assert d["update_tick_ms_p50"] > 0 and d["updates_over_50ms"] >= 0.0 and d["offline_wall_s"] >= 0.0
    assert (d["dataset_size"], d["offline_steps"], d["warmup_steps"], d["utd"]) == (8, 8, 0, 2)


def test_runs_under_the_harness():
    m = WSRL(warmup_laps=1, utd=1, batch_size=4, replay_size=5000, hidden_dims=(8, 8), offline_updates_per_transition=0.01)
    res = run_method(SpotSimEnv(), m, seed=1, total_laps=2, eval_at_laps=(2,), eval_laps=1)
    assert res["laps"][0]["label"] == "demo" and res["laps"][1]["label"] in ("warmup", "online")
    assert res["diagnostics"]["dataset_size"] == res["laps"][0]["steps"]
    assert res["laps"][0]["mean_authority"] == 0.0
    assert res["laps"][1]["mean_authority"] == 1.0
    assert len(res["evals"]["2"]) == 1
