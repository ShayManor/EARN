"""Tests for the method-agnostic harness and the shared SAC core."""
import numpy as np

from rl_sim2real.online.envs import SpotSimEnv
from rl_sim2real.online.harness import run_method
from rl_sim2real.online.methods import make_method
from rl_sim2real.online.methods._sac import SACCore, SimpleReplay


def test_prior_completes_laps_and_is_deterministic_per_seed():
    a = run_method(SpotSimEnv(), make_method("prior"), seed=3, total_laps=2)
    b = run_method(SpotSimEnv(), make_method("prior"), seed=3, total_laps=2)
    assert a["training_crashes"] == 0
    assert [l["lap_time_s"] for l in a["laps"]] == [l["lap_time_s"] for l in b["laps"]]


def test_eval_laps_are_recorded_and_do_not_train():
    m = make_method("ilc")
    r = run_method(SpotSimEnv(), m, seed=1, total_laps=2, eval_at_laps=(1,), eval_laps=2)
    assert len(r["evals"]["1"]) == 2 and len(r["laps"]) == 2
    assert "path" in r["evals"]["1"][0]


def _batch(n=16, obs_dim=5, act_dim=2, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.normal(size=(n, obs_dim)).astype(np.float32),
        "action": np.tanh(rng.normal(size=(n, act_dim))).astype(np.float32),
        "reward": rng.normal(size=n).astype(np.float32),
        "next_obs": rng.normal(size=(n, obs_dim)).astype(np.float32),
        "discount": np.full(n, 0.99, np.float32),
    }


def test_actor_gradient_matches_finite_difference():
    sac = SACCore(5, 2, hidden_dims=(16, 16), seed=0)
    obs = _batch()["obs"].astype(np.float64)
    state = sac.rng.bit_generator.state

    def loss():
        sac.rng.bit_generator.state = state
        mu, ls, _ = sac._dist(obs)
        a, logp, _ = sac._sample(mu, ls)
        q = np.min(sac.q_values(obs, a), axis=0)
        return float(np.mean(sac.ent * logp - q))

    sac.rng.bit_generator.state = state
    _, grads, _ = sac.actor_loss_grad(obs)
    key = next(k for k in sac.actor.params if sac.actor.params[k].ndim == 2)
    p = sac.actor.params[key]
    for idx in [(0, 0), (1, 1), (2, 3)]:
        old = float(p[idx])
        eps = 1e-2
        p[idx] = old + eps
        hi = loss()
        p[idx] = old - eps
        lo = loss()
        p[idx] = old
        assert np.isclose(grads[key][idx], (hi - lo) / (2 * eps), rtol=0.12, atol=2e-3), key


def test_sac_learns_a_one_step_task():
    sac = SACCore(2, 1, hidden_dims=(32, 32), lr=1e-3, seed=1)
    rep = SimpleReplay(2000, 2, 1, seed=1)
    rng = np.random.default_rng(1)
    for _ in range(1000):
        o = rng.normal(size=2).astype(np.float32)
        a = rng.uniform(-1, 1, size=1).astype(np.float32)
        r = -float((a[0] - np.tanh(o[0])) ** 2)
        rep.add(o, a, r, o, 0.0)
    for _ in range(1500):
        sac.gradient_step(rep.sample(64))
    o = rng.normal(size=(200, 2)).astype(np.float32)
    err = np.mean(np.abs(sac.mean_action(o)[:, 0] - np.tanh(o[:, 0])))
    assert err < 0.2, err


def test_budget_stops_training_midlap_charges_recovery_and_leaves_end_lap_alone():
    from rl_sim2real.online.harness import TrackBudget

    m = make_method("ours", warmup_laps=1, ramp_laps=2, gated_alpha=True)
    gate_seen = []
    orig = m.end_lap
    m.end_lap = lambda s: (gate_seen.append(s["lap"]), orig(s))
    b = TrackBudget(40.0, dt=0.05)
    r = run_method(SpotSimEnv(), m, seed=1, total_laps=100, budget=b, final_eval_laps=2)
    assert 40.0 <= r["track_time_s"] < 40.1
    assert r["laps"][-1]["budget_stop"] == 1 and r["laps"][-1]["lap"] not in gate_seen
    assert len(r["evals"]["final"]) == 2

    b2 = TrackBudget(100.0, dt=0.05, recovery_s=9.2)
    b2.on_recovery()
    assert b2.used_s() == 9.2


def test_no_learner_updates_during_recovery():
    m = make_method("ours", warmup_laps=0, ramp_laps=1)

    class Env(SpotSimEnv):
        during = []

        def recover(self):
            before = m.learner.grad_steps
            super().recover()
            self.during.append(m.learner.grad_steps - before)

    r = run_method(Env(), m, seed=1, total_laps=4)
    assert r["training_crashes"] > 0 and Env.during and all(d == 0 for d in Env.during)
