"""`SpotHardwareEnv` and `run_online_real.py`, all against the simulated client. No robot is contacted."""
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_online_real  # noqa: E402

from rl_sim2real.online.base import OnlineMethod  # noqa: E402
from rl_sim2real.online.envs import SpotSimEnv  # noqa: E402
from rl_sim2real.online.harness import run_method  # noqa: E402
from rl_sim2real.online.methods import make_method  # noqa: E402
from rl_sim2real.online.spot_real_env import RecoveryFailed, SpotHardwareEnv  # noqa: E402
from rl_sim2real.spot_real.spot_client import SimSpotFigure8Client, SpotClient  # noqa: E402


class RecordingClient(SimSpotFigure8Client):
    """Counts calls, and runs `hooks[n]` on the n-th velocity command."""

    def __init__(self, seed=0, hooks=None):
        super().__init__(seed=seed)
        self.hooks = dict(hooks or {})
        self.sends, self.stops, self.releases = 0, 0, 0

    def send_velocity(self, vx, vy, wz, duration=None):
        self.sends += 1
        hook = self.hooks.pop(self.sends, None)
        if hook is not None:
            hook(self)
        super().send_velocity(vx, vy, wz, duration)

    def stop(self):
        self.stops += 1
        super().stop()

    def release(self):
        self.releases += 1
        super().release()


class FakeClock:
    def __init__(self):
        self.t = 100.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


class Prior(OnlineMethod):
    key = "test_prior"

    def act(self, obs, a_prior, info):
        return a_prior


def _shove(client):
    """Displace the robot 0.8 m to its left, across the track."""
    client.x -= 0.8 * math.sin(client.yaw)
    client.y += 0.8 * math.cos(client.yaw)


def _args(tmp_path, *extra):
    return run_online_real.parse_args(["--sim", "--out", str(tmp_path / "run"), *extra])


def _read_results(tmp_path):
    return json.loads((tmp_path / "run" / "results.json").read_text())


def test_spec_and_task_match_sim_env():
    sim = SpotSimEnv()
    env = SpotHardwareEnv(RecordingClient())
    assert env.spec == sim.spec
    assert env.shield.max_cte_m == sim.shield.max_cte_m == 0.42
    assert env.max_steps_per_lap() == sim.max_steps_per_lap()


def test_prior_lap_time_comparable_to_sim_env():
    seed = 3
    a = run_method(SpotSimEnv(), make_method("prior"), seed=seed, total_laps=3)["laps"]
    b = run_method(SpotHardwareEnv(RecordingClient(seed=seed)), make_method("prior"), seed=seed, total_laps=3)["laps"]
    assert all(l["completed"] for l in a + b)
    t_a, t_b = np.mean([l["lap_time_s"] for l in a]), np.mean([l["lap_time_s"] for l in b])
    assert abs(t_a - t_b) / t_a < 0.01
    cte_a, cte_b = np.mean([l["mean_cte_cm"] for l in a]), np.mean([l["mean_cte_cm"] for l in b])
    assert abs(cte_a - cte_b) < 1.0


def _paced_env(clock, **client_kw):
    client = RecordingClient(**client_kw)
    env = SpotHardwareEnv(client, paced=True, clock=clock.now, sleep=clock.sleep)
    env.start_run(0)
    env.begin_lap()
    return env, client


def test_pacing_holds_grid_and_counts_overrun_without_catch_up():
    clock = FakeClock()
    env, client = _paced_env(clock)
    action = np.array([0.3, 0.0, 0.0])
    sends = []

    # The first tick of a lap is the boundary tick and sends at once.
    env.step(action)
    sends.append(clock.t)
    for compute_s in (0.010, 0.030, 0.049):
        clock.t += compute_s
        env.step(action)
        sends.append(clock.t)
    assert np.allclose(np.diff(sends), 0.05)
    t_on_grid = clock.t

    clock.t += 0.120  # burst overruns the 50 ms tick by 70 ms
    env.step(action)
    assert clock.t == pytest.approx(t_on_grid + 0.120)  # sent at once, no extra sleep

    clock.t += 0.010
    env.step(action)
    assert clock.t == pytest.approx(t_on_grid + 0.120 + 0.050)  # the grid restarts from the late send

    timing, ticks = env.take_lap_log()
    assert timing["ticks"] == 6
    assert timing["overruns"] == 1
    assert timing["max_overrun_ms"] == pytest.approx(70.0, abs=0.01)
    assert timing["max_compute_ms"] == pytest.approx(120.0, abs=0.01)
    assert len(ticks) == 6 and ticks[4]["late_ms"] == pytest.approx(70.0, abs=0.01)
    assert env.take_lap_log()[0]["ticks"] == 0


def test_boundary_gap_reported_apart_and_command_lapse_counted():
    clock = FakeClock()
    env, _ = _paced_env(clock)
    action = np.zeros(3)
    env.step(action)
    clock.t += 0.8  # lap-boundary imitation holding the loop past the 0.45 s command expiry
    env.begin_lap()
    env.step(action)
    timing, _ = env.take_lap_log()
    assert timing["overruns"] == 0
    assert timing["boundary_overrun"] == 1
    assert timing["boundary_gap_ms"] == pytest.approx(800.0, abs=0.01)
    assert timing["command_lapses"] == 1


def test_realtime_pacing_small():
    env = SpotHardwareEnv(RecordingClient(), paced=True)
    env.start_run(0)
    env.begin_lap()
    action = np.array([0.3, 0.0, 0.0])
    t0 = time.perf_counter()
    for _ in range(11):
        env.step(action)
    assert 0.48 <= time.perf_counter() - t0 < 0.8
    assert env.take_lap_log()[0]["overruns"] == 0


def test_unpaced_dry_run_never_sleeps_but_scores_compute():
    clock = FakeClock()
    env = SpotHardwareEnv(RecordingClient(), clock=clock.now, sleep=clock.sleep)
    env.start_run(0)
    env.begin_lap()
    action = np.zeros(3)
    env.step(action)
    clock.t += 0.020
    env.step(action)
    clock.t += 0.060
    env.step(action)
    assert clock.sleeps == []
    timing, _ = env.take_lap_log()
    assert timing["overruns"] == 1
    assert timing["max_overrun_ms"] == pytest.approx(10.0, abs=0.01)


def test_robot_stops_on_breach_before_learner_runs():
    client = RecordingClient()
    env = SpotHardwareEnv(client)
    env.start_run(0)
    env.begin_lap()
    stops_before = client.stops
    _shove(client)
    res = env.step(np.zeros(3))
    assert res["crashed"] and "corridor_cte" in res["crash_reason"]
    assert client.stops == stops_before + 1


class BreaksAfterShove(RecordingClient):
    """Once `broken`, the robot ignores commands and the sim's start-pose snap, so recovery cannot succeed."""

    broken = False

    def send_velocity(self, vx, vy, wz, duration=None):
        if not self.broken:
            super().send_velocity(vx, vy, wz, duration)

    def set_pose(self, x, y, yaw):
        if not self.broken:
            super().set_pose(x, y, yaw)


def _shove_and_break(client):
    _shove(client)
    client.broken = True


def test_failed_recovery_stops_and_raises():
    client = BreaksAfterShove()
    env = SpotHardwareEnv(client)
    env.start_run(0)
    _shove_and_break(client)
    stops_before = client.stops
    with pytest.raises(RecoveryFailed):
        env.recover()
    assert client.stops > stops_before
    assert env.recoveries[-1]["recovered"] is False


def test_missing_tag_refuses_to_walk():
    class NoTag(RecordingClient):
        def detect_fiducial(self, tag_id=None):
            return None

    client = NoTag()
    env = SpotHardwareEnv(client, tag_timeout_s=0.0)
    with pytest.raises(RuntimeError, match="not visible"):
        env.start_run(0)
    assert client.sends == 0


def _tipped_client(tilts, monkeypatch):
    import bosdyn.client.robot_command as rc

    monkeypatch.setattr(rc.RobotCommandBuilder, "selfright_command", staticmethod(lambda: "selfright"), raising=False)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    client = SpotClient.__new__(SpotClient)
    readings = iter(tilts)
    client.get_state = lambda: {"tilt_deg": next(readings)}
    sent = []
    client.command_client = type("C", (), {"robot_command": lambda self, cmd: sent.append(cmd)})()
    return client, sent


def test_upright_robot_is_not_self_righted(monkeypatch):
    pytest.importorskip("bosdyn.client")
    client, sent = _tipped_client([2.0], monkeypatch)
    client._self_right_if_fallen()
    assert sent == []


def test_tipped_robot_self_rights_once_and_fails_loudly(monkeypatch):
    pytest.importorskip("bosdyn.client")
    client, sent = _tipped_client([85.0, 60.0, 5.0], monkeypatch)
    client._self_right_if_fallen()
    assert sent == ["selfright"]
    client, sent = _tipped_client([85.0] + [85.0] * 2000, monkeypatch)
    with pytest.raises(RuntimeError, match="Self-right failed"):
        client._self_right_if_fallen(timeout_s=0.0)
    assert sent == ["selfright"]


def test_missing_tag_walks_back_on_the_saved_frame():
    class TagAtStartOnly(RecordingClient):
        def detect_fiducial(self, tag_id=None):
            return super().detect_fiducial(tag_id) if self.sends > 0 else None

    client = TagAtStartOnly()
    env = SpotHardwareEnv(client, tag_timeout_s=0.0)
    origin = list(env.frame.origin)
    client.set_pose(*env.frame.from_run(1.5, 1.0, 0.5))
    env.resume_origin = origin
    env.start_run(0)
    assert client.sends > 0 and env._at_start()


def test_missing_tag_refuses_a_saved_frame_after_a_reboot_or_far_away():
    class NoTag(RecordingClient):
        def detect_fiducial(self, tag_id=None):
            return None

    client = NoTag()
    env = SpotHardwareEnv(client, tag_timeout_s=0.0)
    env.resume_origin = [100.0, 100.0, 0.0]
    client.set_pose(0.1, 0.1, 0.0)
    with pytest.raises(RuntimeError, match="freshly booted"):
        env.start_run(0)
    client.set_pose(5.0, 5.0, 0.0)
    with pytest.raises(RuntimeError, match="limit"):
        env.start_run(0)
    assert client.sends == 0


def test_full_harness_ours_final_with_crash_and_recovery(tmp_path, monkeypatch):
    # The walk to start and lap 1 of prior warmup take about 750 sends, so send 900 lands early in lap 2.
    client = RecordingClient(seed=0, hooks={900: _shove})
    monkeypatch.setattr(
        run_online_real, "get_env", lambda robot, args: SpotHardwareEnv(client, args.spline_path, args.frame_path)
    )
    code = run_online_real.run(_args(tmp_path, "--laps", "5", "--eval-laps", "0"))
    assert code == 0
    doc = _read_results(tmp_path)
    laps = doc["laps"]
    assert doc["status"] == "completed" and len(laps) == 5
    crashes = [l for l in laps if l["crashed"]]
    assert len(crashes) == 1 and "corridor_cte" in crashes[0]["crash_reason"]
    assert crashes[0]["recoveries"][-1]["recovered"] is True
    assert laps[crashes[0]["lap"]]["completed"] == 1  # the next lap runs after recovery
    assert doc["diagnostics"]["grad_steps"] > 0
    assert laps[3]["mean_authority"] > 0.0  # first ramp lap, gated alpha, imitation done at its boundary
    assert laps[3]["boundary_gap_ms"] > laps[2]["boundary_gap_ms"]

    out = tmp_path / "run"
    assert len(list(out.glob("weights_lap*.npz"))) == 5
    w = np.load(out / "weights_lap0005.npz")
    assert any(k.startswith("learner.actor.") for k in w.files)
    lines = (out / "telemetry.jsonl").read_text().splitlines()
    assert len(lines) == sum(l["ticks"] for l in laps)
    assert json.loads(lines[0])["lap"] == 1
    assert client.releases == 1


def test_results_are_written_every_lap(tmp_path, monkeypatch):
    seen = []
    write = run_online_real.RunLog.write_results

    def spy(self):
        write(self)
        seen.append(len(_read_results(tmp_path)["laps"]))

    monkeypatch.setattr(run_online_real.RunLog, "write_results", spy)
    assert run_online_real.run(_args(tmp_path, "--method", "prior", "--laps", "2")) == 0
    assert [1, 2] == sorted(set(seen) - {0})


@pytest.mark.parametrize("kind", ["exception", "sigint", "sigterm"])
def test_abort_stops_writes_and_releases(tmp_path, monkeypatch, kind):
    def fail(client):
        if kind == "exception":
            raise RuntimeError("rpc died")
        os.kill(os.getpid(), signal.SIGINT if kind == "sigint" else signal.SIGTERM)

    client = RecordingClient(hooks={900: fail})  # inside lap 2
    monkeypatch.setattr(
        run_online_real, "get_env", lambda robot, args: SpotHardwareEnv(client, args.spline_path, args.frame_path)
    )
    previous = signal.getsignal(signal.SIGINT)
    code = run_online_real.run(_args(tmp_path, "--method", "prior", "--laps", "5"))
    assert signal.getsignal(signal.SIGINT) is previous

    doc = _read_results(tmp_path)
    assert code == (1 if kind == "exception" else 130)
    assert doc["status"] == ("error" if kind == "exception" else "interrupted")
    assert len(doc["laps"]) == 1
    assert doc["partial_lap"]["lap"] == 2 and doc["partial_lap"]["ticks"] > 0
    assert client.stops >= 1 and client.releases == 1
    assert not list((tmp_path / "run").glob("*.tmp"))


def test_failed_recovery_through_runner_stops_and_releases(tmp_path, monkeypatch):
    client = BreaksAfterShove(hooks={900: _shove_and_break})
    monkeypatch.setattr(
        run_online_real, "get_env", lambda robot, args: SpotHardwareEnv(client, args.spline_path, args.frame_path)
    )
    assert run_online_real.run(_args(tmp_path, "--method", "prior", "--laps", "5")) == 1
    doc = _read_results(tmp_path)
    assert doc["status"] == "error" and "RecoveryFailed" in doc["reason"]
    assert client.stops >= 1 and client.releases == 1


def test_refuses_existing_out_and_unknown_method(tmp_path):
    args = _args(tmp_path, "--method", "prior", "--laps", "1")
    assert run_online_real.run(args) == 0
    with pytest.raises(SystemExit, match="Resume is not supported"):
        run_online_real.run(args)
    with pytest.raises(SystemExit, match="unknown --method"):
        run_online_real.run(_args(tmp_path / "other", "--method", "nope"))


def test_condition_table_is_imported_not_copied():
    from run_online_sim import OURS_VARIANTS

    assert run_online_real.conditions("all")["ours_final"] == ("ours", OURS_VARIANTS["ours_final"])


def test_rover_branch_is_not_implemented_until_merged():
    try:
        import rl_sim2real.online.rover_real_env  # noqa: F401
    except ImportError:
        with pytest.raises(NotImplementedError):
            run_online_real.get_env("rover", None)
    else:
        pytest.skip("rover env present")


def test_collect_weights_covers_method_shapes():
    ours = make_method("ours")
    from rl_sim2real.online.base import EnvSpec

    spec = EnvSpec(6, 2, 20.0, 10.0, ("v", "w"), (1.0, 1.0), 200)
    ours.begin_run(spec, 0)
    keys = run_online_real.collect_weights(ours)
    for net in ("learner.actor", "learner.critic1", "learner.critic2", "learner.actor_target", "acting"):
        assert any(k.startswith(net + ".") for k in keys)
    assert not any("replay" in k for k in keys)
    assert run_online_real.collect_weights(make_method("prior")) == {}


def test_subprocess_sigint_end_to_end(tmp_path):
    out = tmp_path / "run"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_online_real.py"), "--sim", "--method", "prior",
         "--laps", "100000", "--out", str(out)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
    )
    try:
        first = proc.stdout.readline()
        assert first.startswith("lap   1 alpha=0.000 completed=1"), first
        proc.send_signal(signal.SIGINT)
        rest, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 130, rest
    assert "interrupted: stop sent" in rest
    doc = json.loads((out / "results.json").read_text())
    assert doc["status"] == "interrupted" and len(doc["laps"]) >= 1
