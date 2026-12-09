#!/usr/bin/env python3
"""Run every Spot or Wave Rover experiment in a row, by laps, resuming after any restart or battery swap.

Re-running the same command continues where it stopped. Finished runs are skipped. An unfinished run reloads
its learner, replay, and RNG from the end of its last completed lap; only the lap in progress is repeated.

Every lap records its wall time including the walk back, so `track_time_s` can be cut at any budget later.
No learning happens during a walk back. Stop cleanly at the next lap with `touch <out>/STOP`.

    python3 scripts/run_spot_suite.py --out /mnt/data/spot_suite --spline-path ... --frame-path ...
    python3 scripts/run_spot_suite.py --out /tmp/x --sim --laps 6      # dry run, no robot
    python3 scripts/run_spot_suite.py --out /tmp/x --list              # print the plan and stop
    python3 scripts/run_spot_suite.py --robot rover --out ~/rover_suite --core-only --auto-go
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import queue
import signal
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_online_sim import conditions  # noqa: E402  (pins BLAS to one thread before numpy loads)

from rl_sim2real.online.base import OnlineMethod  # noqa: E402
from rl_sim2real.online.harness import run_method  # noqa: E402
from rl_sim2real.online.methods import make_method  # noqa: E402
from rl_sim2real.online.spot_real_env import SpotHardwareEnv  # noqa: E402

SEEDS = (42, 142, 242)
SWEEP_SPEEDS = (0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.50)
CLEAN_SWEEP_SPEEDS = (0.85, 1.00, 1.15, 1.30, 1.50)
OURS = "r3_actor3e5_spread20"
# Far above any lap count here, so these replays never wrap and the smaller size changes nothing.
REPLAY_CAP = 60000
# Track time charged per crash in the penalized total. Measured wall time is recorded separately.
CRASH_PENALTY_S = 30.0
ROVER_SWEEP_UV = (0.51, 0.58, 0.65, 0.72, 0.79, 0.86, 0.93, 1.00)


class NoClient:
    """The rover has no client session: each run's env opens and closes the devices itself."""

    def connect(self):
        pass

    def acquire(self):
        pass

    def stop(self):
        pass

    def release(self):
        pass


def plan(laps: int, seeds=SEEDS, include_extra: bool = True, robot: str = "spot", with_wsrl: bool = False) -> List[Dict[str, Any]]:
    """Ordered so stopping early leaves the most useful set: every method on seed 1 before any seed 2."""
    runs: List[Dict[str, Any]] = []
    for s in seeds:
        if robot == "rover":
            # max_duty 0.49 is what the earlier speed sweep used; the other runs keep the env default.
            for uv in ROVER_SWEEP_UV:
                runs.append(dict(id=f"sweep_uv{round(uv * 100):03d}_seed{s}", kind="prior", cond="prior", seed=s, laps=2, evals=0, env=dict(prior_uv=uv, max_duty=0.49)))
            continue
        for v in SWEEP_SPEEDS:
            runs.append(dict(id=f"sweep_v{round(v * 100):03d}_seed{s}", kind="prior", cond="prior", seed=s, laps=2, evals=0, env=dict(v_target_m_s=v)))
    for s in seeds:
        runs.append(dict(id=f"ours_seed{s}", kind="train", cond=OURS, seed=s, laps=laps, evals=3, env={}))
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            runs.append(dict(id=f"dial_a{round(a * 100):03d}_seed{s}", kind="dial", cond=OURS, seed=s, laps=0, evals=2, env={}, alpha=a, source=f"ours_seed{s}"))
        runs.append(dict(id=f"dflf_seed{s}", kind="train", cond="dflf_edge", seed=s, laps=laps, evals=3, env={}))
        runs.append(dict(id=f"cheq_seed{s}", kind="train", cond="cheq_edge", seed=s, laps=laps, evals=3, env={}))
        # ILC converges by about lap 8 in simulation and never changes speed, so 20 laps is enough.
        runs.append(dict(id=f"ilc_seed{s}", kind="train", cond="ilc", seed=s, laps=min(laps, 20), evals=3, env={}))
        runs.append(dict(id=f"relaxed_seed{s}", kind="train", cond="relaxed_td3bc", seed=s, laps=laps, evals=3, env={}))
        runs.append(dict(id=f"ibrl_seed{s}", kind="train", cond="ibrl", seed=s, laps=laps, evals=3, env={}))
        if with_wsrl:
            runs.append(dict(id=f"wsrl_seed{s}", kind="train", cond="wsrl_edge", seed=s, laps=laps, evals=3, env={}))
    # Alpha-start sweep: 15 laps to learn, alpha starts after `w` prior laps and reaches 1 by lap 15. Ends first.
    for s in seeds if robot == "spot" else ():
        for w in (0, 10, 3, 5, 1):
            runs.append(dict(id=f"alpha_w{w:02d}_seed{s}", kind="train", cond=OURS, seed=s, laps=15, evals=1, env={}, method_kw=dict(warmup_laps=w, ramp_laps=15 - w)))
    if include_extra:
        for s in seeds if robot == "spot" else ():
            for v in CLEAN_SWEEP_SPEEDS:
                runs.append(dict(id=f"cleansweep_v{round(v * 100):03d}_seed{s}", kind="prior", cond="prior", seed=s, laps=2, evals=0, env=dict(v_target_m_s=v, clean_prior=True)))
        for s in seeds:
            for name, kw in (("sync_hard", dict(sync_mode="continuous_hard")), ("sync_polyak", dict(sync_mode="continuous_polyak")), ("warm0", dict(warmup_laps=0)), ("warm1", dict(warmup_laps=1)), ("warm5", dict(warmup_laps=5))):
                runs.append(dict(id=f"{name}_seed{s}", kind="train", cond=OURS, seed=s, laps=laps, evals=3, env={}, method_kw=kw))
    return runs


def _atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Writer:
    """Writes on a background thread, so saving never holds up the 20 Hz loop at a lap boundary.

    Jobs run in order, so a checkpoint is never ahead of the telemetry and results written before it.
    """

    def __init__(self) -> None:
        self.q: "queue.Queue" = queue.Queue()
        self.errors: List[str] = []
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            job = self.q.get()
            try:
                job()
            except Exception as exc:  # disk errors must be reported, not lost
                self.errors.append(repr(exc))
                print(f"[suite] WRITE FAILED: {exc!r}", flush=True)
            self.q.task_done()

    def put(self, job) -> None:
        self.q.put(job)

    def flush(self) -> None:
        self.q.join()


class StopRequested(Exception):
    pass


class Progress:
    """Prints one bar line every few seconds, whatever the robot is doing, so a `tail -f` is never silent."""

    WIDTH = 24
    DEFAULT_LAP_S = 25.0

    def __init__(self, runs: List[Dict[str, Any]], is_done, every_s: float = 5.0) -> None:
        self.runs, self.every_s = runs, float(every_s)
        self.total = sum(r["laps"] + r["evals"] for r in runs) or 1
        self.done_laps = sum(r["laps"] + r["evals"] for r in runs if is_done(r))
        self.done_runs = sum(1 for r in runs if is_done(r))
        self.run: Optional[Dict[str, Any]] = None
        self.lap, self.s_frac, self.battery, self.current_laps = 0, 0.0, None, 0
        self.t0 = time.monotonic()
        self.last_act = 0.0
        self.session_laps = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def begin_run(self, run: Dict[str, Any], first_lap: int = 1) -> None:
        self.run, self.lap, self.s_frac, self.current_laps = run, 0, 0.0, max(0, first_lap - 1)

    def end_run(self) -> None:
        if self.run is not None:
            self.done_laps += self.run["laps"] + self.run["evals"]
            self.done_runs += 1
        self.run, self.current_laps = None, 0

    def on_act(self, lap: int, s_frac: float, battery=None) -> None:
        self.lap, self.s_frac, self.last_act = lap, s_frac, time.monotonic()
        if battery is not None:
            self.battery = battery

    def on_lap_end(self, battery) -> None:
        self.battery = battery
        self.current_laps += 1
        self.session_laps += 1
        self.s_frac = 0.0
        print(self.line(), flush=True)

    def line(self) -> str:
        finished = self.done_laps + self.current_laps
        frac = min(1.0, (finished + self.s_frac) / self.total)
        fill = int(round(frac * self.WIDTH))
        elapsed = time.monotonic() - self.t0
        lap_s = elapsed / self.session_laps if self.session_laps >= 3 else self.DEFAULT_LAP_S
        left = (self.total - finished) * lap_s
        where = "between runs"
        if self.run is not None:
            moving = time.monotonic() - self.last_act < 1.5
            state = f"{self.s_frac * 100:3.0f}% of lap" if moving else "walking back or stopped"
            where = f"{self.run['id']} lap {self.lap}/{self.run['laps']} {state}"
        battery = "?" if self.battery is None else f"{self.battery:.0f}%"
        return (
            f"[{'#' * fill}{'-' * (self.WIDTH - fill)}] {frac * 100:3.0f}% | run {self.done_runs + 1}/{len(self.runs)} | {where} | "
            f"used {elapsed / 60:.1f} min | ~{left / 60:.0f} min left | batt {battery}"
        )

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            print(self.line(), flush=True)


class RunRecorder(OnlineMethod):
    """Delegates to the method under test, and at each lap end records timing and saves a resumable state."""

    def __init__(self, inner, env, run_dir: Path, doc: Dict[str, Any], writer: Writer, args, session: int, progress=None) -> None:
        self.progress = progress
        self.inner, self.env, self.dir, self.doc, self.writer, self.args = inner, env, run_dir, doc, writer, args
        self.session = session
        self.key, self.citation = inner.key, inner.citation
        self.lap_idx = 0
        self.t_lap = None

    def begin_run(self, spec, seed):
        self.inner.begin_run(spec, seed)

    def set_training(self, training):
        self.inner.set_training(training)

    def begin_lap(self, lap_idx):
        self.lap_idx = int(lap_idx)
        self.t_lap = time.monotonic()
        self.inner.begin_lap(lap_idx)

    def context(self):
        return self.inner.context()

    def act(self, obs, a_prior, info):
        if self.progress is not None:
            self.progress.on_act(info["lap_idx"], info["s_frac"], _battery(self.env))
        return self.inner.act(obs, a_prior, info)

    def authority(self):
        return self.inner.authority()

    def observe(self, t):
        self.inner.observe(t)

    def lap_label(self):
        return self.inner.lap_label()

    def diagnostics(self):
        return self.inner.diagnostics()

    def end_lap(self, summary):
        self.inner.end_lap(summary)
        timing, ticks = _take_log(self.env)
        wall = time.monotonic() - self.t_lap
        self.doc["track_time_s"] = round(self.doc.get("track_time_s", 0.0) + wall, 3)
        battery = _battery(self.env)
        summary.update(timing)
        self.doc["penalized_time_s"] = round(self.doc.get("penalized_time_s", 0.0) + summary["time_s"] + CRASH_PENALTY_S * int(summary["crashed"]), 3)
        summary.update(wall_with_recovery_s=round(wall, 3), track_time_s=self.doc["track_time_s"], penalized_time_s=self.doc["penalized_time_s"], session=self.session, battery_pct=battery)
        self.doc["laps"].append(summary)
        self.doc["training_crashes"] = self.doc.get("training_crashes", 0) + int(summary["crashed"])
        state = pickle.dumps({"method": self.inner, "next_lap": self.lap_idx + 1, "doc": self.doc}, protocol=4)
        results = json.dumps(self.doc, default=float).encode()
        lines = "".join(json.dumps({"session": self.session, "lap": self.lap_idx, **t}) + "\n" for t in ticks)
        self.writer.put(lambda d=self.dir, r=results, l=lines, st=state: _save_lap(d, r, l, st))
        if hasattr(self.env, "frame"):
            origin = json.dumps(list(self.env.frame.origin)).encode()
            self.writer.put(lambda p=self.args.out / "last_frame.json", o=origin: _atomic(p, o))
        print(_line(self.doc["id"], summary, battery), flush=True)
        if self.progress is not None:
            self.progress.on_lap_end(battery)
        _check_stop(self.args, battery)


def _save_lap(d: Path, results: bytes, lines: str, state: bytes) -> None:
    with open(d / "telemetry.jsonl", "a") as f:
        f.write(lines)
        f.flush()
        os.fsync(f.fileno())
    _atomic(d / "results.json", results)
    _atomic(d / "state.pkl", state)


def _take_log(env):
    take = getattr(env, "take_lap_log", None)
    return take() if take is not None else ({}, [])


def _battery(env) -> Optional[float]:
    state = getattr(env, "state", None) or {}
    if not isinstance(state, dict):
        return None
    value = state.get("battery")
    return None if value is None else float(value)


def _line(run_id: str, s: Dict[str, Any], battery) -> str:
    lap_s = "crash" if s["crashed"] else ("-" if s["lap_time_s"] is None else f"{s['lap_time_s']:.1f}s")
    return (
        f"{run_id} lap {s['lap']:3d} {lap_s} cte={s['mean_cte_cm']:.1f}cm alpha={s['mean_authority']:.2f} "
        f"track={s['track_time_s'] / 60:.1f}min overruns={s.get('overruns', 0)} batt={battery}"
    )


def _check_stop(args, battery) -> None:
    if (args.out / "STOP").exists():
        raise StopRequested("STOP file present")
    if not args.sim and battery is not None and battery <= args.min_battery:
        raise StopRequested(f"battery {battery:.0f}% is at or below {args.min_battery:.0f}%: swap it, then re-run")


def _load_state(run_dir: Path) -> Optional[Dict[str, Any]]:
    path = run_dir / "state.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _last_origin(out: Path, doc: Dict[str, Any]) -> Optional[List[float]]:
    path = out / "last_frame.json"
    if path.exists():
        return json.loads(path.read_text())
    origins = [r["frame_origin"] for lap in doc.get("laps", []) for r in lap.get("recoveries", [])]
    return origins[-1] if origins else None


def _make_inner(run: Dict[str, Any], table):
    key, kwargs = table[run["cond"]]
    method = make_method(key, **{**kwargs, **run.get("method_kw", {})})
    for name in ("BUFFER", "BUFFER_SIZE", "REPLAY_CAPACITY", "REPLAY_SIZE", "CAPACITY"):
        if getattr(type(method), name, 0) > REPLAY_CAP:
            setattr(method, name, REPLAY_CAP)
    if getattr(method, "replay_size", 0) > REPLAY_CAP:
        method.replay_size = REPLAY_CAP
    return key, method


def make_env(run: Dict[str, Any], client, args, run_dir: Path, hardware_factory=None):
    if args.robot == "spot":
        return SpotHardwareEnv(client, args.spline_path, args.frame_path, **run["env"])
    from rl_sim2real.online.rover_real_env import make_rover_hardware_env

    env_kw = {"max_duty": args.max_duty, **run["env"]} if args.max_duty is not None else run["env"]
    env_args = SimpleNamespace(telemetry_path=str(run_dir / "rover_ticks.jsonl"), **env_kw)
    return make_rover_hardware_env(env_args, hardware=None if hardware_factory is None else hardware_factory())


def execute(run: Dict[str, Any], client, args, table, writer: Writer, hardware_factory=None, progress=None) -> None:
    run_dir = args.out / "runs" / run["id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(run, client, args, run_dir, hardware_factory)
    try:
        _execute(run, env, args, table, writer, run_dir, progress)
    finally:
        if args.robot == "rover":
            env.close()  # stops the motors and frees the serial port and camera for the next run


def _execute(run: Dict[str, Any], env, args, table, writer: Writer, run_dir: Path, progress=None) -> None:
    restored, first_lap = False, 1
    saved = _load_state(run_dir)
    if run["kind"] == "dial":
        source = _load_state(args.out / "runs" / run["source"])
        if source is None:
            print(f"[suite] skip {run['id']}: no trained policy from {run['source']}", flush=True)
            return
        method = source["method"]
        method.fixed_alpha = run["alpha"]
        doc = dict(id=run["id"], plan=run, status="running", laps=[], sessions=[], source=run["source"])
        restored = True
    elif saved is not None:
        method, doc, first_lap = saved["method"], saved["doc"], saved["next_lap"]
        restored = True
        print(f"[suite] resuming {run['id']} at lap {first_lap}", flush=True)
    else:
        key, method = _make_inner(run, table)
        doc = dict(id=run["id"], plan=run, method=key, citation=method.citation, status="running", laps=[], sessions=[])
    if hasattr(env, "resume_origin"):
        env.resume_origin = _last_origin(args.out, doc)
    if hasattr(env, "reward_mode"):
        doc["reward_mode"] = env.reward_mode
    if getattr(args, "max_duty", None) is not None:
        doc["max_duty"] = args.max_duty
    doc.setdefault("sessions", []).append(dict(started=datetime.now().isoformat(timespec="seconds"), first_lap=first_lap))
    session = len(doc["sessions"])
    if progress is not None:
        progress.begin_run(run, first_lap)
    rec = RunRecorder(method, env, run_dir, doc, writer, args, session, progress)
    t0 = time.monotonic()
    try:
        res = run_method(
            env, rec, seed=run["seed"], total_laps=run["laps"], final_eval_laps=run["evals"],
            first_lap=first_lap, restored=restored,
        )
    finally:
        doc["sessions"][-1].update(ended=datetime.now().isoformat(timespec="seconds"), wall_s=round(time.monotonic() - t0, 2))
    doc.update(status="completed", evals=res["evals"], diagnostics=res["diagnostics"], env_meta=env.meta() if hasattr(env, "meta") else {})
    _, ticks = _take_log(env)
    results = json.dumps(doc, default=float).encode()
    lines = "".join(json.dumps({"session": session, "lap": "final_eval", **t}) + "\n" for t in ticks)
    state = None if run["kind"] != "train" else pickle.dumps({"method": rec.inner, "next_lap": run["laps"] + 1, "doc": doc}, protocol=4)

    def job(d=run_dir, r=results, l=lines, st=state):
        with open(d / "telemetry.jsonl", "a") as f:
            f.write(l)
            f.flush()
            os.fsync(f.fileno())
        if st is not None:
            _atomic(d / "state.pkl", st)
        _atomic(d / "results.json", r)
        _atomic(d / "DONE", b"done\n")

    writer.put(job)
    writer.flush()
    if progress is not None:
        progress.end_run()
    print(f"[suite] finished {run['id']}: track {doc.get('track_time_s', 0.0) / 60:.1f} min, crashes {doc.get('training_crashes', 0)}", flush=True)


def _laps_saved(args, runs) -> int:
    total = 0
    for r in runs:
        try:
            total += len(json.loads((args.out / "runs" / r["id"] / "results.json").read_text()).get("laps", []))
        except (OSError, ValueError):
            pass
    return total


def is_done(args, run) -> bool:
    return (args.out / "runs" / run["id"] / "DONE").exists()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--robot", choices=["spot", "rover"], default="spot")
    p.add_argument("--laps", type=int, default=75, help="training laps per learning run")
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    p.add_argument("--core-only", action="store_true", help="skip the clean prior sweep and the ablations")
    p.add_argument("--with-wsrl", action="store_true", help="add WSRL; on the Jetson it misses nearly every 20 Hz tick")
    p.add_argument("--only", nargs="*", default=None, help="run ids containing any of these strings")
    p.add_argument("--sim", action="store_true", help="dry run with the simulated client and no sleeping")
    p.add_argument("--list", action="store_true", help="print the plan and exit")
    p.add_argument("--auto-go", action="store_true", help="skip the ENTER prompt before taking the lease")
    p.add_argument("--min-battery", type=float, default=8.0, help="stop at a lap end at or below this percent")
    p.add_argument("--max-duty", type=float, default=None, help="rover top wheel command; the env default is 0.38")
    p.add_argument("--keep-going", type=int, default=0, help="restart a run after this many faults in a row with no new lap")
    p.add_argument("--retry-wait-s", type=float, default=30.0, help="wait before restarting after a fault")
    p.add_argument("--spline-path", type=Path, default=REPO_ROOT / "spot_figure8_results" / "figure8_spline.json")
    p.add_argument("--frame-path", type=Path, default=REPO_ROOT / "spot_figure8_results" / "run_frame.json")
    return p.parse_args(argv)


def _raise_interrupt(signum, _frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def make_client(args):
    if args.robot == "rover":
        if args.sim:
            raise SystemExit("--sim is Spot only here; use run_online_sim.py --env rover")
        return NoClient()
    from rl_sim2real.spot_real.spot_client import SimSpotFigure8Client, SpotClient

    if args.sim:
        return SimSpotFigure8Client(control_hz=20.0, seed=args.seeds[0])
    return SpotClient(hostname=os.environ.get("SPOT_IP", "192.168.50.3"), control_hz=20.0)


def main(argv=None, client=None, hardware_factory=None) -> int:
    args = parse_args(argv)
    runs = plan(args.laps, tuple(args.seeds), include_extra=not args.core_only, robot=args.robot, with_wsrl=args.with_wsrl)
    if args.only:
        runs = [r for r in runs if any(o in r["id"] for o in args.only)]
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in runs if not is_done(args, r)]
    print(f"[suite] {len(runs)} runs planned, {len(runs) - len(todo)} already finished, {len(todo)} to do", flush=True)
    if args.list:
        for r in runs:
            print(f"  {'done' if is_done(args, r) else 'todo'}  {r['id']}  laps={r['laps']}+{r['evals']}", flush=True)
        return 0
    if (args.out / "STOP").exists():
        (args.out / "STOP").unlink()
    if not args.sim and not args.auto_go and not sys.stdin.isatty():
        raise SystemExit("Real runs need a terminal for the ENTER prompt, or an explicit --auto-go.")

    table = conditions("all")
    writer = Writer()
    progress = Progress(runs, lambda r: is_done(args, r))
    progress.start()
    if hardware_factory is not None:
        client = NoClient()
    client = client if client is not None else make_client(args)
    handlers = {s: signal.signal(s, _raise_interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    code, status = 0, "all planned runs finished"
    try:
        client.connect()
        if not args.sim and not args.auto_go:
            input("Keep the stop within reach. ENTER starts the robot: ")
        client.acquire()
        faults, laps_at_fault = 0, -1
        while True:
            try:
                for r in [x for x in todo if not is_done(args, x)]:
                    print(f"[suite] starting {r['id']}", flush=True)
                    execute(r, client, args, table, writer, hardware_factory, progress)
                break
            except (StopRequested, KeyboardInterrupt):
                raise
            except Exception as exc:
                writer.flush()
                laps = _laps_saved(args, todo)
                faults = 1 if laps > laps_at_fault else faults + 1
                laps_at_fault = laps
                if faults > args.keep_going:
                    raise
                print(f"[suite] {type(exc).__name__}: {exc}. Fault {faults}/{args.keep_going} since the last lap, retrying in {args.retry_wait_s:.0f} s", flush=True)
                traceback.print_exc()
                time.sleep(args.retry_wait_s)
    except StopRequested as exc:
        status = f"stopped cleanly: {exc}"
    except KeyboardInterrupt as exc:
        code, status = 130, f"interrupted: {exc}"
    except BaseException as exc:  # battery death, RPC loss, recovery failure: the robot still has to stop
        code, status = 1, f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        progress.stop()
        for s in handlers:
            signal.signal(s, signal.SIG_IGN)
        for action in (client.stop, writer.flush, client.release):
            try:
                action()
            except Exception as exc:  # after power loss the robot calls fail; saved data is already on disk
                print(f"[suite] {getattr(action, '__name__', action)} failed: {exc!r}", flush=True)
        for s, h in handlers.items():
            signal.signal(s, h)
    print(f"[suite] {status}. Saved in {args.out}. Same command resumes.", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
