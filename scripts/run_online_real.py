#!/usr/bin/env python3
"""Run one online condition through the shared harness on a real robot, or dry-run it with `--sim`.

Credentials and address come from SPOT_IP, SPOT_USERNAME, and SPOT_PASSWORD in the environment and are
never written to the output. `<out>/` receives, after every lap: `results.json`, `telemetry.jsonl`, and
`weights_lapNNNN.npz`. SIGINT, SIGTERM, and any exception stop the robot, write what exists, then sit
and release.

An env passed to `get_env` must implement the `OnlineEnv` contract. `safe_stop()`, `close()`, `connect()`,
`acquire()`, `take_lap_log()`, and `meta()` are used when present.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Imported first: it pins BLAS to one thread, as in the simulated sweeps, before numpy loads.
from run_online_sim import conditions  # noqa: E402

import numpy as np  # noqa: E402

from rl_sim2real.online.base import OnlineMethod  # noqa: E402
from rl_sim2real.online.harness import TrackBudget, run_method  # noqa: E402
from rl_sim2real.online.methods import make_method  # noqa: E402

RESUME_NOTE = (
    "Resume is not supported: replay and optimizer state are not saved, so a stopped run cannot continue "
    "as the same experiment. Start again with a new --out."
)


def get_env(robot: str, args: argparse.Namespace):
    if robot == "spot":
        from rl_sim2real.online.spot_real_env import SpotHardwareEnv
        from rl_sim2real.spot_real.spot_client import SimSpotFigure8Client, SpotClient

        if args.sim:
            client = SimSpotFigure8Client(control_hz=20.0, seed=args.seed)
        else:
            client = SpotClient(hostname=os.environ.get("SPOT_IP", "192.168.50.3"), control_hz=20.0)
        return SpotHardwareEnv(client, spline_path=args.spline_path, frame_path=args.frame_path)
    if robot == "rover":
        try:
            from rl_sim2real.online.rover_real_env import make_rover_hardware_env
        except ImportError as exc:
            raise NotImplementedError("Rover runner needs rl_sim2real.online.rover_real_env") from exc
        if args.sim:
            raise NotImplementedError("--sim is Spot only; use run_online_sim.py --env rover")
        args.telemetry_path = str(args.out / "telemetry.jsonl")
        args.out.mkdir(parents=True, exist_ok=True)
        return make_rover_hardware_env(args)
    raise ValueError(f"unknown robot {robot!r}")


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def collect_weights(method: OnlineMethod) -> Dict[str, np.ndarray]:
    """Every network's `params` reachable from the method, plus arrays held directly on it (ILC's table)."""
    out: Dict[str, np.ndarray] = {}

    def visit(value: Any, path: str, depth: int) -> None:
        if isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                visit(v, f"{path}.{i}", depth)
        elif isinstance(getattr(value, "params", None), dict):
            for k, v in value.params.items():
                out[f"{path}.{k}"] = np.asarray(v)
        elif depth < 3 and type(value).__module__.startswith("rl_sim2real.") and hasattr(value, "__dict__"):
            for k, v in vars(value).items():
                visit(v, f"{path}.{k}", depth + 1)

    for name, value in vars(method).items():
        if isinstance(value, np.ndarray):
            out[name] = value
        else:
            visit(value, name, 0)
    return out


class RunLog:
    """Everything written to `out_dir`. Each write leaves a complete, readable file."""

    def __init__(self, out_dir: Path, doc: Dict[str, Any]) -> None:
        self.out_dir = out_dir
        self.doc = {**doc, "status": "running", "reason": "", "laps": [], "partial_lap": None, "training_crashes": 0}
        self.write_results()

    def write_results(self) -> None:
        _atomic_write(self.out_dir / "results.json", json.dumps(self.doc, default=float).encode())

    def append_telemetry(self, lap: int, ticks: List[Dict[str, Any]]) -> None:
        with open(self.out_dir / "telemetry.jsonl", "a") as f:
            f.write("".join(json.dumps({"lap": lap, **t}) + "\n" for t in ticks))
            f.flush()
            os.fsync(f.fileno())

    def write_weights(self, lap: int, method: OnlineMethod) -> None:
        weights = collect_weights(method)
        if weights:
            buf = io.BytesIO()
            np.savez(buf, **weights)
            _atomic_write(self.out_dir / f"weights_lap{lap:04d}.npz", buf.getvalue())


class LapCheckpointing(OnlineMethod):
    """Delegates to the method under test and checkpoints in `end_lap`, the harness's only per-lap hook."""

    def __init__(self, inner: OnlineMethod, env: Any, log: RunLog, emit=print) -> None:
        self.inner, self.env, self.log, self.emit = inner, env, log, emit
        self.key, self.citation = inner.key, inner.citation
        self.lap_idx = 0

    def begin_run(self, spec, seed):
        self.inner.begin_run(spec, seed)

    def set_training(self, training):
        if not training:
            # Ticks of a lap cut short by the time limit stay separate from the frozen laps that follow.
            _, ticks = self.take_env_log()
            if ticks:
                self.log.append_telemetry(self.lap_idx, ticks)
        self.inner.set_training(training)

    def begin_lap(self, lap_idx):
        self.lap_idx = int(lap_idx)
        self.inner.begin_lap(lap_idx)

    def context(self):
        return self.inner.context()

    def act(self, obs, a_prior, info):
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
        timing, ticks = self.take_env_log()
        summary.update(timing)  # the harness keeps this same dict, so its result carries the timing too
        self.log.append_telemetry(summary["lap"], ticks)
        self.log.write_weights(summary["lap"], self.inner)
        self.log.doc["laps"].append(summary)
        self.log.doc["training_crashes"] += int(summary["crashed"])
        self.log.doc["env_meta"] = _meta(self.env)
        self.log.write_results()
        self.emit(format_lap(summary), flush=True)

    def take_env_log(self):
        take = getattr(self.env, "take_lap_log", None)
        return take() if take is not None else ({}, [])


def _meta(env: Any) -> Dict[str, Any]:
    meta = getattr(env, "meta", None)
    return meta() if meta is not None else {}


def format_lap(s: Dict[str, Any]) -> str:
    lap_s = "-" if s["lap_time_s"] is None else f"{s['lap_time_s']:.2f}"
    return (
        f"lap {s['lap']:3d} alpha={s['mean_authority']:.3f} completed={s['completed']} lap_s={lap_s} "
        f"wall_s={s.get('wall_lap_s', 0.0):.2f} cte_cm={s['mean_cte_cm']:.2f} overruns={s.get('overruns', 0)} "
        f"max_compute_ms={s.get('max_compute_ms', 0.0):.1f} boundary_ms={s.get('boundary_gap_ms', 0.0):.1f}"
        + (f" crash={s['crash_reason']}" if s["crashed"] else "")
    )


def _raise_interrupt(signum, _frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run an online condition on real hardware.", epilog=RESUME_NOTE)
    p.add_argument("--robot", choices=["spot", "rover"], default="spot")
    p.add_argument("--method", default="r3_actor3e5_spread20", help="condition name from run_online_sim.conditions")
    p.add_argument("--laps", type=int, default=100000, help="lap cap; --time-limit-min normally ends the run first")
    p.add_argument("--time-limit-min", type=float, default=15.0, help="total track time, walking back included")
    p.add_argument("--eval-laps", type=int, default=3, help="frozen laps after the limit, outside the budget")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="new directory for this run")
    p.add_argument("--sim", action="store_true", help="dry run with the simulated client and no sleeping")
    p.add_argument("--auto-go", action="store_true", help="skip the ENTER prompt before taking the lease")
    p.add_argument("--spline-path", type=Path, default=REPO_ROOT / "spot_figure8_results" / "figure8_spline.json")
    p.add_argument("--frame-path", type=Path, default=REPO_ROOT / "spot_figure8_results" / "run_frame.json")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    table = conditions("all")
    if args.method not in table:
        raise SystemExit(f"unknown --method {args.method!r}; choose from {sorted(table)}")
    if not args.sim and not args.auto_go and not sys.stdin.isatty():
        raise SystemExit("Real runs need a terminal for the ENTER prompt, or an explicit --auto-go.")
    if (args.out / "results.json").exists():
        raise SystemExit(f"{args.out} already holds a run. {RESUME_NOTE}")

    key, kwargs = table[args.method]
    env = get_env(args.robot, args)
    method = make_method(key, **kwargs)
    args.out.mkdir(parents=True, exist_ok=True)
    log = RunLog(
        args.out,
        {
            "condition": args.method,
            "method": key,
            "method_kwargs": kwargs,
            "citation": method.citation,
            "robot": args.robot,
            "sim": bool(args.sim),
            "seed": args.seed,
            "total_laps": args.laps,
            "time_limit_min": args.time_limit_min,
            "env_meta": _meta(env),
        },
    )
    wrapped = LapCheckpointing(method, env, log)
    handlers = {s: signal.signal(s, _raise_interrupt) for s in (signal.SIGINT, signal.SIGTERM)}

    code = 0
    status, reason = "completed", ""
    try:
        if hasattr(env, "connect"):
            env.connect()
        if not args.sim and not args.auto_go:
            input("Release tablet control and keep the E-stop in hand. ENTER takes the lease, stands, and walks to start: ")
        if hasattr(env, "acquire"):
            env.acquire()
        dt = 1.0 / env.spec.control_hz
        budget = TrackBudget(args.time_limit_min * 60.0, dt=dt) if args.sim else TrackBudget(args.time_limit_min * 60.0, clock=time.monotonic)
        res = run_method(env, wrapped, seed=args.seed, total_laps=args.laps, budget=budget, final_eval_laps=args.eval_laps)
        _, eval_ticks = wrapped.take_env_log()
        if eval_ticks:
            log.append_telemetry("final_eval", eval_ticks)
        log.doc.update(
            diagnostics=res["diagnostics"], wall_s=res["wall_s"], evals=res["evals"], track_time_s=res["track_time_s"]
        )
    except KeyboardInterrupt as exc:
        status, reason, code = "interrupted", str(exc) or "SIGINT", 130
    except BaseException as exc:  # includes SystemExit from library code: the robot still has to stop
        status, reason, code = "error", f"{type(exc).__name__}: {exc}", 1
        traceback.print_exc()
    finally:
        # A second Ctrl-C must not cut the sit-down short. The E-stop stays available throughout.
        for s in handlers:
            signal.signal(s, signal.SIG_IGN)
        try:
            if hasattr(env, "safe_stop"):
                env.safe_stop()
            print(f"[run_online_real] {status}: stop sent. {reason}", flush=True)
            _finish_log(wrapped, log, status, reason)
        finally:
            try:
                if hasattr(env, "close"):
                    env.close()
            finally:
                for s, h in handlers.items():
                    signal.signal(s, h)
    print(f"[run_online_real] results in {args.out}", flush=True)
    return code


def _finish_log(wrapped: LapCheckpointing, log: RunLog, status: str, reason: str) -> None:
    timing, ticks = wrapped.take_env_log()
    if ticks:
        log.append_telemetry(wrapped.lap_idx, ticks)
        log.doc["partial_lap"] = {"lap": wrapped.lap_idx, **timing}
    if status != "completed":
        try:
            log.doc["diagnostics"] = wrapped.inner.diagnostics()
        except Exception:  # the method may not have started
            log.doc["diagnostics"] = {}
    log.doc["env_meta"] = _meta(wrapped.env)
    log.doc.update(status=status, reason=reason)
    log.write_results()


def main(argv: Optional[List[str]] = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
