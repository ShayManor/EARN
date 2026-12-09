#!/usr/bin/env python3
"""Run online methods through the shared harness in simulation, one JSON per (condition, seed).

Completed runs are skipped, so an interrupted sweep resumes by re-running the same command.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

METHODS = ["prior", "ilc", "dflf", "dflf_e2e", "cheq", "relaxed_td3bc", "jsrl", "ibrl", "wsrl", "ours"]
OURS_VARIANTS = {
    "ours_hw_w2r2": dict(warmup_laps=2, ramp_laps=2),
    "ours_slow_w3r10": dict(warmup_laps=3, ramp_laps=10),
    "ours_il_w2r2": dict(warmup_laps=2, ramp_laps=2, il_epochs=80),
    "ours_il_w3r15": dict(warmup_laps=3, ramp_laps=15, il_epochs=80),
    "ours_final": dict(
        warmup_laps=3, ramp_laps=15, il_epochs=80, gated_alpha=True,
        gamma=0.995, batch_size=256, grad_steps=8, actor_lr=1e-4, policy_delay=2,
    ),
    # Same update budget spread over ticks, with no blocking imitation pause, for the 50 ms hardware tick.
    "ours_hw_il": dict(
        warmup_laps=3, ramp_laps=15, il_epochs=80, gated_alpha=True, update_every=1,
        gamma=0.995, batch_size=256, grad_steps=2, actor_lr=1e-4, policy_delay=2,
    ),
    "ours_hw": dict(
        warmup_laps=3, ramp_laps=15, gated_alpha=True, update_every=1,
        gamma=0.995, batch_size=256, grad_steps=2, actor_lr=1e-4, policy_delay=2,
    ),
}
ABLATIONS = {
    "sync_hard": dict(warmup_laps=2, ramp_laps=2, sync_mode="continuous_hard"),
    "sync_polyak": dict(warmup_laps=2, ramp_laps=2, sync_mode="continuous_polyak"),
    "warm0": dict(warmup_laps=0, ramp_laps=2),
    "warm1": dict(warmup_laps=1, ramp_laps=2),
    "warm3": dict(warmup_laps=3, ramp_laps=2),
    "warm5": dict(warmup_laps=5, ramp_laps=2),
}


HW = OURS_VARIANTS["ours_hw_il"]
ROUND3 = {
    "r3_actor3e5": dict(HW, actor_lr=3e-5),
    "r3_actor3e5_delay4": dict(HW, actor_lr=3e-5, policy_delay=4),
    "r3_tau005": dict(HW, tau=0.005),
    "r3_ramp25": dict(HW, ramp_laps=25),
    "r3_actor3e5_ramp25": dict(HW, actor_lr=3e-5, ramp_laps=25),
    "r3_progress": dict(HW, reward_mode="progress"),
    "r3_progress_actor3e5": dict(HW, reward_mode="progress", actor_lr=3e-5),
    "r3_phase052": dict(HW, sync_phase=0.52),
    "r3_actor3e5_spread10": dict(HW, actor_lr=3e-5, crash_spread_steps=10),
    "r3_actor3e5_spread20": dict(HW, actor_lr=3e-5, crash_spread_steps=20),
    "r3_actor3e5_spread40": dict(HW, actor_lr=3e-5, crash_spread_steps=40),
    "r3_s20_lr1e4": dict(HW, crash_spread_steps=20),
    "r3_s20_ramp8": dict(HW, actor_lr=3e-5, crash_spread_steps=20, ramp_laps=8),
    "r3_s20_ramp5": dict(HW, actor_lr=3e-5, crash_spread_steps=20, ramp_laps=5),
    "r3_actor3e5_latch": dict(HW, actor_lr=3e-5, latch_full_alpha=True),
    "r3_actor3e5_latch_spread10": dict(HW, actor_lr=3e-5, latch_full_alpha=True, crash_spread_steps=10),
}


def conditions(group):
    out = {}
    if group == "round3":
        return {k: ("ours", kw) for k, kw in ROUND3.items()}
    if group in ("main", "all"):
        for m in METHODS:
            if m != "ours":
                out[m] = (m, {})
        for k, kw in OURS_VARIANTS.items():
            out[k] = ("ours", kw)
        out["dflf_edge"] = ("dflf", dict(hidden=(128, 128)))
        out["dflf_edge_shared"] = ("dflf", dict(hidden=(128, 128), shared_reward=True))
        out["wsrl_edge"] = ("wsrl", dict(edge=True))
        out["cheq_utd1"] = ("cheq", dict(utd=1))  # the paper's other variant; UTD-20 cannot hold a 50 ms tick
        # Same online parameter count as Ours (57,121 vs 56,708), at the paper's UTD-1, to fit the hardware tick.
        out["cheq_edge"] = ("cheq", dict(hidden_dims=(88, 88), utd=1))
        # Paper UTD 20 takes 300-500 ms per tick on the Jetson; UTD 2 is the most that nearly fits 20 Hz.
        out["cheq_edge"] = ("cheq", dict(utd=2, hidden_dims=(128, 128)))
        out["ibrl_no_dropout"] = ("ibrl", dict(dropout=0.0))
    if group in ("ablation", "all"):
        for k, kw in ABLATIONS.items():
            out[k] = ("ours", kw)
    if group == "all":
        out.update({k: ("ours", kw) for k, kw in ROUND3.items()})
    return out


def run_one(env_name, cond, key, kwargs, seed, laps, eval_at, env_kwargs, out_path, limit_min=None):
    from rl_sim2real.online.harness import TrackBudget, run_method
    from rl_sim2real.online.methods import make_method

    if ":" in env_name:
        import importlib

        mod, cls = env_name.split(":")
        Env = getattr(importlib.import_module(mod), cls)
    elif env_name == "spot":
        from rl_sim2real.online.envs import SpotSimEnv as Env
    else:
        from rl_sim2real.online.rover_env import RoverSimEnv as Env
    env = Env(**env_kwargs)
    budget = None if limit_min is None else TrackBudget(limit_min * 60.0, dt=1.0 / env.spec.control_hz)
    res = run_method(
        env, make_method(key, **kwargs), seed=seed, total_laps=laps, eval_at_laps=eval_at,
        budget=budget, final_eval_laps=3 if budget is not None else 0,
    )
    res.update(condition=cond, env=env_name, env_kwargs=env_kwargs, method_kwargs=kwargs)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(out_path)
    return cond, seed, res["wall_s"], res["training_crashes"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="spot", help="spot, rover, or module:Class of an OnlineEnv")
    p.add_argument("--env-kwargs", default=None, help="JSON constructor arguments for the env")
    p.add_argument("--conds", default=None, help="JSON file mapping condition to [method_key, kwargs]; replaces --group")
    p.add_argument("--out-name", default=None, help="result subdirectory, default --env")
    p.add_argument("--group", choices=["main", "ablation", "round3", "all"], default="main")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--laps", type=int, default=30)
    p.add_argument("--eval-at", type=int, nargs="*", default=[6, 30])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="results/rerun_sim")
    p.add_argument("--tag", default="base")
    p.add_argument("--no-jump-disturbance", action="store_true")
    p.add_argument("--rover-reward", choices=["hardware", "turn_progress"], default=None)
    p.add_argument("--time-limit-min", type=float, default=None, help="stop training at this much track time")
    a = p.parse_args()

    env_kwargs = {"jump_disturbance": False} if a.no_jump_disturbance else {}
    if a.rover_reward:
        env_kwargs["reward_mode"] = a.rover_reward
    if a.env_kwargs:
        env_kwargs.update(json.loads(a.env_kwargs))
    out_dir = REPO_ROOT / a.out / (a.out_name or a.env) / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = {k: tuple(v) for k, v in json.loads(Path(a.conds).read_text()).items()} if a.conds else conditions(a.group)
    if a.only:
        conds = {k: v for k, v in conds.items() if k in a.only}

    jobs = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for cond, (key, kw) in conds.items():
            for seed in range(a.seed_start, a.seed_start + a.seeds):
                path = out_dir / f"{cond}_seed{seed}.json"
                if path.exists():
                    continue
                jobs.append(ex.submit(run_one, a.env, cond, key, kw, seed, a.laps, tuple(a.eval_at), env_kwargs, path, a.time_limit_min))
        print(f"{len(jobs)} runs queued", flush=True)
        failed = 0
        for f in as_completed(jobs):
            try:
                c, s, w, cr = f.result()
                print(f"done {c} seed{s} wall={w:.0f}s crashes={cr}", flush=True)
            except Exception:
                failed += 1
                traceback.print_exc()
    print(f"finished, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
