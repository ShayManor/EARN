"""Run any `OnlineMethod` on any `OnlineEnv` with identical stepping, safety handling, and metrics."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from rl_sim2real.online.base import OnlineEnv, OnlineMethod, Transition


class TrackBudget:
    """Total track time for a training run, driving and walking back alike.

    With `clock` it reads real time, as on a robot. Without one it charges each tick and adds `recovery_s` per
    crash or timeout, because the simulator recovers instantly.
    """

    def __init__(self, limit_s: float, clock=None, dt: float = 0.05, recovery_s: float = 30.0) -> None:
        self.limit_s, self.clock, self.dt, self.recovery_s = float(limit_s), clock, float(dt), float(recovery_s)
        self.t0 = None if clock is None else clock()
        self.charged_s = 0.0

    def used_s(self) -> float:
        return self.charged_s if self.clock is None else self.clock() - self.t0

    def exhausted(self) -> bool:
        return self.used_s() >= self.limit_s

    def on_tick(self) -> None:
        self.charged_s += self.dt

    def on_recovery(self) -> None:
        self.charged_s += self.recovery_s


def _run_lap(
    env: OnlineEnv,
    method: OnlineMethod,
    lap_idx: int,
    training: bool,
    keep_path: bool,
    budget: Optional[TrackBudget] = None,
) -> Dict[str, Any]:
    env.begin_lap()
    dt = 1.0 / env.spec.control_hz
    prev_action: Optional[np.ndarray] = None
    ctes, speeds, s_dots, tilts, jumps, auths = [], [], [], [], [], []
    fz_errs: List[float] = []
    path: List[List[float]] = []
    crashed, complete, reason = False, False, ""
    steps = 0
    rewards = 0.0
    cap = env.max_steps_per_lap()
    budget_stop = False

    while steps < cap:
        if budget is not None and steps > 0 and budget.exhausted():
            budget_stop = True
            break
        steps += 1
        context = method.context()
        obs = env.observation(context)
        a_prior = env.prior_action()
        info = env.step_info()
        info.update(lap_idx=lap_idx, training=training)
        action = np.clip(np.asarray(method.act(obs, a_prior, info), dtype=np.float64), -1.0, 1.0)
        if action.shape != (env.spec.act_dim,) or not np.all(np.isfinite(action)):
            raise ValueError(f"{method.key} returned invalid action {action!r}")
        auths.append(float(method.authority()))

        jump = 0.0 if prev_action is None else float(np.max(np.abs(action - prev_action)))
        if prev_action is not None:
            jumps.append(jump)
        prev_action = action

        res = env.step(action)
        if budget is not None:
            budget.on_tick()
        m = res["metrics"]
        rewards += float(res["reward"])
        ctes.append(m["cte_cm"])
        speeds.append(m["speed_m_s"])
        s_dots.append(max(0.0, m["s_dot_m_s"]))
        tilts.append(m.get("tilt_deg", 0.0))
        if "fz_err_n" in m:
            fz_errs.append(m["fz_err_n"])
        if keep_path:
            path.append([round(m["x"], 3), round(m["y"], 3)])

        crashed = bool(res["crashed"])
        complete = bool(res["lap_complete"]) and not crashed
        reason = res.get("crash_reason", "")
        if training:
            ended = crashed or complete or steps >= cap
            next_context = method.context()
            method.observe(
                Transition(
                    obs=obs,
                    action=action.copy(),
                    a_prior=np.asarray(a_prior, dtype=np.float64),
                    reward=float(res["reward"]),
                    next_obs=env.observation(next_context),
                    next_a_prior=env.prior_action(),
                    done=crashed,
                    truncated=ended and not crashed,
                    info={**info, "next_s_frac": env.step_info()["s_frac"]},
                )
            )
        if crashed or complete:
            break

    if crashed or not complete:
        # No learner runs here: updates happen only in `observe()`, on driving ticks.
        env.recover()
        if budget is not None and not budget_stop:
            budget.on_recovery()

    arr = np.asarray(ctes, dtype=np.float64)
    out: Dict[str, Any] = {
        "lap": lap_idx,
        "label": method.lap_label(),
        "completed": int(complete),
        "crashed": int(crashed),
        "timed_out": int(not crashed and not complete and not budget_stop),
        "budget_stop": int(budget_stop),
        "crash_reason": reason,
        "steps": steps,
        "time_s": round(steps * dt, 3),
        "lap_time_s": round(steps * dt, 3) if complete else None,
        "mean_speed_m_s": round(float(np.mean(speeds)), 4),
        "mean_s_dot_m_s": round(float(np.mean(s_dots)), 4),
        "mean_cte_cm": round(float(arr.mean()), 3),
        "rmse_cte_cm": round(float(np.sqrt(np.mean(arr ** 2))), 3),
        "p95_cte_cm": round(float(np.percentile(arr, 95)), 3),
        "max_cte_cm": round(float(arr.max()), 3),
        "max_tilt_deg": round(float(np.max(tilts)), 3),
        "mean_action_jump": round(float(np.mean(jumps)), 4) if jumps else 0.0,
        "max_action_jump": round(float(np.max(jumps)), 4) if jumps else 0.0,
        "mean_authority": round(float(np.mean(auths)), 4),
        "return": round(rewards, 3),
    }
    if fz_errs:
        out["mean_fz_err_n"] = round(float(np.mean(fz_errs)), 3)
        out["max_fz_err_n"] = round(float(np.max(fz_errs)), 3)
    if keep_path:
        out["path"] = path
    return out


def run_method(
    env: OnlineEnv,
    method: OnlineMethod,
    seed: int,
    total_laps: int,
    eval_at_laps: Sequence[int] = (),
    eval_laps: int = 3,
    budget: Optional[TrackBudget] = None,
    final_eval_laps: int = 0,
    first_lap: int = 1,
    restored: bool = False,
) -> Dict[str, Any]:
    """Train for `total_laps` laps, pausing at each `eval_at_laps` for frozen deterministic evaluation.

    With `budget`, training stops the moment the track time runs out, even mid-lap. `final_eval_laps` then run
    frozen and outside the budget. A lap cut short is not a failure, so `end_lap` does not see it.

    `restored=True` continues a method loaded from a checkpoint at `first_lap`, keeping its learner and replay.
    """
    t0 = time.perf_counter()
    env.start_run(seed)
    if not restored:
        method.begin_run(env.spec, seed)
    laps: List[Dict[str, Any]] = []
    evals: Dict[str, List[Dict[str, Any]]] = {}

    for lap_idx in range(int(first_lap), int(total_laps) + 1):
        if budget is not None and budget.exhausted():
            break
        method.set_training(True)
        method.begin_lap(lap_idx)
        summary = _run_lap(env, method, lap_idx, training=True, keep_path=False, budget=budget)
        laps.append(summary)
        if summary["budget_stop"]:
            break
        method.end_lap(summary)
        if lap_idx in eval_at_laps:
            method.set_training(False)
            evals[str(lap_idx)] = [
                _run_lap(env, method, lap_idx, training=False, keep_path=(i == 0)) for i in range(eval_laps)
            ]
            method.set_training(True)

    if final_eval_laps > 0:
        method.set_training(False)
        evals["final"] = [
            _run_lap(env, method, int(total_laps), training=False, keep_path=(i == 0)) for i in range(final_eval_laps)
        ]

    return {
        "method": method.key,
        "citation": method.citation,
        "seed": int(seed),
        "total_laps": int(total_laps),
        "laps": laps,
        "evals": evals,
        "training_crashes": int(sum(l["crashed"] for l in laps)),
        "track_time_s": None if budget is None else round(budget.used_s(), 2),
        "diagnostics": method.diagnostics(),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
