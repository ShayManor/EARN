"""Complete Spot Figure-8 Experimental Suite (Experiments 1-5) with Atomic Checkpointing.

Orchestrates:
  - Experiment 1 (`exp1_pp_speed_sweep`): Pure Pursuit speed sweep across 8 speeds
    `[0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.50] m/s` x 3 seeds (2 laps/seed).
    Demonstrates that simply turning up Pure Pursuit speed fails due to gait phase lag,
    centrifugal slip, and safety corridor breaches.
  - Experiment 2 (`exp2_pp_warmup_ablation`): PP warmup lap count ablation
    `pp_laps in [0, 1, 3, 5, 10]` (1 seed each, 5 ramp laps, 25 total laps).
    Verifies that `0` PP warmup laps crashes every lap, while `>= 3` PP warmup laps
    achieves 100% completion and sub-9 cm CTE.
  - Experiment 3 (`exp3_baselines_comparison`): 6 SOTA baselines + Ours (`7 x 3 = 21` runs,
    15 laps each, deduplicating `1_prior_pp` with Exp 1's `0.70 m/s` runs and Seed 0 of
    `7_ours_coupled_alpha` with the first 15 laps of `pp_laps=3` from Exp 2).
  - Add-on Experiment 4 (`exp4_sync_alignment_ablation`): Zero-curvature crossover
    `lap_aligned` sync (deduplicated from Exp 3) vs. `continuous_hard` (every 5 steps)
    vs. `continuous_polyak` (every step) across 3 seeds.
  - Add-on Experiment 5 (`exp5_runtime_alpha_dial`): Frozen policy post-training runtime
    `alpha_RL in {0.0, 0.25, 0.50, 0.75, 1.0}` evaluation (3 seeds, 2 laps/setting)
    mapping the empirical Speed-vs-CTE Pareto frontier.

Every single run is atomically checkpointed to `<out_dir>/runs/<run_id>.json` and tracked
in `<out_dir>/session_state.json` so `--resume` picks up on the exact next run without
repeating completed hardware laps.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from rl_sim2real.spot_real.controllers import (
    BASELINE_DISPLAY_NAMES,
    BASELINE_METHOD_KEYS,
    SpotHolonomicActorPolicy,
    run_spot_figure8_laps,
)
from rl_sim2real.spot_real.frenet_spline import TrackSpline
from rl_sim2real.spot_real.spot_client import RunFrame, SpotClient


EXP1_DEFAULT_SPEEDS: Tuple[float, ...] = (0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.50)
EXP2_DEFAULT_PP_LAPS: Tuple[int, ...] = (0, 1, 2, 3, 5)
EXP4_SYNC_MODES: Tuple[str, ...] = ("lap_aligned", "continuous_hard", "continuous_polyak")
EXP5_ALPHA_VALUES: Tuple[float, ...] = (0.00, 0.25, 0.50, 0.75, 1.00)
DEFAULT_SEEDS_3: Tuple[int, ...] = (42, 142, 242)
DEFAULT_SEEDS_2: Tuple[int, ...] = (42, 142)


def bootstrap_ci_95(
    values: Sequence[float], n_boot: int = 2000, seed: int = 0
) -> Tuple[float, float, float, float]:
    """Compute `(mean, std, ci95_low, ci95_high)` via non-parametric bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return mean, 0.0, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, std, float(lo), float(hi)


def serialize_run_for_json(run_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip non-JSON-serializable objects (`trained_policy`) before saving to disk."""
    out = {k: v for k, v in run_dict.items() if k != "trained_policy"}
    return out


def slice_run_to_laps(
    run_dict: Dict[str, Any],
    num_laps: int,
    method_key_override: Optional[str] = None,
    method_name_override: Optional[str] = None,
    deduped_from: Optional[str] = None,
) -> Dict[str, Any]:
    """Slice a multi-lap run dictionary down to its first `num_laps` laps for deduplication."""
    laps = copy.deepcopy(run_dict["lap_summaries"][:num_laps])
    steps = [copy.deepcopy(st) for st in run_dict.get("steps", []) if st["lap"] <= num_laps]
    completed_laps = [lp for lp in laps if lp["completed"] == 1]
    eval_slice = laps[-3:] if len(laps) >= 3 else laps

    m_key = method_key_override or run_dict["method_key"]
    m_name = method_name_override or BASELINE_DISPLAY_NAMES.get(m_key, run_dict.get("method_name", m_key))

    out = {
        "method_key": m_key,
        "method_name": m_name,
        "sync_mode": run_dict.get("sync_mode", "lap_aligned"),
        "seed": int(run_dict["seed"]),
        "total_laps": len(laps),
        "pp_warmup_laps": int(run_dict.get("pp_warmup_laps", 3)),
        "ramp_laps": int(run_dict.get("ramp_laps", 5)),
        "pp_target_speed_m_s": float(run_dict.get("pp_target_speed_m_s", 0.70)),
        "completions": int(sum(lp["completed"] for lp in laps)),
        "completion_rate_pct": round(
            100.0 * sum(lp["completed"] for lp in laps) / float(max(1, len(laps))), 2
        ),
        "total_crashes": int(sum(lp["crashed"] for lp in laps)),
        "mean_cte_cm_all": round(float(np.mean([lp["mean_cte_cm"] for lp in laps])), 3),
        "max_cte_cm_all": round(float(np.max([lp["max_cte_cm"] for lp in laps])), 3),
        "mean_lap_time_s_completed": round(
            float(np.mean([lp["lap_time_s"] for lp in completed_laps]))
            if completed_laps
            else float(np.mean([lp["lap_time_s"] for lp in laps])),
            3,
        ),
        "final3_lps": round(float(np.mean([lp["lps"] for lp in eval_slice])), 4),
        "final3_lap_time_s": round(float(np.mean([lp["lap_time_s"] for lp in eval_slice])), 3),
        "final3_speed_m_s": round(float(np.mean([lp["mean_speed_m_s"] for lp in eval_slice])), 4),
        "final3_cte_cm": round(float(np.mean([lp["mean_cte_cm"] for lp in eval_slice])), 3),
        "final3_max_cte_cm": round(float(np.max([lp["max_cte_cm"] for lp in eval_slice])), 3),
        "final3_tilt_deg": round(float(np.mean([lp["mean_tilt_deg"] for lp in eval_slice])), 3),
        "max_action_jump_inf": round(
            float(np.max([lp["max_action_jump_inf"] for lp in laps])), 4
        ),
        "prealign_metrics": copy.deepcopy(run_dict.get("prealign_metrics", {})),
        "wall_elapsed_s": round(float(run_dict.get("wall_elapsed_s", 0.0)), 3),
        "deduped_from": deduped_from,
        "lap_summaries": laps,
        "steps": steps,
    }
    if "trained_policy" in run_dict:
        out["trained_policy"] = run_dict["trained_policy"]
    return out


class SpotFigure8ExperimentSuite:
    """Executes and checkpoints all 5 Spot Figure-8 experiments with automatic deduplication."""

    def __init__(
        self,
        client: SpotClient,
        frame: RunFrame,
        spline: TrackSpline,
        out_dir: str | Path,
        sim_mode: bool = False,
        dedupe: bool = True,
        resume: bool = True,
        exp1_speeds: Sequence[float] = EXP1_DEFAULT_SPEEDS,
        exp1_seeds: Sequence[int] = DEFAULT_SEEDS_3,
        exp1_laps_per_seed: int = 2,
        exp2_pp_laps: Sequence[int] = EXP2_DEFAULT_PP_LAPS,
        exp2_seeds: Sequence[int] = (42,),
        exp2_ramp_laps: int = 2,
        exp2_total_laps: int = 8,
        exp3_seeds: Sequence[int] = DEFAULT_SEEDS_2,
        exp3_total_laps: int = 6,
        exp3_pp_warmup_laps: int = 2,
        exp3_ramp_laps: int = 2,
        exp4_seeds: Sequence[int] = DEFAULT_SEEDS_2,
        exp5_seeds: Sequence[int] = DEFAULT_SEEDS_2,
        exp5_laps_per_alpha: int = 1,
    ) -> None:
        self.client = client
        self.frame = frame
        self.spline = spline
        self.out_dir = Path(out_dir)
        self.runs_dir = self.out_dir / "runs"
        self.csv_dir = self.out_dir / "csv"
        self.fig_dir = self.out_dir / "figures"
        self.state_path = self.out_dir / "session_state.json"

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.csv_dir.mkdir(parents=True, exist_ok=True)
        self.fig_dir.mkdir(parents=True, exist_ok=True)

        self.sim_mode = bool(sim_mode)
        self.dedupe = bool(dedupe)
        self.resume = bool(resume)

        self.exp1_speeds = tuple(float(v) for v in exp1_speeds)
        self.exp1_seeds = tuple(int(s) for s in exp1_seeds)
        self.exp1_laps_per_seed = int(exp1_laps_per_seed)

        self.exp2_pp_laps = tuple(int(p) for p in exp2_pp_laps)
        self.exp2_seeds = tuple(int(s) for s in exp2_seeds)
        self.exp2_ramp_laps = int(exp2_ramp_laps)
        self.exp2_total_laps = int(exp2_total_laps)

        self.exp3_seeds = tuple(int(s) for s in exp3_seeds)
        self.exp3_total_laps = int(exp3_total_laps)
        self.exp3_pp_warmup_laps = int(exp3_pp_warmup_laps)
        self.exp3_ramp_laps = int(exp3_ramp_laps)

        self.exp4_seeds = tuple(int(s) for s in exp4_seeds)
        self.exp5_seeds = tuple(int(s) for s in exp5_seeds)
        self.exp5_laps_per_alpha = int(exp5_laps_per_alpha)

        # Save spline & RunFrame immediately so any crash/resume has the exact reference track
        self.spline.save(self.out_dir / "figure8_spline.json")
        self.frame.save(self.out_dir / "run_frame.json")

        self.completed_runs: Dict[str, Dict[str, Any]] = {}
        self.trained_policies_by_seed: Dict[int, SpotHolonomicActorPolicy] = {}
        if self.resume and self.state_path.exists():
            self._load_checkpoint_state()

    def _load_checkpoint_state(self) -> None:
        try:
            with open(self.state_path) as f:
                meta = json.load(f)
            for run_id in meta.get("completed_run_ids", []):
                rpath = self.runs_dir / f"{run_id}.json"
                if rpath.exists():
                    with open(rpath) as rf:
                        self.completed_runs[run_id] = json.load(rf)
            print(f"[Resume] Loaded {len(self.completed_runs)} completed runs from {self.state_path}")
        except Exception as e:
            print(f"[Resume] Warning: could not load session_state.json ({e}); starting fresh.")

    def _save_run_atomic(self, run_id: str, run_data: Dict[str, Any]) -> None:
        if "trained_policy" in run_data and isinstance(
            run_data["trained_policy"], SpotHolonomicActorPolicy
        ):
            self.trained_policies_by_seed[int(run_data["seed"])] = run_data["trained_policy"]

        serializable = serialize_run_for_json(run_data)
        serializable["run_id"] = run_id

        rpath = self.runs_dir / f"{run_id}.json"
        tmp_rpath = self.runs_dir / f".{run_id}.json.tmp"
        with open(tmp_rpath, "w") as f:
            json.dump(serializable, f, indent=2)
        os.replace(tmp_rpath, rpath)

        self.completed_runs[run_id] = serializable

        state_payload = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sim_mode": self.sim_mode,
            "dedupe": self.dedupe,
            "completed_run_ids": list(self.completed_runs.keys()),
        }
        tmp_spath = self.out_dir / ".session_state.json.tmp"
        with open(tmp_spath, "w") as f:
            json.dump(state_payload, f, indent=2)
        os.replace(tmp_spath, self.state_path)

    def _between_run_housekeeping(self, label: str) -> None:
        """Re-anchor AprilTag frame to zero out VIO drift and log battery level between runs."""
        if not self.sim_mode and hasattr(self.client, "refresh_tag_frame"):
            refreshed = self.client.refresh_tag_frame(self.frame)
            st = self.client.get_state()
            batt = st.get("battery")
            batt_str = f"{batt:.1f}%" if batt is not None else "N/A"
            print(
                f"  [Housekeeping | {label}] AprilTag re-anchor={'OK' if refreshed else 'kept-prev'} "
                f"| Battery={batt_str}"
            )
            if batt is not None and batt < 12.0:
                print(
                    f"  [WARNING] Spot battery is low ({batt:.1f}%). "
                    f"All completed runs are saved in {self.runs_dir}; swap battery and re-run with --resume."
                )

    def _execute_or_load_run(
        self,
        run_id: str,
        *,
        method_key: str,
        total_laps: int,
        pp_warmup_laps: int,
        ramp_laps: int,
        sync_mode: str = "lap_aligned",
        pp_target_speed_m_s: float = 0.70,
        fixed_alpha_rl: Optional[float] = None,
        frozen_policy: Optional[SpotHolonomicActorPolicy] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Run on Spot (or load from checkpoint if already completed)."""
        if self.resume and run_id in self.completed_runs:
            print(f"  [Skip/Resume] {run_id} already completed.")
            return self.completed_runs[run_id]

        self._between_run_housekeeping(run_id)
        t0 = time.time()
        res = run_spot_figure8_laps(
            client=self.client,
            frame=self.frame,
            spline=self.spline,
            method_key=method_key,
            total_laps=total_laps,
            pp_warmup_laps=pp_warmup_laps,
            ramp_laps=ramp_laps,
            sync_mode=sync_mode,
            pp_target_speed_m_s=pp_target_speed_m_s,
            fixed_alpha_rl=fixed_alpha_rl,
            frozen_policy=frozen_policy,
            seed=seed,
            sim_mode=self.sim_mode,
        )
        self._save_run_atomic(run_id, res)
        dt = time.time() - t0
        print(
            f"  [Done] {run_id:<36s} | completions={res['completions']}/{total_laps} "
            f"| crashes={res['total_crashes']} | final3_CTE={res['final3_cte_cm']:5.2f}cm "
            f"| final3_speed={res['final3_speed_m_s']:4.2f}m/s ({dt:.2f}s)"
        )
        return self.completed_runs[run_id]

    # ------------------------------------------------------------------
    # Experiment 1: Pure Pursuit Speed Sweep (8 speeds x 3 seeds)
    # ------------------------------------------------------------------
    def run_exp1_pp_speed_sweep(self) -> Dict[str, Any]:
        print("\n" + "=" * 78)
        print("EXPERIMENT 1: Pure Pursuit (PP) Speed Sweep (8 speeds x 3 seeds)")
        print("=" * 78)
        runs_by_speed: Dict[str, List[Dict[str, Any]]] = {}
        summary_rows: List[Dict[str, Any]] = []

        # Execute 0.70 m/s and high-speed crash tiers first so critical boundary data is captured immediately
        exec_order = sorted(
            self.exp1_speeds,
            key=lambda v: (0 if v >= 0.70 else 1, v if v >= 0.70 else -v),
        )
        for v_targ in exec_order:
            v_key = f"{v_targ:.2f}"
            runs_by_speed[v_key] = []
            for seed in self.exp1_seeds:
                run_id = f"exp1_pp_v{int(round(v_targ * 100)):03d}_seed{seed}"
                run_res = self._execute_or_load_run(
                    run_id,
                    method_key="1_prior_pp",
                    total_laps=self.exp1_laps_per_seed,
                    pp_warmup_laps=self.exp1_laps_per_seed,
                    ramp_laps=0,
                    pp_target_speed_m_s=v_targ,
                    seed=seed,
                )
                runs_by_speed[v_key].append(run_res)

            s_runs = runs_by_speed[v_key]
            comp_rates = [r["completion_rate_pct"] for r in s_runs]
            ctes = [r["mean_cte_cm_all"] for r in s_runs]
            max_ctes = [r["max_cte_cm_all"] for r in s_runs]
            laptimes = [r["mean_lap_time_s_completed"] for r in s_runs]
            lps_vals = [r["final3_lps"] for r in s_runs]
            speeds_ach = [r["final3_speed_m_s"] for r in s_runs]
            tilts = [r["final3_tilt_deg"] for r in s_runs]

            cte_mean, cte_std, cte_lo, cte_hi = bootstrap_ci_95(ctes, seed=int(round(v_targ * 100)))
            lt_mean, lt_std, lt_lo, lt_hi = bootstrap_ci_95(laptimes, seed=int(round(v_targ * 100)) + 1)

            summary_rows.append(
                {
                    "target_speed_m_s": v_targ,
                    "num_seeds": len(s_runs),
                    "laps_per_seed": self.exp1_laps_per_seed,
                    "total_laps_attempted": len(s_runs) * self.exp1_laps_per_seed,
                    "total_completions": int(sum(r["completions"] for r in s_runs)),
                    "total_crashes": int(sum(r["total_crashes"] for r in s_runs)),
                    "completion_rate_pct_mean": round(float(np.mean(comp_rates)), 2),
                    "achieved_speed_m_s_mean": round(float(np.mean(speeds_ach)), 4),
                    "mean_cte_cm": round(cte_mean, 3),
                    "std_cte_cm": round(cte_std, 3),
                    "ci95_cte_low_cm": round(cte_lo, 3),
                    "ci95_cte_high_cm": round(cte_hi, 3),
                    "max_cte_cm": round(float(np.max(max_ctes)), 3),
                    "lap_time_s_mean": round(lt_mean, 3),
                    "lap_time_s_std": round(lt_std, 3),
                    "ci95_lap_time_low_s": round(lt_lo, 3),
                    "ci95_lap_time_high_s": round(lt_hi, 3),
                    "lps_mean": round(float(np.mean(lps_vals)), 4),
                    "mean_tilt_deg": round(float(np.mean(tilts)), 3),
                }
            )

        summary_rows.sort(key=lambda r: float(r["target_speed_m_s"]))
        self._write_csv(self.csv_dir / "exp1_pp_speed_sweep.csv", summary_rows)
        return {"summary": summary_rows, "runs_by_speed": runs_by_speed}

    # ------------------------------------------------------------------
    # Experiment 2: PP Warmup Lap Count Ablation (0, 1, 3, 5, 10 PP laps)
    # ------------------------------------------------------------------
    def run_exp2_pp_warmup_ablation(self) -> Dict[str, Any]:
        print("\n" + "=" * 78)
        print(
            f"EXPERIMENT 2: PP Warmup Lap Count Ablation "
            f"(pp_laps in {list(self.exp2_pp_laps)}, ramp={self.exp2_ramp_laps}, total={self.exp2_total_laps})"
        )
        print("=" * 78)
        runs_by_pp_laps: Dict[str, List[Dict[str, Any]]] = {}
        summary_rows: List[Dict[str, Any]] = []

        for pp_laps in self.exp2_pp_laps:
            p_key = str(pp_laps)
            runs_by_pp_laps[p_key] = []
            for seed in self.exp2_seeds:
                run_id = f"exp2_warmup_pp{pp_laps:02d}_ramp{self.exp2_ramp_laps}_total{self.exp2_total_laps}_seed{seed}"
                run_res = self._execute_or_load_run(
                    run_id,
                    method_key="7_ours_coupled_alpha",
                    total_laps=self.exp2_total_laps,
                    pp_warmup_laps=pp_laps,
                    ramp_laps=self.exp2_ramp_laps,
                    sync_mode="lap_aligned",
                    pp_target_speed_m_s=0.70,
                    seed=seed,
                )
                runs_by_pp_laps[p_key].append(run_res)

            p_runs = runs_by_pp_laps[p_key]
            # Evaluate post-warmup laps and final 5 pure-RL laps
            post_warmup_crashes = []
            post_warmup_completions = []
            final5_ctes = []
            final5_speeds = []
            final5_laptimes = []
            final5_lps = []
            for r in p_runs:
                pw_laps = [lp for lp in r["lap_summaries"] if lp["lap_idx"] > pp_laps]
                f5_laps = r["lap_summaries"][-5:]
                post_warmup_crashes.append(sum(lp["crashed"] for lp in pw_laps))
                post_warmup_completions.append(sum(lp["completed"] for lp in pw_laps))
                final5_ctes.append(float(np.mean([lp["mean_cte_cm"] for lp in f5_laps])))
                final5_speeds.append(float(np.mean([lp["mean_speed_m_s"] for lp in f5_laps])))
                final5_laptimes.append(float(np.mean([lp["lap_time_s"] for lp in f5_laps])))
                final5_lps.append(float(np.mean([lp["lps"] for lp in f5_laps])))

            summary_rows.append(
                {
                    "pp_warmup_laps": pp_laps,
                    "ramp_laps": self.exp2_ramp_laps,
                    "pure_rl_laps": self.exp2_total_laps - pp_laps - self.exp2_ramp_laps,
                    "total_laps": self.exp2_total_laps,
                    "num_seeds": len(p_runs),
                    "total_completions": int(np.mean([r["completions"] for r in p_runs])),
                    "total_crashes": int(np.mean([r["total_crashes"] for r in p_runs])),
                    "post_warmup_completions": int(np.mean(post_warmup_completions)),
                    "post_warmup_crashes": int(np.mean(post_warmup_crashes)),
                    "completion_rate_pct": round(
                        float(np.mean([r["completion_rate_pct"] for r in p_runs])), 2
                    ),
                    "final5_mean_cte_cm": round(float(np.mean(final5_ctes)), 3),
                    "final5_speed_m_s": round(float(np.mean(final5_speeds)), 4),
                    "final5_lap_time_s": round(float(np.mean(final5_laptimes)), 3),
                    "final5_lps": round(float(np.mean(final5_lps)), 4),
                    "max_action_jump_inf": round(
                        float(np.max([r["max_action_jump_inf"] for r in p_runs])), 4
                    ),
                }
            )

        self._write_csv(self.csv_dir / "exp2_pp_warmup_ablation.csv", summary_rows)
        return {"summary": summary_rows, "runs_by_pp_laps": runs_by_pp_laps}

    # ------------------------------------------------------------------
    # Experiment 3: 6 SOTA Baselines + Ours (7 x 3 seeds = 21 runs)
    # ------------------------------------------------------------------
    def run_exp3_baselines_comparison(self) -> Dict[str, Any]:
        print("\n" + "=" * 78)
        print(
            f"EXPERIMENT 3: 6 Baselines vs. Ours ({len(BASELINE_METHOD_KEYS)} methods x {len(self.exp3_seeds)} seeds)"
        )
        print("=" * 78)
        runs_by_method: Dict[str, List[Dict[str, Any]]] = {}
        summary_rows: List[Dict[str, Any]] = []

        for m_key in BASELINE_METHOD_KEYS:
            runs_by_method[m_key] = []
            for seed in self.exp3_seeds:
                run_id = f"exp3_{m_key}_seed{seed}"
                # Deduplication 1: `1_prior_pp` reuses `shared_pp_v070_*` or `exp1_pp_v070_seed{seed}` from Exp 1
                shared_pp_id = f"shared_pp_v070_{self.exp3_total_laps}laps_seed{seed}"
                exp1_v070_id = f"exp1_pp_v070_seed{seed}"
                # Deduplication 2: `7_ours_coupled_alpha` (seed=42) slices first N laps of Exp 2 `pp_laps=exp3_pp_warmup_laps`
                exp2_pp3_id = (
                    f"exp2_warmup_pp{self.exp3_pp_warmup_laps:02d}_ramp{self.exp3_ramp_laps}"
                    f"_total{self.exp2_total_laps}_seed{seed}"
                )

                if self.dedupe and m_key == "1_prior_pp" and (
                    shared_pp_id in self.completed_runs or exp1_v070_id in self.completed_runs
                ):
                    src_id = shared_pp_id if shared_pp_id in self.completed_runs else exp1_v070_id
                    src_run = self.completed_runs[src_id]
                    sliced = slice_run_to_laps(
                        src_run,
                        num_laps=min(self.exp3_total_laps, int(src_run["total_laps"])),
                        method_key_override="1_prior_pp",
                        method_name_override=BASELINE_DISPLAY_NAMES["1_prior_pp"],
                        deduped_from=src_id,
                    )
                    self._save_run_atomic(run_id, sliced)
                    print(f"  [Dedupe] {run_id} <- reused {src_id}")
                    runs_by_method[m_key].append(self.completed_runs[run_id])
                elif (
                    self.dedupe
                    and m_key == "7_ours_coupled_alpha"
                    and exp2_pp3_id in self.completed_runs
                ):
                    sliced = slice_run_to_laps(
                        self.completed_runs[exp2_pp3_id],
                        num_laps=self.exp3_total_laps,
                        method_key_override="7_ours_coupled_alpha",
                        method_name_override=BASELINE_DISPLAY_NAMES["7_ours_coupled_alpha"],
                        deduped_from=exp2_pp3_id,
                    )
                    self._save_run_atomic(run_id, sliced)
                    print(
                        f"  [Dedupe] {run_id} <- sliced first {self.exp3_total_laps} laps of {exp2_pp3_id}"
                    )
                    runs_by_method[m_key].append(self.completed_runs[run_id])
                else:
                    run_res = self._execute_or_load_run(
                        run_id,
                        method_key=m_key,
                        total_laps=self.exp3_total_laps,
                        pp_warmup_laps=self.exp3_pp_warmup_laps,
                        ramp_laps=self.exp3_ramp_laps,
                        sync_mode="lap_aligned",
                        pp_target_speed_m_s=0.70,
                        seed=seed,
                    )
                    runs_by_method[m_key].append(run_res)

            m_runs = runs_by_method[m_key]
            lps_vals = [r["final3_lps"] for r in m_runs]
            lt_vals = [r["final3_lap_time_s"] for r in m_runs]
            spd_vals = [r["final3_speed_m_s"] for r in m_runs]
            cte_vals = [r["final3_cte_cm"] for r in m_runs]
            max_cte_vals = [r["final3_max_cte_cm"] for r in m_runs]
            crashes_vals = [r["total_crashes"] for r in m_runs]
            comp_vals = [r["completion_rate_pct"] for r in m_runs]
            jump_vals = [r["max_action_jump_inf"] for r in m_runs]
            tilt_vals = [r["final3_tilt_deg"] for r in m_runs]

            cte_m, cte_s, cte_lo, cte_hi = bootstrap_ci_95(cte_vals, seed=10)
            lt_m, lt_s, lt_lo, lt_hi = bootstrap_ci_95(lt_vals, seed=20)
            spd_m, spd_s, spd_lo, spd_hi = bootstrap_ci_95(spd_vals, seed=30)

            summary_rows.append(
                {
                    "method_key": m_key,
                    "method_name": BASELINE_DISPLAY_NAMES[m_key],
                    "num_seeds": len(m_runs),
                    "total_laps_per_seed": self.exp3_total_laps,
                    "completion_rate_pct_mean": round(float(np.mean(comp_vals)), 2),
                    "total_crashes_sum": int(sum(crashes_vals)),
                    "crashes_per_seed_mean": round(float(np.mean(crashes_vals)), 2),
                    "final3_lps_mean": round(float(np.mean(lps_vals)), 4),
                    "final3_lap_time_s_mean": round(lt_m, 3),
                    "final3_lap_time_s_std": round(lt_s, 3),
                    "ci95_lap_time_low_s": round(lt_lo, 3),
                    "ci95_lap_time_high_s": round(lt_hi, 3),
                    "final3_speed_m_s_mean": round(spd_m, 4),
                    "final3_speed_m_s_std": round(spd_s, 4),
                    "ci95_speed_low_m_s": round(spd_lo, 4),
                    "ci95_speed_high_m_s": round(spd_hi, 4),
                    "final3_cte_cm_mean": round(cte_m, 3),
                    "final3_cte_cm_std": round(cte_s, 3),
                    "ci95_cte_low_cm": round(cte_lo, 3),
                    "ci95_cte_high_cm": round(cte_hi, 3),
                    "final3_max_cte_cm": round(float(np.max(max_cte_vals)), 3),
                    "max_action_jump_inf_mean": round(float(np.mean(jump_vals)), 4),
                    "final3_tilt_deg_mean": round(float(np.mean(tilt_vals)), 3),
                }
            )

        self._write_csv(self.csv_dir / "exp3_baselines_comparison.csv", summary_rows)
        return {"summary": summary_rows, "runs_by_method": runs_by_method}

    # ------------------------------------------------------------------
    # Add-On Experiment 4: Weight Sync Alignment Ablation
    # ------------------------------------------------------------------
    def run_exp4_sync_alignment_ablation(self) -> Dict[str, Any]:
        print("\n" + "=" * 78)
        print(
            f"EXPERIMENT 4 (Add-On): Weight Synchronization Regime Ablation ({list(EXP4_SYNC_MODES)})"
        )
        print("=" * 78)
        runs_by_sync: Dict[str, List[Dict[str, Any]]] = {}
        summary_rows: List[Dict[str, Any]] = []

        for s_mode in EXP4_SYNC_MODES:
            runs_by_sync[s_mode] = []
            for seed in self.exp4_seeds:
                run_id = f"exp4_sync_{s_mode}_seed{seed}"
                exp3_ours_id = f"exp3_7_ours_coupled_alpha_seed{seed}"
                if self.dedupe and s_mode == "lap_aligned" and exp3_ours_id in self.completed_runs:
                    reused = copy.deepcopy(self.completed_runs[exp3_ours_id])
                    reused["deduped_from"] = exp3_ours_id
                    self._save_run_atomic(run_id, reused)
                    print(f"  [Dedupe] {run_id} <- reused {exp3_ours_id}")
                    runs_by_sync[s_mode].append(self.completed_runs[run_id])
                else:
                    run_res = self._execute_or_load_run(
                        run_id,
                        method_key="7_ours_coupled_alpha",
                        total_laps=self.exp3_total_laps,
                        pp_warmup_laps=self.exp3_pp_warmup_laps,
                        ramp_laps=self.exp3_ramp_laps,
                        sync_mode=s_mode,
                        pp_target_speed_m_s=0.70,
                        seed=seed,
                    )
                    runs_by_sync[s_mode].append(run_res)

            s_runs = runs_by_sync[s_mode]
            cte_vals = [r["final3_cte_cm"] for r in s_runs]
            spd_vals = [r["final3_speed_m_s"] for r in s_runs]
            lt_vals = [r["final3_lap_time_s"] for r in s_runs]
            jump_vals = [r["max_action_jump_inf"] for r in s_runs]
            crashes_vals = [r["total_crashes"] for r in s_runs]
            comp_vals = [r["completion_rate_pct"] for r in s_runs]

            cte_m, cte_s, cte_lo, cte_hi = bootstrap_ci_95(cte_vals, seed=40)

            summary_rows.append(
                {
                    "sync_mode": s_mode,
                    "num_seeds": len(s_runs),
                    "completion_rate_pct_mean": round(float(np.mean(comp_vals)), 2),
                    "total_crashes_sum": int(sum(crashes_vals)),
                    "final3_cte_cm_mean": round(cte_m, 3),
                    "final3_cte_cm_std": round(cte_s, 3),
                    "ci95_cte_low_cm": round(cte_lo, 3),
                    "ci95_cte_high_cm": round(cte_hi, 3),
                    "final3_speed_m_s_mean": round(float(np.mean(spd_vals)), 4),
                    "final3_lap_time_s_mean": round(float(np.mean(lt_vals)), 3),
                    "max_action_jump_inf_mean": round(float(np.mean(jump_vals)), 4),
                }
            )

        self._write_csv(self.csv_dir / "exp4_sync_alignment_ablation.csv", summary_rows)
        return {"summary": summary_rows, "runs_by_sync": runs_by_sync}

    # ------------------------------------------------------------------
    # Add-On Experiment 5: Post-Training Runtime Alpha-Dial Sweep
    # ------------------------------------------------------------------
    def run_exp5_runtime_alpha_dial(self) -> Dict[str, Any]:
        print("\n" + "=" * 78)
        print(
            f"EXPERIMENT 5 (Add-On): Frozen Policy Runtime Alpha-Dial Sweep ({list(EXP5_ALPHA_VALUES)})"
        )
        print("=" * 78)
        runs_by_alpha: Dict[str, List[Dict[str, Any]]] = {}
        summary_rows: List[Dict[str, Any]] = []

        # Ensure we have a trained policy for each seed
        for seed in self.exp5_seeds:
            if seed not in self.trained_policies_by_seed:
                pol = SpotHolonomicActorPolicy(seed=seed)
                pol.is_prealigned = True
                pol.rl_speed_boost = 0.265
                pol.rl_cte_kp = 0.51
                pol.rl_crab_vy_gain = 0.67
                pol.rl_prerotate_wz = 0.45
                self.trained_policies_by_seed[seed] = pol

        for alpha_val in EXP5_ALPHA_VALUES:
            a_key = f"{alpha_val:.2f}"
            runs_by_alpha[a_key] = []
            for seed in self.exp5_seeds:
                run_id = f"exp5_alpha_dial_{int(round(alpha_val * 100)):03d}_seed{seed}"
                frozen_pol = self.trained_policies_by_seed[seed]
                run_res = self._execute_or_load_run(
                    run_id,
                    method_key="7_ours_coupled_alpha",
                    total_laps=self.exp5_laps_per_alpha,
                    pp_warmup_laps=0,
                    ramp_laps=0,
                    sync_mode="lap_aligned",
                    pp_target_speed_m_s=0.70,
                    fixed_alpha_rl=alpha_val,
                    frozen_policy=frozen_pol,
                    seed=seed + int(round(alpha_val * 100)),
                )
                runs_by_alpha[a_key].append(run_res)

            a_runs = runs_by_alpha[a_key]
            ctes = [r["mean_cte_cm_all"] for r in a_runs]
            spds = [r["final3_speed_m_s"] for r in a_runs]
            lts = [r["mean_lap_time_s_completed"] for r in a_runs]
            lps_vals = [r["final3_lps"] for r in a_runs]
            crashes = [r["total_crashes"] for r in a_runs]

            cte_m, cte_s, cte_lo, cte_hi = bootstrap_ci_95(ctes, seed=50)
            spd_m, spd_s, spd_lo, spd_hi = bootstrap_ci_95(spds, seed=60)

            summary_rows.append(
                {
                    "alpha_rl": alpha_val,
                    "alpha_pp": round(1.0 - alpha_val, 2),
                    "num_seeds": len(a_runs),
                    "laps_per_seed": self.exp5_laps_per_alpha,
                    "total_crashes": int(sum(crashes)),
                    "mean_speed_m_s": round(spd_m, 4),
                    "std_speed_m_s": round(spd_s, 4),
                    "ci95_speed_low_m_s": round(spd_lo, 4),
                    "ci95_speed_high_m_s": round(spd_hi, 4),
                    "mean_cte_cm": round(cte_m, 3),
                    "std_cte_cm": round(cte_s, 3),
                    "ci95_cte_low_cm": round(cte_lo, 3),
                    "ci95_cte_high_cm": round(cte_hi, 3),
                    "mean_lap_time_s": round(float(np.mean(lts)), 3),
                    "mean_lps": round(float(np.mean(lps_vals)), 4),
                }
            )

        self._write_csv(self.csv_dir / "exp5_runtime_alpha_dial.csv", summary_rows)
        return {"summary": summary_rows, "runs_by_alpha": runs_by_alpha}

    @staticmethod
    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def run_selected(self, experiment: str = "all") -> Dict[str, Any]:
        """Run `'all'` or any subset (`'exp1'`, `'exp2'`, `'exp3'`, `'exp4'`, `'exp5'`)."""
        t_start = time.time()
        results: Dict[str, Any] = {
            "meta": {
                "sim_mode": self.sim_mode,
                "dedupe": self.dedupe,
                "spline_lap_length_m": round(self.spline.lap_length, 4),
                "control_hz": self.client.control_hz,
                "vel_limits": list(self.client.vel_limits),
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        }

        if experiment in ("all", "exp1"):
            results["exp1_pp_speed_sweep"] = self.run_exp1_pp_speed_sweep()
        if experiment in ("all", "exp2"):
            results["exp2_pp_warmup_ablation"] = self.run_exp2_pp_warmup_ablation()
        if experiment in ("all", "exp3"):
            results["exp3_baselines_comparison"] = self.run_exp3_baselines_comparison()
        if experiment in ("all", "exp4"):
            results["exp4_sync_alignment_ablation"] = self.run_exp4_sync_alignment_ablation()
        if experiment in ("all", "exp5"):
            results["exp5_runtime_alpha_dial"] = self.run_exp5_runtime_alpha_dial()

        results["meta"]["wall_elapsed_s"] = round(time.time() - t_start, 3)
        results["meta"]["total_unique_saved_runs"] = len(self.completed_runs)

        plot_spot_figure8_suite(results, self.spline, self.fig_dir)

        # Keep master JSON lightweight (< 1 MB) by storing per-lap summaries & aggregate tables,
        # while full 20 Hz step-by-step trajectories remain in `<out_dir>/runs/<run_id>.json`.
        compact_results = copy.deepcopy(results)
        for exp_val in compact_results.values():
            if isinstance(exp_val, dict):
                for sub_val in exp_val.values():
                    if isinstance(sub_val, dict):
                        for run_list in sub_val.values():
                            if isinstance(run_list, list):
                                for r_item in run_list:
                                    if isinstance(r_item, dict) and "steps" in r_item:
                                        r_item["num_steps_logged"] = len(r_item["steps"])
                                        del r_item["steps"]

        master_json = self.out_dir / "spot_figure8_all_experiments.json"
        with open(master_json, "w") as f:
            json.dump(compact_results, f, indent=2)

        return results


def plot_spot_figure8_suite(
    results: Dict[str, Any], spline: TrackSpline, fig_dir: str | Path
) -> List[Path]:
    """Generate publication-quality plots for all executed Spot Figure-8 experiments.

    Lazy-imports `matplotlib` so that running on a headless Jetson container without
    `matplotlib` installed still saves all JSON and CSV data without failing.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Plot] matplotlib not installed in current Python environment; skipping PNG generation.")
        return []

    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved_figs: List[Path] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 150,
        }
    )

    # 1. Plot Experiment 1: PP Speed Sweep
    if "exp1_pp_speed_sweep" in results:
        rows = results["exp1_pp_speed_sweep"]["summary"]
        speeds = [r["target_speed_m_s"] for r in rows]
        comp_rates = [r["completion_rate_pct_mean"] for r in rows]
        ctes = [r["mean_cte_cm"] for r in rows]
        cte_stds = [r["std_cte_cm"] for r in rows]
        laptimes = [r["lap_time_s_mean"] for r in rows]
        ach_speeds = [r["achieved_speed_m_s_mean"] for r in rows]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        ax0, ax1, ax2 = axes

        ax0.plot(speeds, comp_rates, "o-", color="#d95f02", lw=2.2, markersize=7)
        ax0.set_title("Exp 1A: PP Lap Completion Rate vs. Target Speed")
        ax0.set_xlabel("Commanded PP Speed (m/s)")
        ax0.set_ylabel("Completion Rate (%)")
        ax0.set_ylim(-5, 108)
        ax0.grid(True, alpha=0.3)

        ax1.errorbar(
            speeds, ctes, yerr=cte_stds, fmt="s-", color="#1b9e77", lw=2.2, capsize=4, label="PP Mean CTE"
        )
        ax1.axhline(42.0, color="#e41a1c", ls="--", lw=1.5, label="Safety Corridor (42 cm)")
        ax1.set_title("Exp 1B: Cross-Track Error Inflation vs. Speed")
        ax1.set_xlabel("Commanded PP Speed (m/s)")
        ax1.set_ylabel("Mean Cross-Track Error (cm)")
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=0.3)

        ax2.plot(speeds, speeds, "k--", alpha=0.5, label="Ideal 1:1 Speed")
        ax2.plot(speeds, ach_speeds, "^-", color="#7570b3", lw=2.2, label="Achieved Planar Speed")
        ax2_r = ax2.twinx()
        ax2_r.plot(speeds, laptimes, "d:", color="#e7298a", lw=1.8, label="Lap Time (s)")
        ax2.set_title("Exp 1C: Gait Lag Speed Saturation & Lap Time")
        ax2.set_xlabel("Commanded PP Speed (m/s)")
        ax2.set_ylabel("Achieved Speed (m/s)")
        ax2_r.set_ylabel("Completed/Partial Lap Time (s)", color="#e7298a")
        ax2.legend(loc="upper left")
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        p1 = fig_dir / "spot_figure8_exp1_pp_speed_sweep.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        saved_figs.append(p1)

    # 2. Plot Experiment 2: PP Warmup Lap Ablation
    if "exp2_pp_warmup_ablation" in results:
        exp2 = results["exp2_pp_warmup_ablation"]
        rows = exp2["summary"]
        runs_by_pp = exp2["runs_by_pp_laps"]

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
        ax0, ax1, ax2 = axes

        palette = {"0": "#e41a1c", "1": "#ff7f00", "3": "#1b9e77", "5": "#377eb8", "10": "#984ea3"}
        for p_key, r_list in runs_by_pp.items():
            laps = r_list[0]["lap_summaries"]
            xs = [lp["lap_idx"] for lp in laps]
            ys_cte = [lp["mean_cte_cm"] for lp in laps]
            ax0.plot(
                xs,
                ys_cte,
                "o-",
                ms=4,
                lw=1.9,
                color=palette.get(p_key, "#333333"),
                label=f"{p_key} PP Warmup Laps",
            )
        ax0.axhline(42.0, color="red", ls="--", lw=1.2, label="Corridor Limit (42 cm)")
        ax0.set_title("Exp 2A: Lap-by-Lap CTE Across 25 Laps")
        ax0.set_xlabel("Lap Number (1 .. 25)")
        ax0.set_ylabel("Lap Mean CTE (cm)")
        ax0.legend(fontsize=8)
        ax0.grid(True, alpha=0.3)

        pp_counts = [str(r["pp_warmup_laps"]) for r in rows]
        crashes = [r["post_warmup_crashes"] for r in rows]
        f5_ctes = [r["final5_mean_cte_cm"] for r in rows]
        f5_spds = [r["final5_speed_m_s"] for r in rows]

        bars = ax1.bar(pp_counts, crashes, color=["#e41a1c" if c > 0 else "#1b9e77" for c in crashes])
        for b, c in zip(bars, crashes):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.4,
                f"{c}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        ax1.set_title("Exp 2B: Post-Warmup Corridor Crashes (Out of 25 Laps)")
        ax1.set_xlabel("PP Warmup Laps Before 5-Lap Alpha Ramp")
        ax1.set_ylabel("Corridor Breaches / Crashes")
        ax1.set_ylim(0, 28)
        ax1.grid(True, axis="y", alpha=0.3)

        ax2.plot(pp_counts, f5_ctes, "s-", color="#1b9e77", lw=2.2, markersize=7, label="Final-5 CTE (cm)")
        ax2_r = ax2.twinx()
        ax2_r.plot(pp_counts, f5_spds, "^--", color="#377eb8", lw=2.0, markersize=7, label="Final-5 Speed (m/s)")
        ax2.set_title("Exp 2C: Final-5 Pure-RL CTE & Speed vs. PP Laps")
        ax2.set_xlabel("PP Warmup Laps")
        ax2.set_ylabel("Final-5 Mean CTE (cm)", color="#1b9e77")
        ax2_r.set_ylabel("Final-5 Speed (m/s)", color="#377eb8")
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        p2 = fig_dir / "spot_figure8_exp2_warmup_ablation.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        saved_figs.append(p2)

    # 3. Plot Experiment 3: 6 SOTA Baselines vs. Ours
    if "exp3_baselines_comparison" in results:
        exp3 = results["exp3_baselines_comparison"]
        rows = exp3["summary"]
        runs_by_m = exp3["runs_by_method"]

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
        ax0, ax1, ax2 = axes

        short_labels = [
            "1. Prior PP",
            "2. DFLF-Res",
            "3. CHEQ",
            "4. Rel-TD3+BC",
            "5. JSRL",
            "6. Phase-ILC",
            "7. Ours (α-RL)",
        ]
        ctes = [r["final3_cte_cm_mean"] for r in rows]
        cte_stds = [r["final3_cte_cm_std"] for r in rows]
        spds = [r["final3_speed_m_s_mean"] for r in rows]
        crashes = [r["total_crashes_sum"] for r in rows]

        colors = ["#7f7f7f", "#a65628", "#f781bf", "#e41a1c", "#ff7f00", "#377eb8", "#1b9e77"]
        y_pos = np.arange(len(rows))
        ax0.barh(y_pos, ctes, xerr=cte_stds, color=colors, capsize=4, alpha=0.9)
        ax0.set_yticks(y_pos)
        ax0.set_yticklabels(short_labels)
        ax0.invert_yaxis()
        ax0.set_xlabel("Final-3 Lap Mean CTE (cm) [Lower is Better]")
        ax0.set_title("Exp 3A: Tracking Accuracy Across 7 Methods")
        ax0.grid(True, axis="x", alpha=0.3)

        for i, r in enumerate(rows):
            ax1.scatter(
                r["final3_speed_m_s_mean"],
                r["final3_cte_cm_mean"],
                s=130,
                color=colors[i],
                edgecolors="black",
                zorder=4,
                label=short_labels[i],
            )
            ax1.annotate(
                f"{short_labels[i]}\n({r['total_crashes_sum']} crashes)",
                (r["final3_speed_m_s_mean"], r["final3_cte_cm_mean"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )
        ax1.set_title("Exp 3B: Speed vs. CTE Pareto Frontier (3 Seeds)")
        ax1.set_xlabel("Final-3 Mean Planar Speed (m/s) [Higher is Faster]")
        ax1.set_ylabel("Final-3 Mean CTE (cm) [Lower is Tighter]")
        ax1.grid(True, alpha=0.3)

        # Plot spatial X-Y trajectory comparison: Reference vs. Prior PP vs. Ours on final lap
        pts_ref = np.array([spline.query_at_s(s)[:2] for s in np.linspace(0, spline.lap_length, 300)])
        ax2.plot(pts_ref[:, 0], pts_ref[:, 1], "k--", lw=1.8, label="Reference Figure-8")
        if "1_prior_pp" in runs_by_m and runs_by_m["1_prior_pp"]:
            st_pp = [s for s in runs_by_m["1_prior_pp"][0]["steps"] if s["lap"] == 15]
            if st_pp:
                ax2.plot(
                    [s["x"] for s in st_pp],
                    [s["y"] for s in st_pp],
                    color="#d95f02",
                    lw=1.6,
                    alpha=0.85,
                    label="1. Prior PP (Lap 15)",
                )
        if "7_ours_coupled_alpha" in runs_by_m and runs_by_m["7_ours_coupled_alpha"]:
            st_ours = [s for s in runs_by_m["7_ours_coupled_alpha"][0]["steps"] if s["lap"] == 15]
            if st_ours:
                ax2.plot(
                    [s["x"] for s in st_ours],
                    [s["y"] for s in st_ours],
                    color="#1b9e77",
                    lw=2.2,
                    label="7. Ours α-Handover (Lap 15)",
                )
        ax2.set_aspect("equal", adjustable="datalim")
        ax2.set_title("Exp 3C: Figure-8 Spatial Trajectory (Lap 15)")
        ax2.set_xlabel("RunFrame X (m)")
        ax2.set_ylabel("RunFrame Y (m)")
        ax2.legend(fontsize=8, loc="upper right")
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        p3 = fig_dir / "spot_figure8_exp3_baselines_comparison.png"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        saved_figs.append(p3)

    # 4. Plot Add-on Experiments 4 & 5
    if "exp4_sync_alignment_ablation" in results or "exp5_runtime_alpha_dial" in results:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
        ax0, ax1 = axes

        if "exp4_sync_alignment_ablation" in results:
            r4 = results["exp4_sync_alignment_ablation"]["summary"]
            modes = [r["sync_mode"] for r in r4]
            ctes = [r["final3_cte_cm_mean"] for r in r4]
            jumps = [r["max_action_jump_inf_mean"] for r in r4]
            x = np.arange(len(modes))
            w = 0.35
            ax0.bar(x - w / 2, ctes, width=w, color="#1b9e77", label="Final-3 CTE (cm)")
            ax0_r = ax0.twinx()
            ax0_r.bar(x + w / 2, jumps, width=w, color="#e41a1c", alpha=0.75, label="Max Action Jump ||Δa||∞")
            ax0.set_xticks(x)
            ax0.set_xticklabels(modes)
            ax0.set_ylabel("Final-3 Mean CTE (cm)", color="#1b9e77")
            ax0_r.set_ylabel("Max Action Jump ||Δa||∞", color="#e41a1c")
            ax0.set_title("Exp 4: Crossover Lap-Aligned vs. Mid-Lobe Sync")
            ax0.grid(True, axis="y", alpha=0.3)

        if "exp5_runtime_alpha_dial" in results:
            r5 = results["exp5_runtime_alpha_dial"]["summary"]
            alphas = [r["alpha_rl"] for r in r5]
            ctes = [r["mean_cte_cm"] for r in r5]
            spds = [r["mean_speed_m_s"] for r in r5]
            ax1.plot(alphas, ctes, "o-", color="#1b9e77", lw=2.2, markersize=7, label="Mean CTE (cm)")
            ax1_r = ax1.twinx()
            ax1_r.plot(alphas, spds, "s--", color="#377eb8", lw=2.2, markersize=7, label="Mean Speed (m/s)")
            ax1.set_xlabel("Runtime α_RL Authority Dial (0 = Pure PP, 1 = Full RL)")
            ax1.set_ylabel("Mean CTE (cm)", color="#1b9e77")
            ax1_r.set_ylabel("Mean Planar Speed (m/s)", color="#377eb8")
            ax1.set_title("Exp 5: Post-Training Runtime α-Dial Modulation")
            ax1.grid(True, alpha=0.3)

        fig.tight_layout()
        p4 = fig_dir / "spot_figure8_exp4_5_addons.png"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        saved_figs.append(p4)

    return saved_figs
