"""Authority update interval: once per lap (EARN) against every 5 s, 1 s, and control step. Spot runs are from Scholar (seeds 100-109)."""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Helvetica", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
# robot, color, seeds, prior, [(label, path)]
DOMS = [("Spot", "#2e8b57", range(100, 110), "results/showcase/spot/oval_v070_base/prior_seed{}.json",
         [("lap", "results/showcase/spot/oval_v070_alpha_cadence/ours_r3_seed{}.json"), ("5 s", "results/showcase/spot/oval_v070_alpha_cadence/ours_r3_alpha5s_seed{}.json"),
          ("1 s", "results/showcase/spot/oval_v070_alpha_cadence/ours_r3_alpha1s_seed{}.json"), ("step", "results/showcase/spot/oval_v070_alpha_cadence/ours_r3_alpha_tick_seed{}.json")]),
        ("Drone", "#1f5fbf", range(100, 105), "results/showcase/drone/laps300/prior_seed{}.json",
         [("lap", "results/showcase/drone/laps300/ours_hw_seed{}.json"), ("5 s", "results/showcase/drone/laps300/abl_alpha_5s_seed{}.json"), ("1 s", "results/showcase/drone/laps300/abl_alpha_1s_seed{}.json"),
          ("step", "results/showcase/drone/laps300/abl_alpha_step_seed{}.json")]),
        ("Arm", "#c0392b", range(100, 105), "results/showcase/arm/heldout_S1_v15_400/prior_seed{}.json",
         [("lap", "results/showcase/arm/heldout_S1_v15_400/ours_gs8_seed{}.json"), ("5 s", "results/showcase/arm/ablation_S1_400_cadence/abl_alpha_5s_seed{}.json"), ("1 s", "results/showcase/arm/ablation_S1_400_cadence/abl_alpha_1s_seed{}.json"),
          ("step", "results/showcase/arm/ablation_S1_400_cadence/abl_alpha_step_seed{}.json")])]


def last_eval(r):
    ev = r["evals"]
    return ev["final"] if "final" in ev else ev[sorted(ev, key=int)[-1]]


doms = [d for d in DOMS if all(os.path.exists(p.format(s)) for _, p in d[4] for s in d[2])]
fig, axes = plt.subplots(2, len(doms), figsize=(1.75 * len(doms) + 0.5, 3.0), squeeze=False)
for j, (dom, col, seeds, prior, conds) in enumerate(doms):
    runs = {k: [json.load(open(p.format(s))) for s in seeds] for k, p in conds}
    ctrl = float(np.mean([l["lap_time_s"] for s in seeds for l in last_eval(json.load(open(prior.format(s))))]))
    fail = 2.0 * max(l["lap_time_s"] for rs in runs.values() for r in rs for l in last_eval(r) if l["completed"])
    for x, (k, rs) in enumerate(runs.items()):
        lap = np.array([np.mean([l["lap_time_s"] if l["completed"] else fail for l in last_eval(r)]) for r in rs])
        cr = np.array([r["training_crashes"] for r in rs], dtype=float)
        done = sum(l["completed"] for r in rs for l in last_eval(r))
        print(dom, k, "speed", round(ctrl / lap.mean(), 2), "eval laps done", done, "/", sum(len(last_eval(r)) for r in rs), "crashes", cr.mean(), "per seed", np.round(ctrl / lap, 2))
        jit = np.linspace(-0.15, 0.15, len(rs))
        for ax, y, m in ((axes[0][j], ctrl / lap, ctrl / lap.mean()), (axes[1][j], cr, cr.mean())):
            ax.scatter(x + jit, y, s=5, color=col, alpha=0.35, lw=0)
            ax.scatter([x], [m], s=22, color=col, zorder=3)
    axes[0][j].axvspan(-0.4, 0.4, color="#f0f0f0", zorder=0, lw=0)
    axes[1][j].axvspan(-0.4, 0.4, color="#f0f0f0", zorder=0, lw=0)
    axes[0][j].axhline(1.0, color="#bbbbbb", lw=0.7, zorder=1)
    axes[0][j].set_title(dom, fontsize=7.5); axes[0][j].set_ylim(0, 3); axes[1][j].set_ylim(bottom=0)
    for ax in (axes[0][j], axes[1][j]):
        ax.set_xticks(range(len(conds))); ax.set_xticklabels([k for k, _ in conds]); ax.set_xlim(-0.5, len(conds) - 0.5)
    axes[1][j].set_xlabel("Authority updated every")
axes[0][0].set_ylabel("Speed relative to controller"); axes[1][0].set_ylabel("Training crashes")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=220, bbox_inches="tight")
