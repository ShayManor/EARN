"""Project page replay data: one Spot lap each for EARN (evaluation), the controller at 0.70 m/s, and at 1.00 m/s."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OVAL = ROOT / "results/spot_oval_real"
CORRIDOR_M = 0.42
LAPS = {"slow": ("sweep_v070_seed42", 2), "fast": ("sweep_v100_seed42", 2), "earn": ("ours_seed42", "final_eval")}


def lap(run, key):
    rows = [json.loads(l) for l in open(OVAL / f"raw/runs/{run}/telemetry.jsonl")]
    rows = [r for r in rows if r["lap"] == key]
    if key == "final_eval":  # three laps back to back; keep the first
        rows = rows[:json.load(open(OVAL / f"raw/runs/{run}/results.json"))["evals"]["final"][0]["steps"]]
    # rotated to landscape, y down for SVG, every second tick (10 Hz) plus the last
    keep = rows[::2] + ([] if len(rows) % 2 else rows[-1:])
    pts = [[round(r["t"] - rows[0]["t"], 2), round(-r["y"], 3), round(-r["x"], 3)] for r in keep]
    return {"pts": pts, "crashed": bool(rows[-1]["crashed"])}


nodes = json.load(open(OVAL / "track/figure8_spline.json"))["nodes"][::8]
x, y, psi = (np.array([n[k] for n in nodes]) for k in ("x", "y", "psi"))
edge = lambda d: np.round(np.c_[-(y + d * np.cos(psi)), -(x - d * np.sin(psi))], 3).tolist()
data = {"outer": edge(-CORRIDOR_M), "inner": edge(CORRIDOR_M), "center": edge(0.0),
        "laps": {k: lap(*v) for k, v in LAPS.items()}}
out = ROOT / "docs/static/race.json"
out.write_text(json.dumps(data, separators=(",", ":")))
print("wrote", out, {k: (v["pts"][-1], v["crashed"]) for k, v in data["laps"].items()})
