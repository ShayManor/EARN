"""Project page replay data: one Spot lap each for EARN (evaluation), the controller at 0.70 m/s, and at 1.00 m/s."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OVAL = ROOT / "results/spot_oval_real"
CORRIDOR_M = 0.42
LAPS = {"slow": ("sweep_v070_seed42", 2), "fast": ("sweep_v100_seed42", 2), "earn": ("ours_seed42", "final_eval")}


nodes = json.load(open(OVAL / "track/figure8_spline.json"))["nodes"]
walked = np.array([[-n["y"], n["x"]] for n in nodes])  # rotated to landscape
node_s = np.array([n["s"] for n in nodes])
LENGTH = json.load(open(OVAL / "track/figure8_spline.json"))["lap_length_m"]


def oval(s, left, radius, shift):
    """Point `left` metres to the left of the path at distance s along a two-straight oval of the walked length."""
    straight = LENGTH / 2 - np.pi * radius
    s = (np.asarray(s) + shift) % LENGTH
    half = s >= LENGTH / 2  # top half is the bottom half rotated by 180 degrees
    u = np.where(half, s - LENGTH / 2, s)
    a = np.maximum(u - straight, 0) / radius
    r = radius - left
    xy = np.c_[np.minimum(u, straight) - straight / 2 + r * np.sin(a), -r * np.cos(a)]
    return np.where(half[:, None], -xy, xy)


# the oval closest to the walked path
mid = (walked.min(0) + walked.max(0)) / 2
RADIUS, SHIFT = min(((r, d) for r in np.arange(0.8, 2.2, 0.02) for d in np.arange(0, LENGTH, 0.05)),
                    key=lambda p: np.sum((oval(node_s[::16], 0, *p) + mid - walked[::16]) ** 2))


def lap(run, key):
    rows = [json.loads(l) for l in open(OVAL / f"raw/runs/{run}/telemetry.jsonl")]
    rows = [r for r in rows if r["lap"] == key]
    if key == "final_eval":  # three laps back to back; keep the first
        rows = rows[:json.load(open(OVAL / f"raw/runs/{run}/results.json"))["evals"]["final"][0]["steps"]]
    # logged progress and signed distance from the path, placed on the oval; y down for SVG
    s = np.unwrap([r["s"] for r in rows], period=LENGTH)
    xy = oval(s, np.array([r["e_y_cm"] for r in rows]) / 100, RADIUS, SHIFT)
    keep = sorted({*range(0, len(rows), 2), len(rows) - 1})  # 10 Hz
    pts = [[round(rows[i]["t"] - rows[0]["t"], 2), round(xy[i, 0], 3), round(-xy[i, 1], 3)] for i in keep]
    return {"pts": pts, "crashed": bool(rows[-1]["crashed"])}


edge = lambda d: np.round(oval(np.linspace(0, LENGTH, 240, endpoint=False), d, RADIUS, SHIFT) * [1, -1], 3).tolist()
data = {"outer": edge(-CORRIDOR_M), "inner": edge(CORRIDOR_M), "center": edge(0.0),
        "laps": {k: lap(*v) for k, v in LAPS.items()}}
out = ROOT / "docs/static/race.json"
out.write_text(json.dumps(data, separators=(",", ":")))
print("wrote", out, {k: (v["pts"][-1], v["crashed"]) for k, v in data["laps"].items()})
