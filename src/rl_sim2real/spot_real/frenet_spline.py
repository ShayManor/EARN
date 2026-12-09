"""Periodic C^2 Arc-Length Figure-8 Spline, Windowed Frenet Projection & Tablet Walk Recorder.

Implements:
  1. `TrackSpline.from_recorded_xy`: fits a closed periodic C^2 cubic spline from points
     `(X_k, Y_k)` recorded in the AprilTag `RunFrame` while the operator walks Spot through
     the Figure-8 with the tablet (pure NumPy, no SciPy dependency).
  2. `TrackSpline.project`: windowed arc-length Frenet projection (`s in [s_{t-1} - 0.05m, s_{t-1} + 0.65m]`)
     with heading-alignment disambiguation so the central Figure-8 `X` crossover never jumps branches.
  3. `TrackSpline.is_crossover_window`: detects the zero-curvature origin crossing (`s == 0 mod L_lap`)
     where lateral centrifugal load vanishes for shock-free policy weight & alpha synchronization.
  4. `record_walked_figure8`: interactive CLI recorder that polls `SpotClient.get_state()` at 20 Hz
     without holding the lease while the operator walks Spot around the Figure-8, then presses Enter.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from rl_sim2real.spot_real.spot_client import RunFrame, SpotClient, wrap_angle


def _solve_periodic_cubic_spline_1d(
    s_knots: np.ndarray, y_knots: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a 1D periodic C^2 cubic spline y(s) on `s_knots` in `[0, L]` with `y_knots[0] == y_knots[-1]`."""
    s = np.asarray(s_knots, dtype=np.float64)
    y = np.asarray(y_knots, dtype=np.float64).copy()
    y[-1] = y[0]
    n = len(s) - 1
    h = np.diff(s)

    A = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        im1 = (i - 1) % n
        ip1 = (i + 1) % n
        h_prev = h[im1]
        h_curr = h[i]
        A[i, im1] = h_prev / 6.0
        A[i, i] = (h_prev + h_curr) / 3.0
        A[i, ip1] = h_curr / 6.0
        dy_curr = (y[ip1] - y[i]) / h_curr
        dy_prev = (y[i] - y[im1]) / h_prev
        rhs[i] = dy_curr - dy_prev

    M = np.linalg.solve(A, rhs)
    M_full = np.concatenate([M, [M[0]]])

    a = y[:-1]
    b = np.diff(y) / h - h * (2.0 * M_full[:-1] + M_full[1:]) / 6.0
    c = 0.5 * M_full[:-1]
    d = (M_full[1:] - M_full[:-1]) / (6.0 * h)
    return s, a, b, c, d


def _eval_cubic_spline_1d(
    s_query: np.ndarray,
    s_knots: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    period: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate periodic cubic spline and its 1st & 2nd derivatives at `s_query`."""
    sq = np.mod(np.asarray(s_query, dtype=np.float64), period)
    idx = np.searchsorted(s_knots[:-1], sq, side="right") - 1
    idx = np.clip(idx, 0, len(a) - 1)
    ds = sq - s_knots[idx]
    val = a[idx] + ds * (b[idx] + ds * (c[idx] + ds * d[idx]))
    d1 = b[idx] + ds * (2.0 * c[idx] + 3.0 * ds * d[idx])
    d2 = 2.0 * c[idx] + 6.0 * ds * d[idx]
    return val, d1, d2


def simulate_walked_figure8_points(
    a: float = 1.65,
    b: float = 1.45,
    center_x: float = 0.50,
    center_y: float = 0.00,
    num_points: int = 500,
    noise_std: float = 0.004,
    seed: int = 42,
) -> np.ndarray:
    """Generate synthetic walked Figure-8 points in the AprilTag RunFrame (`L_lap ~ 8.1 m`)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * math.pi, num_points, endpoint=False)
    x = float(center_x) + float(a) * np.sin(t) + rng.normal(0.0, noise_std, size=num_points)
    y = float(center_y) + 0.5 * float(b) * np.sin(2.0 * t) + rng.normal(0.0, noise_std, size=num_points)
    return np.column_stack([x, y])


class TrackSpline:
    """Closed Figure-8 spline sampled at 1 cm arc-length resolution with windowed Frenet projection."""

    def __init__(
        self,
        s_grid: np.ndarray | List[float],
        x_ref: np.ndarray | List[float],
        y_ref: np.ndarray | List[float],
        psi_ref: np.ndarray | List[float],
        kappa_ref: np.ndarray | List[float],
        lap_length: float,
    ) -> None:
        self.s_grid = np.asarray(s_grid, dtype=np.float64)
        self.x_ref = np.asarray(x_ref, dtype=np.float64)
        self.y_ref = np.asarray(y_ref, dtype=np.float64)
        self.psi_ref = np.asarray(psi_ref, dtype=np.float64)
        self.kappa_ref = np.asarray(kappa_ref, dtype=np.float64)
        self.lap_length = float(lap_length)
        self.ds = float(self.s_grid[1] - self.s_grid[0]) if len(self.s_grid) > 1 else 0.01
        self.num_nodes = len(self.s_grid)

        self._s_unwrapped: Optional[float] = None
        self.full_laps: int = 0

    @classmethod
    def from_figure8(
        cls,
        a: float = 1.65,
        b: float = 1.45,
        center_x: float = 0.50,
        center_y: float = 0.00,
        ds: float = 0.01,
    ) -> "TrackSpline":
        """Construct a TrackSpline from an analytic Lemniscate of Gerono Figure-8."""
        t = np.linspace(0.0, 2.0 * math.pi, 320, endpoint=False)
        x = float(center_x) + float(a) * np.sin(t)
        y = float(center_y) + 0.5 * float(b) * np.sin(2.0 * t)
        return cls.from_recorded_xy(np.column_stack([x, y]), ds=ds, smoothing_knots=48)

    @classmethod
    def from_recorded_xy(
        cls,
        xy_points: np.ndarray,
        ds: float = 0.01,
        smoothing_knots: int = 32,
        min_step_m: float = 0.04,
    ) -> "TrackSpline":
        """Fit a periodic C^2 cubic spline through walked 2D floor points `(X_k, Y_k)`."""
        raw_pts = np.asarray(xy_points, dtype=np.float64)
        if raw_pts.ndim != 2 or raw_pts.shape[1] < 2 or len(raw_pts) < 8:
            raise ValueError("Need at least 8 (X, Y) points to fit a closed Figure-8 spline")
        raw_pts = raw_pts[:, :2]
        if np.isnan(raw_pts).any():
            raw_pts = raw_pts[~np.isnan(raw_pts).any(axis=1)]

        # Sequential spatial distance filter + spike rejection
        filtered = [raw_pts[0]]
        for idx_p in range(1, len(raw_pts)):
            p = raw_pts[idx_p]
            d_prev = math.hypot(float(p[0] - filtered[-1][0]), float(p[1] - filtered[-1][1]))
            if d_prev < float(min_step_m):
                continue
            if d_prev > 0.85 and idx_p + 1 < len(raw_pts):
                p_next = raw_pts[idx_p + 1]
                d_skip = math.hypot(float(p_next[0] - filtered[-1][0]), float(p_next[1] - filtered[-1][1]))
                if d_skip < 0.50:
                    continue
            filtered.append(p)
        pts = np.asarray(filtered, dtype=np.float64)
        if len(pts) < 8:
            raise ValueError(
                f"Need at least 8 spatially distinct points (>= {min_step_m*100:.1f} cm apart); got {len(pts)}"
            )

        # Automatic loop-closure overshoot trim when operator walks slightly past the start point
        if len(pts) >= 20:
            v_start = pts[min(3, len(pts) - 1)] - pts[0]
            tail_start = int(0.70 * len(pts))
            best_idx = len(pts)
            best_dist = float(math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]))
            for k in range(tail_start, len(pts) - 1):
                v_k = pts[k] - pts[k - 1]
                if float(np.dot(v_k, v_start)) >= 0.0:
                    d0 = float(math.hypot(pts[k][0] - pts[0][0], pts[k][1] - pts[0][1]))
                    if d0 < 0.35 and d0 < best_dist - 0.04:
                        best_dist = d0
                        best_idx = k
            if best_idx < len(pts) and best_idx >= 12:
                pts = pts[:best_idx]

        # 2 passes of circular 3-point moving average to smooth walk wobble
        for _ in range(2):
            pts_prev = np.roll(pts, 1, axis=0)
            pts_next = np.roll(pts, -1, axis=0)
            pts = 0.25 * pts_prev + 0.50 * pts + 0.25 * pts_next

        pts_closed = np.vstack([pts, pts[0]])
        seg_d = np.hypot(np.diff(pts_closed[:, 0]), np.diff(pts_closed[:, 1]))
        s_raw = np.concatenate([[0.0], np.cumsum(seg_d)])
        total_raw = float(s_raw[-1])
        if total_raw < 1.0:
            raise ValueError(f"Recorded track length ({total_raw:.3f} m) is too short for a Figure-8 lap")

        n_knots = min(int(smoothing_knots), max(12, len(pts) // 2))
        s_knots = np.linspace(0.0, total_raw, n_knots + 1, endpoint=True)
        x_knots = np.interp(s_knots, s_raw, pts_closed[:, 0])
        y_knots = np.interp(s_knots, s_raw, pts_closed[:, 1])
        x_knots[-1] = x_knots[0]
        y_knots[-1] = y_knots[0]

        sk_x, ax, bx, cx, dx = _solve_periodic_cubic_spline_1d(s_knots, x_knots)
        sk_y, ay, by, cy, dy = _solve_periodic_cubic_spline_1d(s_knots, y_knots)

        s_fine = np.linspace(0.0, total_raw, 4096, endpoint=False)
        _, dx1, _ = _eval_cubic_spline_1d(s_fine, sk_x, ax, bx, cx, dx, total_raw)
        _, dy1, _ = _eval_cubic_spline_1d(s_fine, sk_y, ay, by, cy, dy, total_raw)
        ds_fine = total_raw / len(s_fine)
        arc_cum = np.concatenate([[0.0], np.cumsum(np.hypot(dx1, dy1) * ds_fine)])
        lap_length = float(arc_cum[-1])

        s_arc_knots = np.linspace(0.0, lap_length, n_knots + 1, endpoint=True)
        param_at_arc = np.interp(s_arc_knots, arc_cum, np.concatenate([s_fine, [total_raw]]))
        xk2, _, _ = _eval_cubic_spline_1d(param_at_arc, sk_x, ax, bx, cx, dx, total_raw)
        yk2, _, _ = _eval_cubic_spline_1d(param_at_arc, sk_y, ay, by, cy, dy, total_raw)
        xk2[-1] = xk2[0]
        yk2[-1] = yk2[0]

        sk_x2, ax2, bx2, cx2, dx2 = _solve_periodic_cubic_spline_1d(s_arc_knots, xk2)
        sk_y2, ay2, by2, cy2, dy2 = _solve_periodic_cubic_spline_1d(s_arc_knots, yk2)

        num_samples = max(64, int(round(lap_length / float(ds))))
        s_grid = np.linspace(0.0, lap_length, num_samples, endpoint=False)
        x_ref, dx_ds, d2x_ds2 = _eval_cubic_spline_1d(s_grid, sk_x2, ax2, bx2, cx2, dx2, lap_length)
        y_ref, dy_ds, d2y_ds2 = _eval_cubic_spline_1d(s_grid, sk_y2, ay2, by2, cy2, dy2, lap_length)

        psi_ref = np.arctan2(dy_ds, dx_ds)
        speed_norm = np.maximum(np.hypot(dx_ds, dy_ds), 1e-6)
        kappa_ref = np.clip((dx_ds * d2y_ds2 - dy_ds * d2x_ds2) / (speed_norm ** 3), -4.0, 4.0)

        return cls(s_grid, x_ref, y_ref, psi_ref, kappa_ref, lap_length)

    def to_dict(self) -> Dict[str, Any]:
        nodes = [
            {
                "s": round(float(self.s_grid[i]), 5),
                "x": round(float(self.x_ref[i]), 5),
                "y": round(float(self.y_ref[i]), 5),
                "psi": round(float(self.psi_ref[i]), 6),
                "kappa": round(float(self.kappa_ref[i]), 6),
            }
            for i in range(self.num_nodes)
        ]
        return {
            "version": 1,
            "lap_length_m": round(self.lap_length, 5),
            "ds_m": round(self.ds, 5),
            "num_nodes": self.num_nodes,
            "nodes": nodes,
        }

    def save(self, path: Any) -> None:
        self.save_json(str(path))

    @classmethod
    def load(cls, path: Any) -> "TrackSpline":
        return cls.load_json(str(path))

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    @classmethod
    def load_json(cls, path: str) -> "TrackSpline":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        nodes = data["nodes"]
        s_grid = [n["s"] for n in nodes]
        x_ref = [n["x"] for n in nodes]
        y_ref = [n["y"] for n in nodes]
        psi_ref = [n["psi"] for n in nodes]
        kappa_ref = [n["kappa"] for n in nodes]
        lap_length = float(data.get("lap_length_m", s_grid[-1] + (s_grid[1] - s_grid[0])))
        return cls(s_grid, x_ref, y_ref, psi_ref, kappa_ref, lap_length)

    def query_at_s(self, s: float) -> Tuple[float, float, float, float]:
        """Interpolate `(x_ref, y_ref, psi_ref, kappa_ref)` at arc-length `s` (m)."""
        s_mod = float(s) % self.lap_length
        f_idx = (s_mod / self.lap_length) * self.num_nodes
        i0 = int(math.floor(f_idx)) % self.num_nodes
        i1 = (i0 + 1) % self.num_nodes
        w = f_idx - math.floor(f_idx)

        x = (1.0 - w) * self.x_ref[i0] + w * self.x_ref[i1]
        y = (1.0 - w) * self.y_ref[i0] + w * self.y_ref[i1]
        dpsi = wrap_angle(self.psi_ref[i1] - self.psi_ref[i0])
        psi = wrap_angle(self.psi_ref[i0] + w * dpsi)
        kappa = (1.0 - w) * self.kappa_ref[i0] + w * self.kappa_ref[i1]
        return float(x), float(y), float(psi), float(kappa)

    def is_crossover_window(self, s: Optional[float] = None, half_width_m: float = 0.45) -> bool:
        """Return True near the zero-curvature Figure-8 origin crossing `s == 0 (mod L_lap)`."""
        s_val = (0.0 if self._s_unwrapped is None else self._s_unwrapped) if s is None else float(s)
        s_mod = s_val % self.lap_length
        return bool(s_mod < half_width_m or s_mod > (self.lap_length - half_width_m))

    def reset_tracking(self, s0: Optional[float] = None) -> None:
        self._s_unwrapped = None if s0 is None else float(s0)
        self.full_laps = 0

    def project(
        self,
        X: float,
        Y: float,
        psi: float,
        vx: float = 0.0,
        vy: float = 0.0,
        s_prev: Optional[float] = None,
        window_back_m: float = 0.04,
        window_fwd_m: float = 0.65,
    ) -> Dict[str, Any]:
        """Windowed Frenet projection onto the Figure-8 spline with heading disambiguation at the crossover."""
        X = float(X)
        Y = float(Y)
        psi = float(psi)
        ref_s_prev = self._s_unwrapped if s_prev is None else float(s_prev)

        if ref_s_prev is None:
            d2 = (self.x_ref - X) ** 2 + (self.y_ref - Y) ** 2
            hdg_diff = np.angle(np.exp(1j * (psi - self.psi_ref)))
            score = d2 + 0.65 * (hdg_diff ** 2)
            best_idx = int(np.argmin(score))
            s_best = float(self.s_grid[best_idx])
            s_unwrapped = s_best
        else:
            eff_back_m = min(float(window_back_m), 0.04)
            n_back = max(1, int(round(eff_back_m / self.ds)))
            n_fwd = max(1, int(round(float(window_fwd_m) / self.ds)))
            center_mod = ref_s_prev % self.lap_length
            center_idx = int(round((center_mod / self.lap_length) * self.num_nodes)) % self.num_nodes
            offsets = np.arange(-n_back, n_fwd + 1, dtype=np.int64)
            cand_indices = (center_idx + offsets) % self.num_nodes

            d2 = (self.x_ref[cand_indices] - X) ** 2 + (self.y_ref[cand_indices] - Y) ** 2
            hdg_diff = np.angle(np.exp(1j * (psi - self.psi_ref[cand_indices])))
            score = d2 + 0.18 * (hdg_diff ** 2)
            best_local = int(np.argmin(score))
            delta_s = max(0.0, float(offsets[best_local]) * self.ds)
            s_unwrapped = ref_s_prev + delta_s
            s_best = s_unwrapped % self.lap_length

        xr, yr, psir, kappar = self.query_at_s(s_best)
        tx, ty = math.cos(psir), math.sin(psir)
        ds_refine = float(np.clip((X - xr) * tx + (Y - yr) * ty, -self.ds, self.ds))
        s_unwrapped = max(0.0, s_unwrapped + ds_refine)
        s_best = s_unwrapped % self.lap_length
        xr, yr, psir, kappar = self.query_at_s(s_best)

        e_y = -(X - xr) * math.sin(psir) + (Y - yr) * math.cos(psir)
        e_psi = wrap_angle(psi - psir)
        denom = float(np.clip(1.0 - kappar * e_y, 0.65, 1.35))
        s_dot = (float(vx) * math.cos(e_psi) - float(vy) * math.sin(e_psi)) / denom

        prev_laps = self.full_laps
        self._s_unwrapped = float(s_unwrapped)
        laps_completed = int(math.floor(self._s_unwrapped / self.lap_length))
        lap_just_completed = laps_completed > prev_laps
        if lap_just_completed:
            self.full_laps = laps_completed

        return {
            "s": float(s_best),
            "s_unwrapped": float(self._s_unwrapped),
            "phase_2pi": float(2.0 * math.pi * (s_best / self.lap_length)),
            "lap_fraction": float(self._s_unwrapped / self.lap_length),
            "full_laps": int(self.full_laps),
            "lap_completed": bool(lap_just_completed),
            "in_crossover": bool(self.is_crossover_window(s_best)),
            "e_y": float(e_y),
            "e_y_cm": float(abs(e_y) * 100.0),
            "signed_cte_cm": float(e_y * 100.0),
            "e_psi": float(e_psi),
            "e_psi_deg": float(math.degrees(e_psi)),
            "s_dot": float(s_dot),
            "lps": float(max(0.0, s_dot) / self.lap_length),
            "kappa": float(kappar),
            "x_ref": float(xr),
            "y_ref": float(yr),
            "psi_ref": float(psir),
        }


def record_walked_figure8(
    client: SpotClient,
    frame: RunFrame,
    out_spline_path: str,
    out_raw_path: Optional[str] = None,
    sim: bool = False,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
    poll_hz: float = 20.0,
) -> TrackSpline:
    """Record 1 Figure-8 lap walked by the operator with the tablet in the AprilTag's `RunFrame`.

    The script does NOT hold the lease during this step so the operator drives freely with the tablet.
    Once the operator returns Spot to the start mark and presses Enter, it fits and saves `TrackSpline`.
    """
    if sim:
        print_fn("[SplineRecorder] Sim mode: generating synthetic walked Figure-8 points...")
        xy = simulate_walked_figure8_points()
        spline = TrackSpline.from_recorded_xy(xy, ds=0.01)
        spline.save_json(out_spline_path)
        if out_raw_path:
            with open(out_raw_path, "w", encoding="utf-8") as f:
                json.dump({"points_xy": xy.tolist()}, f, indent=2)
        print_fn(
            f"[SplineRecorder] Saved Figure-8 spline ({spline.lap_length:.2f} m, {spline.num_nodes} nodes) -> {out_spline_path}"
        )
        return spline

    s0 = client.get_state()
    x0, y0, yaw0 = frame.to_run(s0["x"], s0["y"], s0["yaw"])
    print_fn(
        f"\n[SplineRecorder] Start pose in AprilTag frame: x={x0:+.2f} m, y={y0:+.2f} m, yaw={math.degrees(yaw0):+.1f} deg"
    )
    print_fn(
        "[SplineRecorder] Walk Spot with the tablet around 1 full lap of the Figure-8 and return to the start."
    )

    recorded_pts: List[List[float]] = [[x0, y0, yaw0, time.time()]]
    stop_evt = threading.Event()

    def _poll_loop() -> None:
        period = 1.0 / max(poll_hz, 5.0)
        total_dist = 0.0
        last_print = time.time()
        while not stop_evt.is_set():
            try:
                st = client.get_state()
                rx, ry, ryaw = frame.to_run(st["x"], st["y"], st["yaw"])
                prev = recorded_pts[-1]
                step_d = math.hypot(rx - prev[0], ry - prev[1])
                if step_d >= 0.025:
                    total_dist += step_d
                    recorded_pts.append([rx, ry, ryaw, time.time()])
                if time.time() - last_print >= 2.0 and len(recorded_pts) > 2:
                    d_home = math.hypot(rx - x0, ry - y0)
                    fill = min(24, int(24 * total_dist / 17.0))
                    print_fn(
                        f"  [{'#' * fill}{'-' * (24 - fill)}] walked {total_dist:5.2f} / about 17 m | dist to start: {d_home:4.2f} m | {len(recorded_pts):4d} pts",
                        flush=True,
                    )
                    last_print = time.time()
            except Exception as exc:
                print_fn(f"  [SplineRecorder] state poll warning: {exc}", flush=True)
            time.sleep(period)

    poller = threading.Thread(target=_poll_loop, daemon=True)
    poller.start()
    try:
        input_fn(">>> Press Enter when you have finished walking the Figure-8 and returned to start <<< ")
    finally:
        stop_evt.set()
        poller.join(timeout=2.0)

    xy = np.asarray([[p[0], p[1]] for p in recorded_pts], dtype=np.float64)
    if out_raw_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_raw_path)), exist_ok=True)
        with open(out_raw_path, "w", encoding="utf-8") as f:
            json.dump({"raw_points_xy_yaw_t": recorded_pts}, f, indent=2)

    spline = TrackSpline.from_recorded_xy(xy, ds=0.01)
    spline.save_json(out_spline_path)
    print_fn(
        f"[SplineRecorder] Fitted C^2 Figure-8 spline: lap_length={spline.lap_length:.2f} m, "
        f"nodes={spline.num_nodes}, max |kappa|={float(np.max(np.abs(spline.kappa_ref))):.2f} m^-1"
    )
    print_fn(f"[SplineRecorder] Saved spline -> {out_spline_path}")
    return spline
