"""`SpotHardwareEnv`: the `SpotSimEnv` task on any `SpotClient`, paced in real time at 20 Hz.

Spec, reward, prior, shield, observation, and metrics come from `SpotSimEnv` itself, so the two cannot
drift apart. Only pacing, timing records, anchoring, and recovery differ.

The harness runs learner updates synchronously inside `method.observe()`, between `step()` calls. No
update is ever skipped here: a tick that misses its deadline is sent late, counted, and the tick grid
restarts from that send, with no catch-up ticks.

Tick order: wait for the deadline, send the action, read the state. The state read directly after a
send carries none of that action's effect, so on hardware each action acts one tick later than in
`SpotSimEnv`, whose simulated client integrates inside `send_velocity`.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from rl_sim2real.online.base import EnvSpec, OnlineEnv
from rl_sim2real.online.envs import HARDWARE_SPLINE, CleanPurePursuit, SpotSimEnv
from rl_sim2real.spot_real.controllers import (
    ACT_DIM_SPOT_F8,
    OBS_DIM_SPOT_F8,
    SpotCorridorShield,
    SpotPurePursuitController,
)
from rl_sim2real.spot_real.frenet_spline import TrackSpline
from rl_sim2real.spot_real.spot_client import RunFrame, SimSpotFigure8Client, SpotClient, wrap_angle

HARDWARE_FRAME = HARDWARE_SPLINE.parent / "run_frame.json"
# `SpotClient.send_velocity` commands expire after this long, and the robot then halts by itself.
COMMAND_EXPIRY_S = 0.45
# Same limit as `spot_figure8_cli.py`: farther than this from the start, autonomous walk-back refuses.
MAX_ANCHOR_DIST_M = 4.8
# Walking back without the tag: limit for the whole track, and the vision pose radius of a robot that just booted.
MAX_BLIND_DIST_M = 8.0
FRESH_BOOT_RADIUS_M = 1.0
# The `recovered` tolerances of `SpotCorridorShield.recover_to_spline_start`.
AT_START_DIST_M = 0.20
AT_START_HDG_RAD = 0.22


class RecoveryFailed(RuntimeError):
    """The robot did not reach the spline start. The robot has been stopped; the run must not continue."""


class SpotHardwareEnv(OnlineEnv):
    """Figure-8 task on a saved spline and fiducial frame, driven through a `SpotClient`.

    The caller owns `connect()` and `acquire()` ordering through the methods of the same name. `sim_mode`
    and `paced` default to True and False for `SimSpotFigure8Client`, and to the reverse otherwise.
    Without pacing nothing sleeps, and compute is still scored against the 50 ms tick.
    """

    def __init__(
        self,
        client: SpotClient,
        spline_path: Any = HARDWARE_SPLINE,
        frame_path: Any = HARDWARE_FRAME,
        v_target_m_s: float = 0.70,
        clean_prior: bool = False,
        max_cte_m: float = 0.42,
        sim_mode: Optional[bool] = None,
        paced: Optional[bool] = None,
        tag_timeout_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.spline_path, self.frame_path = str(spline_path), str(frame_path)
        self.spline = TrackSpline.load(Path(spline_path))
        self.frame = RunFrame.load(Path(frame_path))
        self.v_target_m_s = float(v_target_m_s)
        self.clean_prior = bool(clean_prior)
        self.shield = SpotCorridorShield(max_cte_m=max_cte_m)
        self.sim_mode = isinstance(client, SimSpotFigure8Client) if sim_mode is None else bool(sim_mode)
        self.paced = (not self.sim_mode) if paced is None else bool(paced)
        self.tag_timeout_s = float(tag_timeout_s)
        self.resume_origin: Optional[List[float]] = None
        self._clock, self._sleep = clock, sleep
        hz = 20.0
        self.spec = EnvSpec(
            obs_dim=OBS_DIM_SPOT_F8,
            act_dim=ACT_DIM_SPOT_F8,
            control_hz=hz,
            lap_length_m=float(self.spline.lap_length),
            action_names=("vx", "vy", "wz"),
            action_scale=(1.5, 0.5, 1.5),
            nominal_steps_per_lap=int(round(self.spline.lap_length / 0.58 * hz)),
        )
        self._dt = 1.0 / hz
        self._prev_action = np.zeros(ACT_DIM_SPOT_F8, dtype=np.float64)
        self.recoveries: List[Dict[str, Any]] = []
        self._deadline: Optional[float] = None
        self._t_ready: Optional[float] = None
        self._t_last_send: Optional[float] = None
        self._read_s = 0.0
        self._reset_lap_log()

    # Task definition shared verbatim with the simulated environment.
    observation = SpotSimEnv.observation
    prior_action = SpotSimEnv.prior_action
    step_info = SpotSimEnv.step_info
    max_steps_per_lap = SpotSimEnv.max_steps_per_lap

    def connect(self) -> None:
        """Authenticate without taking the lease."""
        self.client.connect()

    def acquire(self) -> None:
        """Register E-stop, take the lease, power on, and stand."""
        self.client.acquire()

    def safe_stop(self) -> None:
        self.client.stop()

    def close(self) -> None:
        """Stop, sit through a safe power-off, and return the lease."""
        self.client.release()

    def start_run(self, seed: int) -> None:
        pp_cls = CleanPurePursuit if self.clean_prior else SpotPurePursuitController
        self.pp = pp_cls(spline=self.spline, vel_limits=self.client.vel_limits, v_target_m_s=self.v_target_m_s)
        self._prev_action = np.zeros(ACT_DIM_SPOT_F8, dtype=np.float64)
        self._anchor_on_fiducial()
        self._walk_to_start()
        self._reset_lap_log()
        self._mark_idle()
        self._step = 0
        self._read_state()
        self._s_lap_start = float(self.frenet["s_unwrapped"])

    def _anchor_on_fiducial(self) -> None:
        """Re-anchor on the saved frame's tag. The vision frame of the saved file belongs to an older boot,
        so without a fresh detection no pose in it can be trusted and the robot must not walk."""
        tag = self.client.wait_for_tag(tag_id=self.frame.tag_id, timeout=self.tag_timeout_s)
        if tag is None:
            self._anchor_on_saved_origin()
            return
        tag_id, pose = tag
        self.frame.origin = (float(pose[0]), float(pose[1]), float(pose[2]))
        self.frame.tag_id = int(tag_id)
        dist, _ = self._error_to_start()
        if dist > MAX_ANCHOR_DIST_M:
            raise RuntimeError(f"Spot is {dist:.2f} m from the spline start (limit {MAX_ANCHOR_DIST_M} m). Move it closer.")

    def _anchor_on_saved_origin(self) -> None:
        """Resume off the tag: the last frame of this session holds until a reboot resets the vision frame.
        The walk back ends with a tag refresh at the start, which removes any drift in the saved origin."""
        missing = f"AprilTag #{self.frame.tag_id} not visible. Stand Spot in front of it and retry."
        if self.resume_origin is None:
            raise RuntimeError(missing)
        st = self.client.get_state()
        if math.hypot(st["x"], st["y"]) < FRESH_BOOT_RADIUS_M:
            raise RuntimeError(f"{missing} Spot looks freshly booted, so the saved frame is not valid.")
        self.frame.origin = (float(self.resume_origin[0]), float(self.resume_origin[1]), float(self.resume_origin[2]))
        dist, _ = self._error_to_start()
        if dist > MAX_BLIND_DIST_M:
            raise RuntimeError(f"{missing} The saved frame puts Spot {dist:.2f} m from the start, limit {MAX_BLIND_DIST_M} m.")
        print(f"[suite] tag not visible, walking back {dist:.2f} m on the saved frame", flush=True)

    def _error_to_start(self) -> Tuple[float, float]:
        st = self.client.get_state()
        rx, ry, ryaw = self.frame.to_run(st["x"], st["y"], st["yaw"])
        x0, y0, psi0, _ = self.spline.query_at_s(0.0)
        return math.hypot(x0 - rx, y0 - ry), abs(wrap_angle(psi0 - ryaw))

    def _at_start(self) -> bool:
        dist, hdg = self._error_to_start()
        return dist < AT_START_DIST_M and hdg < AT_START_HDG_RAD

    def _walk_to_start(self) -> Dict[str, Any]:
        """Closed-loop walk to `s = 0`. `recover_to_spline_start` scores itself before its final tag refresh,
        so the pose is re-checked in the refreshed frame, with one more walk if the refresh moved the start."""
        walk = lambda: SpotCorridorShield.recover_to_spline_start(
            self.client, self.frame, self.spline, sim_mode=self.sim_mode
        )
        rec = walk()
        retried = bool(rec["recovered"]) and not self._at_start()
        if retried:
            rec = walk()
        ok = bool(rec["recovered"]) and self._at_start()
        rec = {**rec, "recovered": ok, "retried_after_reanchor": retried, "frame_origin": list(self.frame.origin)}
        self.recoveries.append(rec)
        self._lap_recoveries.append(rec)
        if not ok:
            self.client.stop()
            raise RecoveryFailed(f"Spot did not reach the spline start: {rec}")
        return rec

    def _read_state(self) -> None:
        t0 = self._clock()
        SpotSimEnv._read_state(self)
        self._read_s = self._clock() - t0

    def begin_lap(self) -> None:
        self._read_state()
        self._s_lap_start = float(self.frenet["s_unwrapped"])
        self._step = 0
        self._first_tick = True

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        t_entry = self._clock()
        compute_s = 0.0 if self._t_ready is None else t_entry - self._t_ready
        late_s = 0.0 if self._deadline is None else t_entry - self._deadline
        if self.paced and late_s < 0.0:
            self._sleep(-late_s)
        t_send = self._clock()
        wake_late_s = t_send - self._deadline if self.paced and self._deadline is not None and late_s <= 0.0 else 0.0

        res = SpotSimEnv.step(self, action)
        t_read = self._clock()
        if res["crashed"]:
            # The harness runs `method.observe()` before `recover()`, and that can hold a learner burst.
            self.client.stop()

        if self.paced and self._deadline is not None and late_s <= 0.0:
            self._deadline += self._dt
        else:
            self._deadline = (t_send if self.paced else t_read) + self._dt
        self._lap_log["max_wake_late_ms"] = max(self._lap_log["max_wake_late_ms"], wake_late_s * 1e3)
        self._record_tick(np.asarray(action, dtype=np.float64), res, t_send, t_read, compute_s, late_s)
        self._t_last_send = t_send
        self._t_ready = self._clock()
        return res

    def _record_tick(self, action, res, t_send, t_read, compute_s, late_s) -> None:
        log = self._lap_log
        if log["t0"] is None:
            log["t0"] = t_send
        log["t_last"] = t_read
        log["ticks"] += 1
        read_ms = self._read_s * 1e3
        send_ms = (t_read - t_send) * 1e3 - read_ms
        log["max_send_ms"] = max(log["max_send_ms"], send_ms)
        log["max_read_ms"] = max(log["max_read_ms"], read_ms)
        if self._t_last_send is not None and t_send - self._t_last_send > COMMAND_EXPIRY_S:
            log["command_lapses"] += 1

        compute_ms, late_ms = compute_s * 1e3, late_s * 1e3
        if self._first_tick:
            # Holds end_lap, checkpointing, and the method's lap-boundary work, such as imitation.
            log["boundary_gap_ms"] = compute_ms
            log["boundary_overrun"] = int(late_s > 0.0)
            self._first_tick = False
        else:
            log["compute_sum_ms"] += compute_ms
            log["compute_n"] += 1
            log["max_compute_ms"] = max(log["max_compute_ms"], compute_ms)
            if late_s > 0.0:
                log["overruns"] += 1
                log["max_overrun_ms"] = max(log["max_overrun_ms"], late_ms)

        m = res["metrics"]
        self._lap_ticks.append(
            {
                "t": round(t_send - log["t0"], 4),
                "x": round(m["x"], 4),
                "y": round(m["y"], 4),
                "yaw": round(float(self.ryaw), 4),
                "s": round(float(self.frenet["s"]), 4),
                "e_y_cm": round(float(self.frenet["signed_cte_cm"]), 3),
                "e_psi_deg": round(float(self.frenet["e_psi_deg"]), 3),
                "vx": round(float(self.state["vx"]), 4),
                "vy": round(float(self.state["vy"]), 4),
                "wz": round(float(self.state["wz"]), 4),
                "tilt_deg": round(m["tilt_deg"], 3),
                "a": [round(float(v), 4) for v in action],
                "r": round(float(res["reward"]), 4),
                "compute_ms": round(compute_ms, 2),
                "late_ms": round(max(0.0, late_ms), 2),
                "crashed": int(res["crashed"]),
            }
        )

    def recover(self) -> None:
        self.client.stop()
        self._prev_action = np.zeros(ACT_DIM_SPOT_F8, dtype=np.float64)
        self._mark_idle()
        self._walk_to_start()

    def _mark_idle(self) -> None:
        self._deadline = None
        self._t_ready = None
        self._t_last_send = None

    def _reset_lap_log(self) -> None:
        self._first_tick = True
        self._lap_ticks: List[Dict[str, Any]] = []
        self._lap_recoveries: List[Dict[str, Any]] = []
        self._lap_log: Dict[str, Any] = {
            "t0": None,
            "t_last": None,
            "ticks": 0,
            "overruns": 0,
            "max_overrun_ms": 0.0,
            "compute_sum_ms": 0.0,
            "compute_n": 0,
            "max_compute_ms": 0.0,
            "boundary_gap_ms": 0.0,
            "boundary_overrun": 0,
            "max_send_ms": 0.0,
            "max_read_ms": 0.0,
            "max_wake_late_ms": 0.0,
            "command_lapses": 0,
        }

    def take_lap_log(self) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Return and clear `(timing summary, per-tick telemetry)` for the ticks since the last call."""
        log, ticks, recoveries = self._lap_log, self._lap_ticks, self._lap_recoveries
        self._reset_lap_log()
        timing = {
            "ticks": log["ticks"],
            "overruns": log["overruns"],
            "max_overrun_ms": round(log["max_overrun_ms"], 2),
            "mean_compute_ms": round(log["compute_sum_ms"] / max(1, log["compute_n"]), 2),
            "max_compute_ms": round(log["max_compute_ms"], 2),
            "boundary_gap_ms": round(log["boundary_gap_ms"], 2),
            "boundary_overrun": log["boundary_overrun"],
            "max_send_ms": round(log["max_send_ms"], 2),
            "max_read_ms": round(log["max_read_ms"], 2),
            "max_latency_ms": round(log["max_send_ms"] + log["max_read_ms"], 2),
            "max_wake_late_ms": round(log["max_wake_late_ms"], 2),
            "command_lapses": log["command_lapses"],
            "wall_lap_s": round(log["t_last"] - log["t0"], 3) if log["ticks"] else 0.0,
            "recoveries": recoveries,
        }
        return timing, ticks

    def meta(self) -> Dict[str, Any]:
        return {
            "client": type(self.client).__name__,
            "paced": self.paced,
            "sim_mode": self.sim_mode,
            "spline_path": self.spline_path,
            "frame_path": self.frame_path,
            "lap_length_m": float(self.spline.lap_length),
            "tag_id": self.frame.tag_id,
            "frame_origin": list(self.frame.origin),
            "v_target_m_s": self.v_target_m_s,
            "clean_prior": self.clean_prior,
            "max_cte_m": self.shield.max_cte_m,
            "recoveries": self.recoveries,
        }
