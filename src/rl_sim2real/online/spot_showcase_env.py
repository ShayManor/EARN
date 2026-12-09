"""Spot showcase tasks: `SpotSimEnv` plus task kwargs that apply to every method alike.

Nothing here reads the method, sync mode, or lap index. The mismatch terms depend only on the commanded action and
the robot state.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional

import numpy as np

from rl_sim2real.online.envs import SpotSimEnv, _NoJumpDisturbanceClient
from rl_sim2real.spot_real.spot_client import SimSpotFigure8Client

OVAL = "results/spot_oval_real/track/figure8_spline.json"


def _mismatch_client(base, delay_ticks: int, slip_gain: float, wz_gain: float, drift_mps: float):
    class Client(base):
        """Command delay, extra centrifugal slip, yaw-rate gain error, and constant lateral drift in the body frame."""

        def __init__(self, seed: int = 42) -> None:
            super().__init__(seed=seed)
            self._queue = deque()

        def send_velocity(self, vx, vy, wz, duration=None):
            self._queue.append((float(vx), float(vy), float(wz)))
            if len(self._queue) <= delay_ticks:
                vx, vy, wz = 0.0, 0.0, 0.0
            else:
                vx, vy, wz = self._queue.popleft()
            super().send_velocity(vx, vy, wz * wz_gain, duration)
            lateral = drift_mps + slip_gain * -0.36 * self.vx * self.wz
            c, s = np.cos(self.yaw), np.sin(self.yaw)
            self.x += -s * lateral * self.control_period
            self.y += c * lateral * self.control_period

        def stop(self):
            super().stop()
            self._queue.clear()

        def set_pose(self, x, y, yaw):
            super().set_pose(x, y, yaw)
            self._queue.clear()

    return Client


class SpotShowcaseEnv(SpotSimEnv):
    def __init__(
        self,
        crash_penalty: float = 0.0,
        cte_weight: float = 0.0,
        delay_ticks: int = 0,
        slip_gain: float = 0.0,
        wz_gain: float = 1.0,
        drift_mps: float = 0.0,
        spline_path: Optional[str] = OVAL,
        **kw: Any,
    ) -> None:
        super().__init__(spline_path=spline_path, **kw)
        self.crash_penalty = float(crash_penalty)
        self.cte_weight = float(cte_weight)
        self.mismatch = dict(delay_ticks=int(delay_ticks), slip_gain=float(slip_gain), wz_gain=float(wz_gain), drift_mps=float(drift_mps))

    def start_run(self, seed: int) -> None:
        super().start_run(seed)
        base = SimSpotFigure8Client if self.jump_disturbance else _NoJumpDisturbanceClient
        self.client = _mismatch_client(base, **self.mismatch)(seed=seed)
        self._place_at_start()

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        res = super().step(action)
        res["reward"] += -self.cte_weight * float(self.frenet["e_y"]) ** 2 - (self.crash_penalty if res["crashed"] else 0.0)
        return res
