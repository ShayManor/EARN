"""Contracts between environments, methods, and the harness.

The harness never adds noise to actions and has no method-specific branches. Anything a method does
to an action happens inside its own `act()`, so the difference between methods is auditable there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class EnvSpec:
    obs_dim: int  # includes the trailing context dimension filled from `method.context()`
    act_dim: int
    control_hz: float
    lap_length_m: float
    action_names: Tuple[str, ...]
    # Physical full-scale of each normalized action axis, for mapping paper ranges into [-1, 1].
    action_scale: Tuple[float, ...]
    nominal_steps_per_lap: int


@dataclass
class Transition:
    obs: np.ndarray
    action: np.ndarray  # the clipped action actually sent to the robot
    a_prior: np.ndarray
    reward: float
    next_obs: np.ndarray
    next_a_prior: np.ndarray
    done: bool  # True only for a safety violation (true MDP termination)
    truncated: bool  # True at lap completion or step cap (bootstrap through it)
    info: Dict[str, Any] = field(default_factory=dict)


class OnlineMethod:
    """Base class. Subclasses own their learner, replay, schedule, and update cadence."""

    key: str = "base"
    #: Paper the method implements, recorded in result files.
    citation: str = ""

    def begin_run(self, spec: EnvSpec, seed: int) -> None:
        self.spec = spec
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.training = True

    def set_training(self, training: bool) -> None:
        """False during frozen evaluation: `act()` is deterministic and `observe()` is not called."""
        self.training = bool(training)

    def begin_lap(self, lap_idx: int) -> None:
        """`lap_idx` counts training laps from 1. Lap-boundary updates and sync belong here."""

    def context(self) -> float:
        """Value for the trailing observation dimension. Must stay 0.0 for unconditioned methods."""
        return 0.0

    def act(self, obs: np.ndarray, a_prior: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def authority(self) -> float:
        """RL share of the last action in [0, 1], for logging only."""
        return 0.0

    def observe(self, t: Transition) -> None:
        """Called once per control tick during training. Per-step updates belong here."""

    def end_lap(self, summary: Dict[str, Any]) -> None:
        """Called after each training lap with that lap's metrics."""

    def lap_label(self) -> str:
        return ""

    def diagnostics(self) -> Dict[str, Any]:
        return {}


class OnlineEnv:
    spec: EnvSpec

    def start_run(self, seed: int) -> None:
        raise NotImplementedError

    def begin_lap(self) -> None:
        raise NotImplementedError

    def observation(self, context: float) -> np.ndarray:
        raise NotImplementedError

    def prior_action(self) -> np.ndarray:
        raise NotImplementedError

    def step_info(self) -> Dict[str, Any]:
        """Keys: `s_frac` (lap progress in [0, 1)), `step_in_lap`, plus env extras."""
        raise NotImplementedError

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        """Apply one action. Returns `reward`, `crashed`, `crash_reason`, `lap_complete`, `metrics`."""
        raise NotImplementedError

    def recover(self) -> None:
        raise NotImplementedError

    def max_steps_per_lap(self) -> int:
        raise NotImplementedError
