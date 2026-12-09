"""Boston Dynamics Spot Real-Hardware & Simulation Figure-8 Experiment Package."""

from rl_sim2real.spot_real.controllers import (
    ACT_DIM_SPOT_F8,
    BASELINE_DISPLAY_NAMES,
    BASELINE_METHOD_KEYS,
    OBS_DIM_SPOT_F8,
    SpotCorridorShield,
    SpotHolonomicActorPolicy,
    SpotPurePursuitController,
    build_spot_f8_obs,
    run_spot_figure8_laps,
)
from rl_sim2real.spot_real.experiment_suite import (
    EXP1_DEFAULT_SPEEDS,
    EXP2_DEFAULT_PP_LAPS,
    EXP4_SYNC_MODES,
    EXP5_ALPHA_VALUES,
    SpotFigure8ExperimentSuite,
    bootstrap_ci_95,
    plot_spot_figure8_suite,
    slice_run_to_laps,
)
from rl_sim2real.spot_real.frenet_spline import (
    TrackSpline,
    record_walked_figure8,
    simulate_walked_figure8_points,
)
from rl_sim2real.spot_real.spot_client import (
    RunFrame,
    SimSpotFigure8Client,
    SpotClient,
    yaw_to_cos_sin,
)

__all__ = [
    "ACT_DIM_SPOT_F8",
    "BASELINE_DISPLAY_NAMES",
    "BASELINE_METHOD_KEYS",
    "EXP1_DEFAULT_SPEEDS",
    "EXP2_DEFAULT_PP_LAPS",
    "EXP4_SYNC_MODES",
    "EXP5_ALPHA_VALUES",
    "OBS_DIM_SPOT_F8",
    "RunFrame",
    "SimSpotFigure8Client",
    "SpotClient",
    "SpotCorridorShield",
    "SpotFigure8ExperimentSuite",
    "SpotHolonomicActorPolicy",
    "SpotPurePursuitController",
    "TrackSpline",
    "bootstrap_ci_95",
    "build_spot_f8_obs",
    "plot_spot_figure8_suite",
    "record_walked_figure8",
    "run_spot_figure8_laps",
    "simulate_walked_figure8_points",
    "slice_run_to_laps",
    "yaw_to_cos_sin",
]
