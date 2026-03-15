"""
TRACE: Trajectory of Reliance Across Cumulative Experience
==========================================================
A Python implementation of the TRACE model for analysing human
reliance on AI in trial-level decision-making datasets.

Reference
---------
Naiseh, M. et al. (2026). Reliance as a Trajectory: The TRACE Model
of Dynamic Human Reliance on AI. [journal TBC]

Quick start
-----------
>>> import trace_model as trace
>>> df = trace.compute_trajectories_by_participant(your_df)
>>> stats = trace.compute_stats_by_participant(df)
>>> fig, ax = trace.plot_state_space(df, participant_col="participant_id")
"""

from .core import (
    classify_trials,
    compute_trajectories,
    compute_trajectories_by_participant,
    compute_trajectory_stats,
    compute_stats_by_participant,
    estimate_lambda,
    estimate_epsilon,
    get_quadrant,
    TrajectoryStats,
)

from .plot import (
    plot_state_space,
    plot_trajectories,
    plot_trial_type_distribution,
    plot_asymmetry_ratio,
)

__version__ = "0.1.0"
__author__  = "Naiseh et al."
__all__ = [
    "classify_trials",
    "compute_trajectories",
    "compute_trajectories_by_participant",
    "compute_trajectory_stats",
    "compute_stats_by_participant",
    "estimate_lambda",
    "estimate_epsilon",
    "get_quadrant",
    "TrajectoryStats",
    "plot_state_space",
    "plot_trajectories",
    "plot_trial_type_distribution",
    "plot_asymmetry_ratio",
]
