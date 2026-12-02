"""
TRACE: Trajectory of Reliance Across Cumulative Experience
==========================================================
A Python implementation of the TRACE model for analysing human reliance
on AI in trial-level decision-making datasets.

Reliance is represented as a trajectory through a two-dimensional state --
a following tendency F(t) and a resistance tendency Res(t) -- updated by the
four outcomes of AI correctness crossed with the user's choice, and read out
through a signal-detection decision rule whose two response rates are RAIR
and RSR.

Reference
---------
Naiseh, M. (2026). Reliance as a Trajectory: The TRACE Model of Dynamic
Human Reliance on AI. Manuscript under review.

Quick start
-----------
>>> import trace as trace_model
>>> types = trace_model.classify_trials(ai_rec, human_dec, truth)
>>> traj  = trace_model.compute_trajectories(types)
>>> fig, ax = trace_model.plot_state_space(traj)

Fitting the model to data is in the `analysis/` scripts at the repository
root; `trace.model` holds the likelihood they use.
"""

from . import model

from .core import (
    DEFAULT_PARAMS,
    classify_trials,
    compute_trajectories,
    compute_trajectories_by_participant,
    estimate_gamma_D,
    estimate_lambda,
    generate_decision,
    get_quadrant,
    run_full_trace,
    trace_decision,
    trace_transfer,
    trace_update,
)

from .plot import (
    plot_state_space,
    plot_trajectories,
    plot_trial_type_distribution,
    plot_asymmetry_ratio,
)

__version__ = "0.2.0"
__author__ = "Mohammad Naiseh"
__all__ = [
    "model",
    "DEFAULT_PARAMS",
    "classify_trials",
    "compute_trajectories",
    "compute_trajectories_by_participant",
    "estimate_gamma_D",
    "estimate_lambda",
    "generate_decision",
    "get_quadrant",
    "run_full_trace",
    "trace_decision",
    "trace_transfer",
    "trace_update",
    "plot_state_space",
    "plot_trajectories",
    "plot_trial_type_distribution",
    "plot_asymmetry_ratio",
]
