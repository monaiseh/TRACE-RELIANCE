"""
trace/core.py
=============
Core algorithm for the TRACE model:
Trajectory of Reliance Across Cumulative Experience.

Reference
---------
Naiseh, M. et al. (2026). Reliance as a Trajectory: The TRACE Model of
Dynamic Human Reliance on AI. [journal TBC]

Trial types
-----------
  A  —  AI correct   + human followed    (appropriate reliance)
  B  —  AI correct   + human resisted    (under-reliance error)
  C  —  AI incorrect + human resisted    (appropriate self-reliance)
  D  —  AI incorrect + human followed    (over-reliance error)
"""

import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


# ── Trial classification ──────────────────────────────────────────────────────

TRIAL_TYPES = {"A", "B", "C", "D"}

def classify_trials(
    ai_recommendation,
    human_decision,
    ground_truth,
) -> pd.Series:
    """
    Classify each trial into one of the four TRACE trial types.

    Parameters
    ----------
    ai_recommendation : array-like
        What the AI advised on each trial (any binary-compatible values,
        e.g. 0/1, True/False, 'cat'/'dog').
    human_decision : array-like
        What the participant decided on each trial (same encoding).
    ground_truth : array-like
        The correct answer on each trial (same encoding).

    Returns
    -------
    pd.Series of str
        Trial type label for each trial: 'A', 'B', 'C', or 'D'.

    Examples
    --------
    >>> classify_trials([1, 1, 0, 0], [1, 0, 0, 1], [1, 1, 0, 0])
    0    A
    1    B
    2    C
    3    D
    dtype: object
    """
    ai  = pd.array(ai_recommendation)
    hum = pd.array(human_decision)
    gt  = pd.array(ground_truth)

    ai_correct    = np.array(ai == gt,  dtype=bool)
    human_follows = np.array(hum == ai, dtype=bool)

    conditions = [
        ai_correct  &  human_follows,   # A
        ai_correct  & ~human_follows,   # B
        ~ai_correct & ~human_follows,   # C
        ~ai_correct &  human_follows,   # D
    ]
    labels = ["A", "B", "C", "D"]

    result = pd.Series([""] * len(ai), dtype=str)
    for cond, label in zip(conditions, labels):
        result[cond] = label

    return result


# ── Trajectory computation ────────────────────────────────────────────────────

def compute_trajectories(
    trial_types: pd.Series,
    burn_in: int = 5,
) -> pd.DataFrame:
    """
    Compute running RAIR(t) and RSR(t) for a single participant session.

    RAIR(t) = count(Type A up to t) / count(AI-correct trials up to t)
    RSR(t)  = count(Type C up to t) / count(AI-incorrect trials up to t)

    These are the observable estimates of the latent following tendency
    F(t) and resistance tendency Res(t) in the TRACE state space.

    Parameters
    ----------
    trial_types : pd.Series
        Trial type labels ('A', 'B', 'C', 'D') in trial order.
    burn_in : int, default 5
        Number of initial trials to mark as unreliable (NaN) due to
        small-sample instability of running averages.

    Returns
    -------
    pd.DataFrame with columns:
        trial       — trial index (1-based)
        trial_type  — trial type label
        rair        — running RAIR(t); NaN during burn-in
        rsr         — running RSR(t); NaN during burn-in
        n_ai_correct    — cumulative count of AI-correct trials
        n_ai_incorrect  — cumulative count of AI-incorrect trials
    """
    types = trial_types.reset_index(drop=True)
    n = len(types)

    rair = np.full(n, np.nan)
    rsr  = np.full(n, np.nan)
    n_correct   = np.zeros(n, dtype=int)
    n_incorrect = np.zeros(n, dtype=int)

    cum_a = cum_b = cum_c = cum_d = 0

    for i, t in enumerate(types):
        if   t == "A": cum_a += 1
        elif t == "B": cum_b += 1
        elif t == "C": cum_c += 1
        elif t == "D": cum_d += 1

        ai_corr   = cum_a + cum_b   # AI was correct on A and B trials
        ai_incorr = cum_c + cum_d   # AI was wrong  on C and D trials

        n_correct[i]   = ai_corr
        n_incorrect[i] = ai_incorr

        if i >= burn_in:
            rair[i] = cum_a / ai_corr   if ai_corr   > 0 else np.nan
            rsr[i]  = cum_c / ai_incorr if ai_incorr > 0 else np.nan

    return pd.DataFrame({
        "trial":          np.arange(1, n + 1),
        "trial_type":     types.values,
        "rair":           rair,
        "rsr":            rsr,
        "n_ai_correct":   n_correct,
        "n_ai_incorrect": n_incorrect,
    })


def compute_trajectories_by_participant(
    df: pd.DataFrame,
    participant_col: str = "participant_id",
    trial_col: str = "trial",
    ai_col: str = "ai_recommendation",
    human_col: str = "human_decision",
    gt_col: str = "ground_truth",
    burn_in: int = 5,
) -> pd.DataFrame:
    """
    Apply classify_trials + compute_trajectories to every participant
    in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Trial-level dataset. Must contain columns for participant ID,
        trial number, AI recommendation, human decision, and ground truth.
    participant_col : str
        Column name for participant identifier.
    trial_col : str
        Column name for trial number (used for sorting within participant).
    ai_col, human_col, gt_col : str
        Column names for AI recommendation, human decision, ground truth.
    burn_in : int
        Passed to compute_trajectories.

    Returns
    -------
    pd.DataFrame
        Original df with added columns: trial_type, rair, rsr,
        n_ai_correct, n_ai_incorrect.
    """
    results = []
    for pid, group in df.groupby(participant_col):
        group = group.sort_values(trial_col).reset_index(drop=True)
        types = classify_trials(
            group[ai_col], group[human_col], group[gt_col]
        )
        traj = compute_trajectories(types, burn_in=burn_in)
        group = group.copy()
        group["trial_type"]     = traj["trial_type"].values
        group["rair"]           = traj["rair"].values
        group["rsr"]            = traj["rsr"].values
        group["n_ai_correct"]   = traj["n_ai_correct"].values
        group["n_ai_incorrect"] = traj["n_ai_incorrect"].values
        results.append(group)

    return pd.concat(results, ignore_index=True)


# ── Trajectory statistics ─────────────────────────────────────────────────────

def get_quadrant(rair: float, rsr: float) -> str:
    """Return the TRACE state space quadrant for a given [rair, rsr] point."""
    if np.isnan(rair) or np.isnan(rsr):
        return "unknown"
    if rair >= 0.5 and rsr >= 0.5:
        return "appropriate_reliance"
    elif rair >= 0.5 and rsr < 0.5:
        return "over_reliance"
    elif rair < 0.5 and rsr >= 0.5:
        return "under_reliance"
    else:
        return "disengagement"


@dataclass
class TrajectoryStats:
    """Summary statistics for a single participant's TRACE trajectory."""
    participant_id:     object  = None
    n_trials:           int     = 0
    n_type_a:           int     = 0
    n_type_b:           int     = 0
    n_type_c:           int     = 0
    n_type_d:           int     = 0
    rair_final:         float   = np.nan
    rsr_final:          float   = np.nan
    rair_slope:         float   = np.nan
    rsr_slope:          float   = np.nan
    stabilisation_trial: Optional[int] = None
    final_quadrant:     str     = "unknown"
    asymmetry_ratio:    float   = np.nan    # gamma_D estimate
    alpha_a_hat:        float   = np.nan
    alpha_c_hat:        float   = np.nan

    def to_dict(self) -> dict:
        return {
            "participant_id":      self.participant_id,
            "n_trials":            self.n_trials,
            "n_type_a":            self.n_type_a,
            "n_type_b":            self.n_type_b,
            "n_type_c":            self.n_type_c,
            "n_type_d":            self.n_type_d,
            "rair_final":          self.rair_final,
            "rsr_final":           self.rsr_final,
            "rair_slope":          self.rair_slope,
            "rsr_slope":           self.rsr_slope,
            "stabilisation_trial": self.stabilisation_trial,
            "final_quadrant":      self.final_quadrant,
            "asymmetry_ratio":     self.asymmetry_ratio,
            "alpha_a_hat":         self.alpha_a_hat,
            "alpha_c_hat":         self.alpha_c_hat,
        }


def compute_trajectory_stats(
    traj_df: pd.DataFrame,
    participant_id=None,
    stability_window: int = 5,
    stability_threshold: float = 0.05,
    min_type_d_for_gamma: int = 5,
) -> TrajectoryStats:
    """
    Compute trajectory-level statistics for a single participant.

    Parameters
    ----------
    traj_df : pd.DataFrame
        Output of compute_trajectories (one participant).
    participant_id : optional
        Label to attach to the result.
    stability_window : int
        Window size for stabilisation trial detection.
    stability_threshold : float
        Maximum RAIR change over the window to declare stabilisation.
    min_type_d_for_gamma : int
        Minimum Type D events needed to estimate asymmetry_ratio.

    Returns
    -------
    TrajectoryStats
    """
    stats = TrajectoryStats(participant_id=participant_id)
    types = traj_df["trial_type"]
    rair  = traj_df["rair"].values
    rsr   = traj_df["rsr"].values

    stats.n_trials = len(traj_df)
    stats.n_type_a = int((types == "A").sum())
    stats.n_type_b = int((types == "B").sum())
    stats.n_type_c = int((types == "C").sum())
    stats.n_type_d = int((types == "D").sum())

    # Final values
    valid_rair = rair[~np.isnan(rair)]
    valid_rsr  = rsr[~np.isnan(rsr)]
    if len(valid_rair): stats.rair_final = float(valid_rair[-1])
    if len(valid_rsr):  stats.rsr_final  = float(valid_rsr[-1])

    # Slopes via linear regression on valid portion
    t_idx = np.arange(len(rair))
    valid_mask_r = ~np.isnan(rair)
    valid_mask_s = ~np.isnan(rsr)
    if valid_mask_r.sum() >= 2:
        stats.rair_slope = float(np.polyfit(t_idx[valid_mask_r], rair[valid_mask_r], 1)[0])
    if valid_mask_s.sum() >= 2:
        stats.rsr_slope  = float(np.polyfit(t_idx[valid_mask_s], rsr[valid_mask_s],  1)[0])

    # Stabilisation trial
    for i in range(stability_window, len(rair)):
        window = rair[i - stability_window:i]
        if not np.any(np.isnan(window)):
            if np.max(window) - np.min(window) < stability_threshold:
                stats.stabilisation_trial = int(traj_df["trial"].iloc[i])
                break

    # Final quadrant
    stats.final_quadrant = get_quadrant(stats.rair_final, stats.rsr_final)

    # Asymmetry ratio (gamma_D estimate)
    if stats.n_type_d >= min_type_d_for_gamma and stats.n_type_a >= 2:
        delta_rair_d = _compute_deltas(rair, types, "D")
        delta_rair_a = _compute_deltas(rair, types, "A")
        if len(delta_rair_d) and len(delta_rair_a):
            mean_d = np.mean(np.abs(delta_rair_d))
            mean_a = np.mean(np.abs(delta_rair_a))
            if mean_a > 0:
                stats.asymmetry_ratio = float(mean_d / mean_a)
    elif stats.n_type_d < min_type_d_for_gamma:
        warnings.warn(
            f"Only {stats.n_type_d} Type D events — asymmetry_ratio not estimated. "
            f"Minimum required: {min_type_d_for_gamma}.",
            UserWarning, stacklevel=2
        )

    # alpha_A and alpha_C estimates
    delta_a = _compute_deltas(rair, types, "A")
    delta_c = _compute_deltas(rsr,  types, "C")
    if len(delta_a): stats.alpha_a_hat = float(np.mean(delta_a))
    if len(delta_c): stats.alpha_c_hat = float(np.mean(delta_c))

    return stats


def _compute_deltas(series: np.ndarray, types: pd.Series, target_type: str) -> np.ndarray:
    """Return the changes in series immediately following each target_type trial."""
    deltas = []
    t_arr = types.reset_index(drop=True).values
    for i in range(1, len(series)):
        if t_arr[i - 1] == target_type:
            if not np.isnan(series[i]) and not np.isnan(series[i - 1]):
                deltas.append(series[i] - series[i - 1])
    return np.array(deltas)


def compute_stats_by_participant(
    df: pd.DataFrame,
    participant_col: str = "participant_id",
    **kwargs,
) -> pd.DataFrame:
    """
    Compute TrajectoryStats for every participant in a trajectory DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Output of compute_trajectories_by_participant.
    participant_col : str
        Column name for participant identifier.
    **kwargs
        Passed to compute_trajectory_stats.

    Returns
    -------
    pd.DataFrame where each row is one participant's TrajectoryStats.
    """
    rows = []
    for pid, group in df.groupby(participant_col):
        traj = group.reset_index(drop=True)
        stats = compute_trajectory_stats(traj, participant_id=pid, **kwargs)
        rows.append(stats.to_dict())
    return pd.DataFrame(rows)


# ── Transfer function ─────────────────────────────────────────────────────────

def estimate_lambda(
    session1_final: pd.DataFrame,
    session2_initial: pd.DataFrame,
    participant_col: str = "participant_id",
    rair_col: str = "rair_final",
    rsr_col: str = "rsr_final",
) -> dict:
    """
    Estimate the TRACE transfer weight lambda from two-session data.

    Lambda is estimated as the regression coefficient of session-1 final
    reliance predicting session-2 initial reliance, separately for RAIR
    and RSR.

    Parameters
    ----------
    session1_final : pd.DataFrame
        One row per participant with their final RAIR and RSR from session 1.
        Must contain participant_col, rair_col, rsr_col.
    session2_initial : pd.DataFrame
        One row per participant with their initial RAIR and RSR from session 2
        (computed over the first burn_in+5 trials of session 2).
    participant_col : str
    rair_col : str
    rsr_col : str

    Returns
    -------
    dict with keys:
        lambda_rair  — transfer weight estimated from RAIR
        lambda_rsr   — transfer weight estimated from RSR
        n            — number of participants with matched data
    """
    merged = session1_final.merge(
        session2_initial, on=participant_col, suffixes=("_s1", "_s2")
    ).dropna(subset=[rair_col + "_s1", rair_col + "_s2",
                     rsr_col  + "_s1", rsr_col  + "_s2"])

    n = len(merged)
    if n < 3:
        warnings.warn("Fewer than 3 matched participants — lambda estimate unreliable.")
        return {"lambda_rair": np.nan, "lambda_rsr": np.nan, "n": n}

    x_rair = merged[rair_col + "_s1"].values
    y_rair = merged[rair_col + "_s2"].values
    x_rsr  = merged[rsr_col  + "_s1"].values
    y_rsr  = merged[rsr_col  + "_s2"].values

    lambda_rair = float(np.polyfit(x_rair, y_rair, 1)[0])
    lambda_rsr  = float(np.polyfit(x_rsr,  y_rsr,  1)[0])

    return {
        "lambda_rair": lambda_rair,
        "lambda_rsr":  lambda_rsr,
        "n":           n,
    }


# ── Epsilon estimation ────────────────────────────────────────────────────────

def estimate_epsilon(
    expert_stats: pd.DataFrame,
    lay_stats: pd.DataFrame,
) -> float:
    """
    Estimate the expertise update scale epsilon.

    Epsilon = mean absolute update magnitude for experts /
              mean absolute update magnitude for lay users.

    Parameters
    ----------
    expert_stats : pd.DataFrame
        TrajectoryStats DataFrame for expert participants.
    lay_stats : pd.DataFrame
        TrajectoryStats DataFrame for lay participants.

    Returns
    -------
    float : epsilon estimate (expected < 1)
    """
    expert_mag = np.nanmean(np.abs([
        expert_stats["alpha_a_hat"].values,
        expert_stats["alpha_c_hat"].values
    ]))
    lay_mag = np.nanmean(np.abs([
        lay_stats["alpha_a_hat"].values,
        lay_stats["alpha_c_hat"].values
    ]))
    if lay_mag == 0:
        warnings.warn("Lay user update magnitude is zero — epsilon not estimable.")
        return np.nan
    return float(expert_mag / lay_mag)
