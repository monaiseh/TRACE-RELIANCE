"""
trace/plot.py
=============
Visualisation functions for the TRACE model.

All functions return a matplotlib (fig, ax) tuple so callers can
customise or save the figure themselves.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from typing import Optional, List

# ── Colour palette (consistent with paper figures) ───────────────────────────
COLOURS = {
    "appropriate_reliance": "#2C7A45",
    "over_reliance":        "#C94040",
    "under_reliance":       "#E07B39",
    "disengagement":        "#888888",
    "navy":                 "#1A3D5C",
    "blue":                 "#2C5F8A",
    "purple":               "#5B3B8A",
    "grey":                 "#CCCCCC",
}

QUADRANT_COLOURS = {
    "appropriate_reliance": COLOURS["appropriate_reliance"],
    "over_reliance":        COLOURS["over_reliance"],
    "under_reliance":       COLOURS["under_reliance"],
    "disengagement":        COLOURS["disengagement"],
}

TRIAL_COLOURS = {
    "A": COLOURS["appropriate_reliance"],
    "B": COLOURS["under_reliance"],
    "C": COLOURS["blue"],
    "D": COLOURS["over_reliance"],
}


def _draw_state_space(ax):
    """Draw the four-quadrant TRACE state space background."""
    ax.fill([0,1,1,0], [0,0,.5,.5], alpha=0.10, color=COLOURS["over_reliance"],   lw=0)
    ax.fill([0,.5,.5,0],[.5,.5,1,1],alpha=0.10, color=COLOURS["under_reliance"], lw=0)
    ax.fill([.5,1,1,.5],[.5,.5,1,1],alpha=0.12, color=COLOURS["appropriate_reliance"], lw=0)
    ax.fill([0,.5,.5,0],[0,0,.5,.5],alpha=0.07, color=COLOURS["grey"],            lw=0)
    ax.axhline(0.5, color=COLOURS["grey"], lw=1.3, zorder=1)
    ax.axvline(0.5, color=COLOURS["grey"], lw=1.3, zorder=1)
    for txt, x, y, col in [
        ("Appropriate\nReliance", 0.75, 0.75, COLOURS["appropriate_reliance"]),
        ("Over-Reliance",          0.75, 0.25, COLOURS["over_reliance"]),
        ("Under-Reliance",         0.25, 0.75, COLOURS["under_reliance"]),
        ("Disengagement",          0.25, 0.25, COLOURS["disengagement"]),
    ]:
        ax.text(x, y, txt, ha="center", va="center", fontsize=9.5,
                color=col, fontweight="bold", alpha=0.80,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.55))
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("F(t)  —  following tendency  [operationalised as RAIR]",
                  fontsize=10)
    ax.set_ylabel("Res(t)  —  resistance tendency  [operationalised as RSR]",
                  fontsize=10)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


# ── Public plotting functions ─────────────────────────────────────────────────

def plot_state_space(
    traj_df: pd.DataFrame,
    participant_col: Optional[str] = None,
    color_by: str = "participant",
    show_arrows: bool = True,
    title: str = "TRACE State Space",
    figsize=(8, 7),
) -> tuple:
    """
    Plot one or more participant trajectories in the TRACE state space.

    Parameters
    ----------
    traj_df : pd.DataFrame
        Output of compute_trajectories or compute_trajectories_by_participant.
        Must contain columns 'rair' and 'rsr'.
    participant_col : str, optional
        If provided, draws one trajectory per participant.
    color_by : str
        'participant' — different colour per participant.
        'quadrant'    — colour each point by its current quadrant.
    show_arrows : bool
        Whether to draw directional arrows along the trajectory.
    title : str
    figsize : tuple

    Returns
    -------
    (fig, ax)
    """
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    _draw_state_space(ax)

    cmap = plt.cm.get_cmap("tab10")

    if participant_col and participant_col in traj_df.columns:
        pids = traj_df[participant_col].unique()
        for i, pid in enumerate(pids):
            sub = traj_df[traj_df[participant_col] == pid].dropna(subset=["rair", "rsr"])
            if len(sub) < 2:
                continue
            col = cmap(i % 10)
            _draw_trajectory(ax, sub["rair"].values, sub["rsr"].values,
                             col, show_arrows, label=str(pid))
        if len(pids) <= 10:
            ax.legend(fontsize=8.5, title=participant_col,
                      loc="upper left", framealpha=0.9)
    else:
        sub = traj_df.dropna(subset=["rair", "rsr"])
        if color_by == "quadrant":
            _draw_trajectory_quadrant_coloured(ax, sub)
        else:
            _draw_trajectory(ax, sub["rair"].values, sub["rsr"].values,
                             COLOURS["navy"], show_arrows)

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig, ax


def _draw_trajectory(ax, rair, rsr, color, show_arrows, label=None):
    """Draw a single trajectory with optional arrows."""
    ax.scatter(rair[0], rsr[0], s=100, color=color, zorder=6,
               edgecolors="white", lw=2, marker="o")
    ax.scatter(rair[-1], rsr[-1], s=160, color=color, zorder=6,
               marker="*", edgecolors="white", lw=1.5, label=label)
    if show_arrows:
        for i in range(len(rair) - 1):
            alpha = 0.25 + 0.75 * (i / len(rair))
            ax.annotate("", xy=(rair[i+1], rsr[i+1]),
                        xytext=(rair[i], rsr[i]),
                        arrowprops=dict(arrowstyle="->", color=color,
                                        lw=1.8, alpha=alpha))
    else:
        ax.plot(rair, rsr, color=color, lw=1.8, alpha=0.8)


def _draw_trajectory_quadrant_coloured(ax, sub):
    """Colour each segment by the quadrant of its destination point."""
    from .core import get_quadrant
    rair = sub["rair"].values
    rsr  = sub["rsr"].values
    ax.scatter(rair[0], rsr[0], s=100, color=COLOURS["navy"], zorder=6,
               edgecolors="white", lw=2)
    ax.scatter(rair[-1], rsr[-1], s=160, color=COLOURS["navy"], zorder=6,
               marker="*", edgecolors="white", lw=1.5)
    for i in range(len(rair) - 1):
        q = get_quadrant(rair[i+1], rsr[i+1])
        col = QUADRANT_COLOURS.get(q, COLOURS["grey"])
        ax.annotate("", xy=(rair[i+1], rsr[i+1]),
                    xytext=(rair[i], rsr[i]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.8))


def plot_trajectories(
    traj_df: pd.DataFrame,
    participant_col: Optional[str] = None,
    title: str = "TRACE Trajectories over Trials",
    figsize=(10, 4.5),
) -> tuple:
    """
    Plot RAIR(t) and RSR(t) as time series side by side.

    Parameters
    ----------
    traj_df : pd.DataFrame
        Output of compute_trajectories or compute_trajectories_by_participant.
    participant_col : str, optional
        If provided, plots one line per participant.
    title : str
    figsize : tuple

    Returns
    -------
    (fig, axes) where axes is a 1×2 array.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=11, fontweight="bold", y=1.01)

    for ax, col_name, label, color in [
        (axes[0], "rair", "RAIR(t)  [following tendency F(t)]",  COLOURS["blue"]),
        (axes[1], "rsr",  "RSR(t)  [resistance tendency Res(t)]", COLOURS["appropriate_reliance"]),
    ]:
        ax.axhline(0.5, color=COLOURS["grey"], lw=1, linestyle="--", alpha=0.7)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("Trial", fontsize=10)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label.split("[")[0].strip(), fontsize=10, fontweight="bold")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)

        if participant_col and participant_col in traj_df.columns:
            cmap = plt.cm.get_cmap("tab10")
            for i, (pid, group) in enumerate(traj_df.groupby(participant_col)):
                sub = group.dropna(subset=[col_name])
                ax.plot(sub["trial"], sub[col_name],
                        color=cmap(i % 10), lw=1.5, alpha=0.7, label=str(pid))
        else:
            # Group mean + CI
            grouped = traj_df.groupby("trial")[col_name]
            mean = grouped.mean()
            sem  = grouped.sem()
            ax.plot(mean.index, mean.values, color=color, lw=2.2)
            ax.fill_between(mean.index,
                            mean.values - 1.96 * sem.values,
                            mean.values + 1.96 * sem.values,
                            color=color, alpha=0.15)

    plt.tight_layout()
    return fig, axes


def plot_trial_type_distribution(
    stats_df: pd.DataFrame,
    group_col: Optional[str] = None,
    title: str = "Trial Type Distribution",
    figsize=(7, 4.5),
) -> tuple:
    """
    Bar chart showing the mean count of each trial type (A, B, C, D).

    Parameters
    ----------
    stats_df : pd.DataFrame
        Output of compute_stats_by_participant.
    group_col : str, optional
        If provided, plots grouped bars by this column.
    title : str
    figsize : tuple

    Returns
    -------
    (fig, ax)
    """
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    types = ["n_type_a", "n_type_b", "n_type_c", "n_type_d"]
    labels = ["Type A\n(Appropriate\nReliance)",
              "Type B\n(Under-Reliance\nError)",
              "Type C\n(Appropriate\nSelf-Reliance)",
              "Type D\n(Over-Reliance\nError)"]
    colors = [TRIAL_COLOURS[t] for t in "ABCD"]
    x = np.arange(len(types))

    if group_col and group_col in stats_df.columns:
        groups = stats_df[group_col].unique()
        width = 0.8 / len(groups)
        for i, g in enumerate(groups):
            sub = stats_df[stats_df[group_col] == g]
            means = [sub[t].mean() for t in types]
            ax.bar(x + i * width, means, width=width * 0.9,
                   label=str(g), alpha=0.85)
        ax.legend(title=group_col, fontsize=9)
    else:
        means = [stats_df[t].mean() for t in types]
        ax.bar(x, means, color=colors, alpha=0.85, width=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean count per participant", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    return fig, ax


def plot_asymmetry_ratio(
    stats_df: pd.DataFrame,
    group_col: Optional[str] = None,
    title: str = "Asymmetry Ratio (gamma_D estimate)",
    figsize=(6, 4.5),
) -> tuple:
    """
    Plot the distribution of asymmetry ratios (gamma_D estimates)
    across participants, with a reference line at 1.0.

    Parameters
    ----------
    stats_df : pd.DataFrame
        Output of compute_stats_by_participant.
    group_col : str, optional
        If provided, plots separate distributions per group.
    title : str
    figsize : tuple

    Returns
    -------
    (fig, ax)
    """
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax.axvline(1.0, color=COLOURS["grey"], lw=1.5, linestyle="--",
               label="gamma_D = 1 (no asymmetry)")

    data = stats_df.dropna(subset=["asymmetry_ratio"])
    if len(data) == 0:
        ax.text(0.5, 0.5, "No valid gamma_D estimates\n(need >= 5 Type D events per participant)",
                ha="center", va="center", transform=ax.transAxes, fontsize=10,
                color=COLOURS["disengagement"])
    elif group_col and group_col in data.columns:
        cmap = plt.cm.get_cmap("tab10")
        for i, (g, sub) in enumerate(data.groupby(group_col)):
            ax.hist(sub["asymmetry_ratio"], bins=15, alpha=0.6,
                    color=cmap(i % 10), label=str(g), density=True)
        ax.legend(title=group_col, fontsize=9)
    else:
        ax.hist(data["asymmetry_ratio"], bins=15, alpha=0.75,
                color=COLOURS["over_reliance"], density=True)
        mean_r = data["asymmetry_ratio"].mean()
        ax.axvline(mean_r, color=COLOURS["navy"], lw=2,
                   label=f"Mean = {mean_r:.2f}")
        ax.legend(fontsize=9)

    ax.set_xlabel("Asymmetry ratio  (|delta_RAIR after D| / |delta_RAIR after A|)",
                  fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    return fig, ax
