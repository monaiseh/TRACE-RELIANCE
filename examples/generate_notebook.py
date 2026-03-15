"""Script to generate the example notebook."""
import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

def md(text):
    return nbf.v4.new_markdown_cell(text)

def code(text):
    return nbf.v4.new_code_cell(text.strip())

# ── Title ──────────────────────────────────────────────────────────────────
cells.append(md("""# TRACE Model — Example Notebook
## Trajectory of Reliance Across Cumulative Experience

This notebook demonstrates how to apply the TRACE model to a trial-level
reliance dataset. It covers:

1. Generating a synthetic dataset
2. Classifying trials into Types A–D
3. Computing running RAIR(t) and RSR(t) trajectories
4. Computing trajectory statistics and parameter estimates
5. Visualising results

**Reference:** Naiseh et al. (2026). *Reliance as a Trajectory: The TRACE
Model of Dynamic Human Reliance on AI.*
"""))

# ── Setup ──────────────────────────────────────────────────────────────────
cells.append(md("## 1. Setup"))
cells.append(code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, '..')  # or: pip install trace-reliance

import trace
print("TRACE version:", trace.__version__)
"""))

# ── Synthetic data ─────────────────────────────────────────────────────────
cells.append(md("""## 2. Create a Synthetic Dataset

We simulate 40 participants across 60 trials each, with:
- AI accuracy of 70%
- A lay user group (high algorithm appreciation, low expertise)
- An expert group (lower algorithm appreciation, higher expertise)

The dataset has the minimal structure TRACE requires:
`participant_id | trial | ai_recommendation | human_decision | ground_truth`
"""))

cells.append(code("""
np.random.seed(42)

def simulate_participant(pid, group, n_trials=60, ai_accuracy=0.70):
    rows = []
    # Prior position influences starting follow rate
    if group == "lay":
        follow_bias = 0.72    # lay users tend to follow more (algorithm appreciation)
        update_scale = 1.0
    else:
        follow_bias = 0.45    # experts resist more (domain expertise)
        update_scale = 0.5    # experts update more slowly

    follow_rate = follow_bias

    for t in range(1, n_trials + 1):
        gt  = np.random.choice([0, 1])
        ai  = gt if np.random.rand() < ai_accuracy else 1 - gt
        hum = ai if np.random.rand() < follow_rate else 1 - ai

        # Simple update: if AI wrong and human followed, reduce follow_rate
        if ai != gt and hum == ai:
            follow_rate = max(0.1, follow_rate - update_scale * 0.08)
        elif ai == gt and hum == ai:
            follow_rate = min(0.95, follow_rate + update_scale * 0.03)

        rows.append({
            "participant_id":   pid,
            "group":            group,
            "trial":            t,
            "ai_recommendation": ai,
            "human_decision":   hum,
            "ground_truth":     gt,
        })
    return rows

all_rows = []
for i in range(20):
    all_rows.extend(simulate_participant(f"LAY_{i:02d}", "lay"))
for i in range(20):
    all_rows.extend(simulate_participant(f"EXP_{i:02d}", "expert"))

df = pd.DataFrame(all_rows)
print(f"Dataset: {len(df)} rows, {df['participant_id'].nunique()} participants")
print(df.head(8).to_string(index=False))
"""))

# ── Classify and compute ───────────────────────────────────────────────────
cells.append(md("""## 3. Classify Trials and Compute Trajectories

`compute_trajectories_by_participant` handles everything:
- Classifies each trial into Types A, B, C, D
- Computes running RAIR(t) and RSR(t) for each participant
"""))

cells.append(code("""
traj_df = trace.compute_trajectories_by_participant(
    df,
    participant_col="participant_id",
    trial_col="trial",
    ai_col="ai_recommendation",
    human_col="human_decision",
    gt_col="ground_truth",
    burn_in=5,
)

print("Trial type distribution:")
print(traj_df.groupby("group")["trial_type"].value_counts().unstack(fill_value=0))
"""))

# ── Trajectory statistics ──────────────────────────────────────────────────
cells.append(md("""## 4. Compute Trajectory Statistics

`compute_stats_by_participant` computes trajectory-level statistics
including F slope, Res slope, final quadrant, and the asymmetry ratio
(empirical estimate of γ_D).
"""))

cells.append(code("""
stats_df = trace.compute_stats_by_participant(traj_df, min_type_d_for_gamma=5)

# Add group label back
group_map = df[["participant_id","group"]].drop_duplicates()
stats_df = stats_df.merge(group_map, on="participant_id")

print("\\nMean statistics by group:")
cols = ["rair_final","rsr_final","rair_slope","rsr_slope","asymmetry_ratio"]
print(stats_df.groupby("group")[cols].mean().round(3).to_string())
"""))

# ── Parameter estimates ────────────────────────────────────────────────────
cells.append(md("""## 5. Parameter Estimates

### 5a. Asymmetry ratio (γ_D)
Prediction P1: asymmetry_ratio > 1 for lay users, approaches 1 for experts.

### 5b. Expertise scale (ε)
ε < 1 confirms experts update more slowly.
"""))

cells.append(code("""
lay_stats    = stats_df[stats_df["group"] == "lay"]
expert_stats = stats_df[stats_df["group"] == "expert"]

print("=== Prediction P1: Asymmetry ratio ===")
lay_gamma    = lay_stats["asymmetry_ratio"].dropna()
expert_gamma = expert_stats["asymmetry_ratio"].dropna()
print(f"Lay users   — mean γ_D: {lay_gamma.mean():.3f}  (expected > 1)")
print(f"Experts     — mean γ_D: {expert_gamma.mean():.3f} (expected closer to 1)")

print("\\n=== Expertise scale ε ===")
epsilon = trace.estimate_epsilon(expert_stats, lay_stats)
print(f"ε estimate: {epsilon:.3f}  (expected < 1)")
"""))

# ── Visualisation ──────────────────────────────────────────────────────────
cells.append(md("""## 6. Visualisation

### 6a. State space — group mean trajectories
"""))

cells.append(code("""
# Plot group means
lay_traj    = traj_df[traj_df["participant_id"].str.startswith("LAY")]
expert_traj = traj_df[traj_df["participant_id"].str.startswith("EXP")]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for ax, sub, label, col in [
    (axes[0], lay_traj,    "Lay users",   "#2C5F8A"),
    (axes[1], expert_traj, "Experts",     "#2C7A45"),
]:
    # Compute group mean trajectory
    mean_traj = sub.groupby("trial")[["rair","rsr"]].mean().reset_index()
    mean_traj = mean_traj.rename(columns={"trial":"trial"})

    # Draw state space
    from trace.plot import _draw_state_space
    _draw_state_space(ax)

    valid = mean_traj.dropna(subset=["rair","rsr"])
    ax.plot(valid["rair"], valid["rsr"], color=col, lw=2.5, alpha=0.9)
    ax.scatter(valid["rair"].iloc[0],  valid["rsr"].iloc[0],
               s=120, color=col, marker="o", edgecolors="white", lw=2, zorder=5)
    ax.scatter(valid["rair"].iloc[-1], valid["rsr"].iloc[-1],
               s=180, color=col, marker="*", edgecolors="white", lw=1.5, zorder=5)
    ax.set_title(f"{label} — mean trajectory", fontsize=11, fontweight="bold")

plt.suptitle("TRACE State Space: Group Mean Trajectories", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("state_space_groups.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: state_space_groups.png")
"""))

cells.append(md("### 6b. RAIR and RSR time series by group"))

cells.append(code("""
fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharey=True)
fig.suptitle("TRACE Trajectories by Group", fontsize=12, fontweight="bold")

for row, (sub, label) in enumerate([
    (lay_traj,    "Lay users"),
    (expert_traj, "Experts"),
]):
    for col, (measure, mname, mcolor) in enumerate([
        ("rair", "RAIR(t)  [F(t)]",   "#2C5F8A"),
        ("rsr",  "RSR(t)  [Res(t)]",  "#2C7A45"),
    ]):
        ax = axes[row][col]
        grouped = sub.groupby("trial")[measure]
        mean = grouped.mean()
        sem  = grouped.sem()
        ax.plot(mean.index, mean.values, color=mcolor, lw=2.2)
        ax.fill_between(mean.index,
                        mean.values - 1.96*sem.values,
                        mean.values + 1.96*sem.values,
                        color=mcolor, alpha=0.15)
        ax.axhline(0.5, color="#CCCCCC", lw=1, linestyle="--")
        ax.set_ylim(-0.02, 1.05)
        ax.set_ylabel(f"{label}\\n{mname}", fontsize=9)
        ax.set_xlabel("Trial", fontsize=9)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)

plt.tight_layout()
plt.savefig("trajectories_by_group.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: trajectories_by_group.png")
"""))

cells.append(md("### 6c. Asymmetry ratio distribution (testing P1)"))

cells.append(code("""
from trace.plot import plot_asymmetry_ratio

fig, ax = plot_asymmetry_ratio(
    stats_df,
    group_col="group",
    title="Asymmetry Ratio by Group (Testing Prediction P1)",
    figsize=(7, 4.5),
)
plt.savefig("asymmetry_ratio.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: asymmetry_ratio.png")
"""))

# ── Testing P2 ─────────────────────────────────────────────────────────────
cells.append(md("""## 7. Testing Prediction P2: Sequence Primacy

P2 predicts that participants who encounter more Type D errors in early
trials will have lower final RAIR, controlling for total Type D frequency.
"""))

cells.append(code("""
# For each participant: count Type D in first 20 vs last 20 trials
def count_early_late_d(group, early_cutoff=20):
    early = (group["trial"] <= early_cutoff) & (group["trial_type"] == "D")
    late  = (group["trial"] >  early_cutoff) & (group["trial_type"] == "D")
    return pd.Series({
        "n_early_d": early.sum(),
        "n_late_d":  late.sum(),
        "total_d":   (group["trial_type"] == "D").sum(),
    })

d_counts = traj_df.groupby("participant_id").apply(count_early_late_d).reset_index()
d_counts = d_counts.merge(
    stats_df[["participant_id","rair_final","group"]], on="participant_id"
)

# Among participants with same total_d, do early errors predict lower final RAIR?
from scipy.stats import pearsonr
valid = d_counts[d_counts["total_d"] >= 5].copy()
valid["early_ratio"] = valid["n_early_d"] / valid["total_d"].clip(lower=1)
r, p = pearsonr(valid["early_ratio"], valid["rair_final"])
print(f"Correlation (early error ratio → final RAIR): r = {r:.3f}, p = {p:.3f}")
print(f"Expected: negative correlation (more early D → lower final RAIR)")
"""))

cells.append(md("""## 8. Summary

This notebook demonstrated the full TRACE workflow:

| Step | Function | Output |
|------|----------|--------|
| Classify trials | `classify_trials` | Type labels A–D |
| Compute trajectories | `compute_trajectories_by_participant` | Running RAIR(t), RSR(t) |
| Trajectory statistics | `compute_stats_by_participant` | Slopes, quadrants, γ_D |
| Parameter estimation | `estimate_epsilon`, `estimate_lambda` | ε, λ |
| Visualisation | `plot_state_space`, `plot_trajectories` | Figures |

For full documentation see the companion paper and the researcher's guide.

**Citation:**
```
Naiseh et al. (2026). Reliance as a Trajectory: The TRACE Model of
Dynamic Human Reliance on AI. [journal TBC]
```
"""))

nb.cells = cells

import os
os.makedirs("../examples", exist_ok=True)
with open("../examples/trace_example.ipynb", "w") as f:
    nbf.write(nb, f)
print("Notebook written to examples/trace_example.ipynb")
