# TRACE: Trajectory of Reliance Across Cumulative Experience

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Python implementation of the **TRACE model** for analysing human reliance
on AI in trial-level decision-making datasets.

> **Naiseh (2026).** *Reliance as a Trajectory: The TRACE Model of
> Dynamic Human Reliance on AI.* [journal TBC]

---

## What is TRACE?

Most reliance studies report aggregate scores — mean RAIR, mean WOA — that
discard all temporal information. **TRACE treats those aggregates as
time-averaged snapshots of an underlying dynamic trajectory** and provides
tools to recover the trajectory itself.

TRACE represents each person's reliance disposition as a point in a
two-dimensional state space defined by:

- **F(t)** — following tendency (operationalised as RAIR)
- **Res(t)** — resistance tendency (operationalised as RSR)

That point evolves trial by trial according to four trial-type update rules
with an asymmetric loss-aversion structure (γ_D > 1).

---

## Installation

```bash
# From PyPI (when published)
pip install trace-reliance

# From source
git clone https://github.com/your-username/trace-reliance.git
cd trace-reliance
pip install -e .
```

**Dependencies:** numpy, pandas, matplotlib, scipy

---

## Quick Start

Your dataset needs three columns per trial:

```python
import pandas as pd
import trace

# Your data — one row per trial per participant
df = pd.DataFrame({
    "participant_id":    ["P001", "P001", "P001", ...],
    "trial":            [1, 2, 3, ...],
    "ai_recommendation": [1, 1, 0, ...],   # what the AI advised
    "human_decision":    [1, 0, 0, ...],   # what the participant decided
    "ground_truth":      [1, 1, 0, ...],   # the correct answer
})

# Step 1: classify trials and compute trajectories
traj_df = trace.compute_trajectories_by_participant(df)

# Step 2: compute trajectory statistics
stats_df = trace.compute_stats_by_participant(traj_df)
print(stats_df[["participant_id", "rair_final", "rsr_final",
                "final_quadrant", "asymmetry_ratio"]])

# Step 3: visualise
fig, ax = trace.plot_state_space(traj_df, participant_col="participant_id")
fig.savefig("state_space.png", dpi=150, bbox_inches="tight")
```

---

## Trial Types

TRACE classifies each trial into one of four types based on AI correctness
and human following behaviour:

| Type | AI Correct? | Human Followed? | Label |
|------|-------------|-----------------|-------|
| **A** | Yes | Yes | Appropriate reliance |
| **B** | Yes | No  | Under-reliance error |
| **C** | No  | No  | Appropriate self-reliance |
| **D** | No  | Yes | Over-reliance error |

Type D carries the asymmetric loss-aversion weight γ_D > 1.

---

## API Reference

### Core functions

| Function | Description |
|----------|-------------|
| `classify_trials(ai, human, gt)` | Classify trials into types A–D |
| `compute_trajectories(trial_types)` | Compute running RAIR(t), RSR(t) for one participant |
| `compute_trajectories_by_participant(df)` | Apply to full dataset |
| `compute_trajectory_stats(traj_df)` | Trajectory statistics for one participant |
| `compute_stats_by_participant(df)` | Apply to full dataset |
| `estimate_lambda(s1_final, s2_initial)` | Transfer weight from two-session data |
| `estimate_epsilon(expert_stats, lay_stats)` | Expertise update scale |
| `get_quadrant(rair, rsr)` | Identify state space quadrant |

### Trajectory statistics returned

| Statistic | Description |
|-----------|-------------|
| `rair_final` / `rsr_final` | Final trajectory position |
| `rair_slope` / `rsr_slope` | Linear trend across trials |
| `stabilisation_trial` | When trajectory stopped changing |
| `final_quadrant` | `appropriate_reliance` / `over_reliance` / `under_reliance` / `disengagement` |
| `asymmetry_ratio` | Empirical γ_D estimate (expected > 1 for lay users) |
| `alpha_a_hat` / `alpha_c_hat` | Reinforcement rate estimates |

### Visualisation functions

| Function | Description |
|----------|-------------|
| `plot_state_space(traj_df)` | Trajectories in F–Res state space |
| `plot_trajectories(traj_df)` | RAIR(t) and RSR(t) as time series |
| `plot_trial_type_distribution(stats_df)` | Bar chart of A/B/C/D counts |
| `plot_asymmetry_ratio(stats_df)` | Distribution of γ_D estimates |

---

## Model Predictions

TRACE generates five testable predictions. The two most directly testable
from existing data are:

- **P1 (Asymmetric degradation):** `asymmetry_ratio > 1` for lay users,
  approaches 1 for domain experts.
- **P2 (Sequence primacy):** Early Type D errors produce larger final RAIR
  deficits than identical errors occurring later.

See `examples/trace_example.ipynb` for worked code testing both predictions.

---

## Data Requirements

- **Minimum 40 trials** per participant for reliable parameter estimation.
- **Ground truth required** for every trial (needed to classify Types C and D).
- **Varying AI accuracy** recommended so all four trial types occur.
- For **λ estimation**, at least two sessions or tasks per participant.

See the companion researcher's guide for full details.

---

## Running Tests

```bash
pip install pytest
pytest tests/
```

---

## Citation

```bibtex
@article{naiseh2026trace,
  title   = {Reliance as a Trajectory: The {TRACE} Model of Dynamic
             Human Reliance on {AI}},
  author  = {Naiseh, M.},
  journal = {[journal TBC]},
  year    = {2026}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
