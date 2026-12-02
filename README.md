# TRACE: Trajectory of Reliance Across Cumulative Experience

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Python implementation of the **TRACE model** for analysing human reliance
on AI in trial-level decision-making datasets, together with the code that
reproduces the empirical evaluation in the accompanying paper.

> **Naiseh, M. (2026).** *Reliance as a Trajectory: The TRACE Model of
> Dynamic Human Reliance on AI.* Manuscript under review.

## Reproducing the evaluation

The evaluation is a secondary analysis of a publicly available dataset:

> Tejeda, H., Kumar, A., Smyth, P., & Steyvers, M. (2022). AI-assisted
> decision-making: A cognitive modeling approach to infer latent reliance
> strategies. *Computational Brain & Behavior*, 5, 491-508.
> <https://doi.org/10.1007/s42113-022-00157-y>

That data is deposited at <https://osf.io/9xbpu> and is **not redistributed
here**. Download `data_sequential_paradigm.csv` from the deposit, then:

```bash
pip install -e .

python analysis/tests_trace.py                       # 12 checks on the model
python analysis/prep_tejeda.py data_sequential_paradigm.csv
python analysis/fit_human_data.py trace_trials_sequential.csv --inspect
python analysis/fit_human_data.py trace_trials_sequential.csv
python analysis/fit_human_data.py trace_trials_sequential.csv --conflict-only
python analysis/fit_difficulty.py trace_trials_sequential.csv
python analysis/profile_gamma.py trace_trials_sequential.csv
python analysis/make_fig_fit.py
```

`python analysis/fit_human_data.py --selftest` runs the whole pipeline on
simulated data with no input file, which is the quickest way to check the
install.

### What you should see

74 participants and 14,176 paired trials, of which 7,994 are conflict trials.
Pooled over all advised trials, with log-loss and accuracy held out by
five-fold cross-validation over participants:

| model | k | AIC | BIC | log-loss | accuracy |
|---|---|---|---|---|---|
| M0 static SDT | 2 | 14297.2 | 14312.4 | 0.5071 | 0.764 |
| M1 one-dimensional | 4 | 14155.7 | 14185.9 | 0.5017 | 0.762 |
| M2 TRACE, gamma_D=1 | 10 | 13024.1 | 13099.7 | 0.4604 | 0.786 |
| M3 TRACE | 11 | 12999.9 | 13083.0 | 0.4590 | 0.787 |

The profile likelihood puts gamma_D at 0.200, with a 95% interval of roughly
[0.001, 0.35]; fixing it at 1 costs 13.13 in log-likelihood.

## Layout

| Path | What it is |
|---|---|
| `trace/model.py` | the canonical model: state, update rules, decision function, simulation, likelihood |
| `trace/core.py` | dataframe-level helpers — trial classification, running RAIR/RSR, transfer, quadrants. Components 2 and 3 delegate to `trace/model.py` |
| `trace/plot.py` | state-space and trajectory figures |
| `analysis/` | the scripts that reproduce the paper's evaluation |
| `examples/` | a worked notebook |
| `trace_sim.py` | standalone simulations of the update function |

## A note on version 0.2.0

Version 0.1.0 emitted a single follow probability,
`p = Phi(d' - c)` with `d' = (F + Res)/2` and `c = -(F - Res)/2`. Those two
halves cancel: the expression reduces to `Phi(F - c_ctx)` and the resistance
dimension drops out of the readout entirely, however the update rules move it.

Version 0.2.0 emits the two correctness-conditioned rates the four trial types
imply, `hit = Phi(d'/2 - c)` and `fa = Phi(-d'/2 - c)` with `d' = kappa(F + Res)`
and `c = -eta(F - Res) + c_ctx`, so RAIR and RSR are the model's response rates.
The update rules are now proportional to the distance from the bound rather
than fixed increments, which removes an absorbing corner at (1, 1).
`generate_decision` now requires `ai_correct`, since the response rate depends
on it, and `run_full_trace` classifies the trial type from the emitted choice.
Results from 0.1.0 will not reproduce under 0.2.0.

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
The model has four components:
 
| Component | What it does |
|-----------|--------------|
| **1. Prior** `[F₀, Res₀]` | Starting position, set by algorithm appreciation and domain expertise |
| **2. Update function** | Moves the state after each trial, asymmetrically (γ_D > 1) |
| **3. Decision function** | Maps the latent state to an observable follow/resist decision |
| **4. Transfer function** | Carries the final state forward to the next context |
 
Components 2 and 3 together make TRACE **generative**: given only a prior and
an AI accuracy sequence, the model produces a complete synthetic sequence of
decisions.
 
---
 
## Installation
 
```bash
git clone https://github.com/monaiseh/TRACE-RELIANCE.git
cd TRACE-RELIANCE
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
    "trial":             [1, 2, 3, ...],
    "ai_recommendation": [1, 1, 0, ...],   # what the AI advised
    "human_decision":    [1, 0, 0, ...],   # what the participant decided
    "ground_truth":      [1, 1, 0, ...],   # the correct answer
})
 
# Step 1: classify trials and compute trajectories
traj_df = trace.compute_trajectories_by_participant(df)
 
# Step 2: visualise
fig, ax = trace.plot_state_space(traj_df, participant_col="participant_id")
fig.savefig("state_space.png", dpi=150, bbox_inches="tight")
```
 
---
 
## Trial Types
 
TRACE classifies each trial into one of four types based on AI correctness
and human following behaviour:
 
| Type | AI Correct? | Human Followed? | Label | Update |
|------|-------------|-----------------|-------|--------|
| **A** | Yes | Yes | Appropriate reliance | `F += ε·α_A` |
| **B** | Yes | No  | Under-reliance error | `F -= ε·α_B`, `Res += ε·β_B` |
| **C** | No  | No  | Appropriate self-reliance | `Res += ε·α_C` |
| **D** | No  | Yes | Over-reliance error | `F -= ε·γ_D·α_A`, `Res -= ε·δ_D·α_C` |
 
Type D carries two distinctive features: the asymmetric loss-aversion weight
γ_D > 1, and **cross-dimensional contamination** (δ_D > 0) — following wrong
AI advice also degrades the capacity to resist.
 
`ε` is the expertise scale: `ε = 1` for lay users, `ε < 1` for domain experts,
who update more slowly.
 
---
 
## Decision and Transfer Functions
 
**Component 3 — Decision function.** Maps the latent state to a follow
probability, decomposed into two signal-detection parameters:
 
```
d'(t) = (F(t) + Res(t)) / 2          # discriminability — calibration quality
c(t)  = -(F(t) - Res(t)) / 2 + ctx   # response bias — directional tendency
p     = Φ(d'(t) - c(t))              # Φ = standard normal CDF
```
 
High F and high Res gives high discriminability (well-calibrated); low F and
low Res gives low discriminability (disengaged). The criterion `c(t)` captures
which direction a person leans, and is modulated by decision confidence,
stakes, and presentation format.
 
**Component 4 — Transfer function.** Carries reliance across contexts:
 
```
R₀_next = λ · R_final + (1 - λ) · P_domain
```
 
where `λ ∈ [0,1]` is moderated by contextual similarity, temporal proximity,
and AI system continuity.
 
---
 
## API Reference
 
### Core model (`trace.core`)
 
| Function | Description |
|----------|-------------|
| `classify_trials(ai, human, gt)` | Classify trials into types A–D |
| `trace_update(F, Res, trial_type, params)` | Component 2 — one update step |
| `trace_decision(F, Res, context=None, params=None)` | Component 3 — returns `(hit, fa, d_prime, c)` |
| `generate_decision(F, Res, ai_correct, context, rng, params)` | Sample a binary follow/resist decision |
| `trace_transfer(R_final, P_domain, lam)` | Component 4 — initialise the next context |
| `run_full_trace(...)` | Full generative model over a trial sequence |
 
### Trajectory analysis
 
| Function | Description |
|----------|-------------|
| `compute_trajectories(trial_types)` | Running RAIR(t), RSR(t) for one participant |
| `compute_trajectories_by_participant(df)` | Apply to a full dataset |
| `estimate_gamma_D(traj_df)` | Asymmetry ratio from observed Type D events |
| `get_quadrant(rair, rsr)` | Identify state space quadrant |

`compute_trajectory_stats`, `compute_stats_by_participant` and
`estimate_epsilon` are referenced by the example notebook and by two of the
plotting functions but are not implemented. Use `analysis/fit_human_data.py`
for participant-level quantities until they are.
 
### Parameter estimation
 
| Function | Description |
|----------|-------------|
| `estimate_gamma_D(traj_df)` | Asymmetry ratio from a trajectory |
| `estimate_lambda(s1_final, s2_initial)` | Transfer weight from two-session data |
| `required_trials(p_D)` | Minimum session length for a given Type D rate |
 
### Trajectory statistics returned
 
| Statistic | Description |
|-----------|-------------|
| `rair_final` / `rsr_final` | Final trajectory position |
| `rair_slope` / `rsr_slope` | Linear trend across trials |
| `stabilisation_trial` | When the trajectory stopped changing |
| `final_quadrant` | `appropriate_reliance` / `over_reliance` / `under_reliance` / `disengagement` |
| `asymmetry_ratio` | Empirical γ_D estimate (expected > 1 for lay users) |
| `alpha_a_hat` / `alpha_c_hat` | Reinforcement rate estimates |
 
### Visualisation (`trace.plot`)
 
| Function | Description |
|----------|-------------|
| `plot_state_space(traj_df)` | Trajectories in F–Res state space |
| `plot_trajectories(traj_df)` | RAIR(t) and RSR(t) as time series |
| `plot_trial_type_distribution(stats_df)` | Bar chart of A/B/C/D counts |
| `plot_asymmetry_ratio(stats_df)` | Distribution of γ_D estimates |
 
---
 
## Simulations of the update function
 
```bash
python trace_sim.py
```
 
Writes its figures to the working directory; they are not kept under version
control. These simulations exercise Component 2 over supplied trial sequences
and illustrate the dynamics behind P2 and P4, which the paper reports as
simulation only, since the dataset it fits contains neither a manipulation of
error position nor a second context.
 
**Note on P3.** The selective intervention prediction is deliberately *not*
simulated. Setting γ_D lower and observing that F degrades less restates the
update equation rather than testing it; P3 acquires empirical content only
when applied to a real intervention whose mechanism is not known in advance.
See Section 4.1 of the paper.
 
---
 
## Model Predictions
 
TRACE generates five predictions. Two bear directly on data of the kind
`analysis/` fits:
 
- **P1 (Asymmetric degradation):** over-reliance errors should damage the
  following tendency faster than confirming successes build it, so
  `gamma_D > 1`. *This prediction is not supported.* Fitted to the data in
  `analysis/`, gamma_D is estimated at 0.200 with 1 excluded at
  p = 3e-7; the asymmetry appears instead on the resistance dimension, which
  moves roughly four times as far after an over-reliance error.
- **P2 (Sequence primacy):** early Type D errors should produce a larger
  **cumulative** RAIR deficit than identical errors occurring later, measured
  as mean session RAIR. Untested against human data, since the dataset
  randomises error position.
 
---
 
## Data Requirements
 
**Ground truth on every trial** is required — without it, Types C and D
cannot be distinguished.
 
**Minimum session length is design-dependent.** Estimating γ_D requires at
least 5 Type D events per participant. These occur at rate
 
```
p_D = P(AI incorrect) × P(follow)
```
 
so the required session length is approximately `T ≈ 8 / p_D` for 90%
participant coverage:
 
| AI accuracy | Follow rate | p_D | Minimum T |
|-------------|-------------|-----|-----------|
| 70% | 70% | 0.21 | 36 (recommend 40) |
| 80% | 70% | 0.14 | ~57 (recommend 60) |
| 90% | 70% | 0.07 | ~110 |
 
Use `required_trials(p_D)` to compute this for your own design. Studies using
highly accurate AI cannot support individual-level γ_D estimation at realistic
session lengths, and must either pool across participants or deliberately
introduce errors.
 
**Varying AI accuracy** within-session is recommended so all four trial types
occur. For **λ estimation**, at least two sessions or tasks per participant
are needed.
 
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
  author  = {Naiseh, Mohammad},
  year    = {2026},
  note    = {Manuscript under review}
}
```
 
---
 
## License
 
MIT License — see [LICENSE](LICENSE) for details.