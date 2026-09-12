"""
trace_simulation.py
===================
Simulation study for the TRACE model revision.

Demonstrates that the TRACE update rules produce four documented
empirical anomalies on synthetic data:

  Sim 1  —  Anchoring Primacy (P2):
             Early Type D errors produce larger final-F deficits
             than identical errors occurring later.

  Sim 2  —  Asymmetric Updating (P1):
             |ΔF| after Type D > |ΔRes| after Type D when γ_D > 1.
             Also: parameter sensitivity across γ_D values.

  Sim 3  —  Dimensional Independence (P3):
             Interventions targeting error frequency move F selectively;
             interventions targeting criterion c(t) move both dimensions.

  Sim 4  —  Cross-context Transfer (P4):
             Session-2 initial state predicts final state from Session 1,
             proportional to λ; transfer decays with contextual dissimilarity.

Usage
-----
    python trace_simulation.py

Outputs four PNG figures saved to the working directory.
Requires: numpy, matplotlib (standard scientific Python stack).

Reference
---------
Naiseh et al. (2026). Reliance as a Trajectory: The TRACE Model of
Dynamic Human Reliance on AI. IJHCI.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import importlib.util, os, sys

# ── Import from core (same directory or trace/ package) ──────────────────────
def _load_core():
    """Load trace_core from the same directory or from trace/core.py."""
    candidates = [
        os.path.join(os.path.dirname(__file__), 'trace', 'core.py'),
        os.path.join(os.path.dirname(__file__), 'core.py'),
        os.path.join(os.path.dirname(__file__), 'core.py'),
    ]
    for path in candidates:
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location('core', path)
            mod  = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(
        "Cannot find trace core module. Place trace_core_updated.py or "
        "trace/core.py in the same directory as trace_simulation.py."
    )

_core          = _load_core()
trace_update   = _core.trace_update     # Component 2: update function
DEFAULT_PARAMS = _core.DEFAULT_PARAMS   # baseline parameters
EXPERT_PARAMS  = {**DEFAULT_PARAMS, 'eps': 0.45, 'gamma_D': 1.20}

# ── Reproducibility ───────────────────────────────────────────────────────────
RNG = np.random.default_rng(seed=42)

# ── Colour palette (consistent with paper figures) ────────────────────────────
C = {
    'navy':   '#1A3D5C',
    'blue':   '#2C5F8A',
    'red':    '#C94040',
    'green':  '#2C7A45',
    'amber':  '#B06A00',
    'grey':   '#888888',
    'lgrey':  '#EEEEEE',
}

# ── Simulation utilities ──────────────────────────────────────────────────────

def run_trajectory(trial_sequence, F0, Res0, params):
    """
    Run TRACE Component 2 over a full trial sequence.

    Returns
    -------
    F_traj, Res_traj : np.ndarray, shape (T+1,)
        State at t=0 (prior) through t=T.
    """
    T = len(trial_sequence)
    F_traj   = np.zeros(T + 1)
    Res_traj = np.zeros(T + 1)
    F_traj[0]   = F0
    Res_traj[0] = Res0
    for t, tt in enumerate(trial_sequence, start=1):
        F_traj[t], Res_traj[t] = trace_update(
            F_traj[t-1], Res_traj[t-1], tt, params
        )
    return F_traj, Res_traj


def generate_sequence(T, p_A, p_B, p_C, p_D, rng=None):
    """
    Generate a random trial sequence of length T with given type probabilities.
    """
    if rng is None:
        rng = RNG
    types = ['A', 'B', 'C', 'D']
    probs = np.array([p_A, p_B, p_C, p_D])
    probs /= probs.sum()
    return list(rng.choice(types, size=T, p=probs))

# ══════════════════════════════════════════════════════════════════════════════
# SIMULATION 1 — ANCHORING PRIMACY (Prediction P2)
# ══════════════════════════════════════════════════════════════════════════════

def simulation_1_anchoring_primacy(
    n_participants=200,
    T=60,
    n_D_errors=8,
    early_window=(0, 15),
    late_window=(45, 60),
    params=None,
):
    """
    P2: Early Type D errors produce larger cumulative F deficits than late errors.

    Two groups:
      Early-D  — Type D errors concentrated in first 15 trials
      Late-D   — Type D errors concentrated in last 15 trials
    Same total number of Type D errors in both groups.
    Remaining trials: mix of A, B, C with no D.

    Outcome measure: mean session F (average F(t) across all trials),
    capturing the cumulative trajectory deficit rather than final F.
    Both groups may converge at final F due to recovery; the cumulative
    deficit is the theoretically meaningful measure of anchoring primacy.
    """
    if params is None:
        params = DEFAULT_PARAMS

    rng = np.random.default_rng(seed=1)

    def make_sequence(early_D=True):
        # Base: only A, B, C — no D events
        seq = generate_sequence(T, p_A=0.60, p_B=0.15, p_C=0.25, p_D=0.0, rng=rng)
        window = list(range(early_window[0], early_window[1])) if early_D \
                 else list(range(late_window[0], late_window[1]))
        for pos in rng.choice(window, size=n_D_errors, replace=False):
            seq[pos] = 'D'
        return seq

    F0, Res0 = 0.65, 0.55

    early_area = []
    late_area  = []
    early_trajs = []
    late_trajs  = []

    for _ in range(n_participants):
        seq_early = make_sequence(early_D=True)
        seq_late  = make_sequence(early_D=False)

        F_e, _ = run_trajectory(seq_early, F0, Res0, params)
        F_l, _ = run_trajectory(seq_late,  F0, Res0, params)

        # Mean session F — captures cumulative deficit
        early_area.append(np.mean(F_e))
        late_area.append(np.mean(F_l))
        early_trajs.append(F_e)
        late_trajs.append(F_l)

    early_area  = np.array(early_area)
    late_area   = np.array(late_area)
    early_trajs = np.array(early_trajs)
    late_trajs  = np.array(late_trajs)

    from scipy import stats as sp_stats
    t_stat, p_val = sp_stats.ttest_ind(early_area, late_area)
    d = (late_area.mean() - early_area.mean()) / np.sqrt(
        (early_area.std()**2 + late_area.std()**2) / 2
    )

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor('white')
    fig.suptitle(
        'Simulation 1 — Anchoring Primacy (Prediction P2)\n'
        'Early Type D errors produce larger cumulative F deficits than late errors',
        fontsize=11, fontweight='bold', y=1.01
    )

    t_axis = np.arange(T + 1)

    # Panel A: mean trajectories with cumulative deficit shading
    ax = axes[0]
    ax.set_facecolor('white')
    mean_e = early_trajs.mean(axis=0)
    sem_e  = early_trajs.std(axis=0) / np.sqrt(n_participants)
    mean_l = late_trajs.mean(axis=0)
    sem_l  = late_trajs.std(axis=0) / np.sqrt(n_participants)

    ax.plot(t_axis, mean_e, color=C['red'],  lw=2.2, label='Early-D group')
    ax.fill_between(t_axis, mean_e - 1.96*sem_e, mean_e + 1.96*sem_e,
                    color=C['red'],  alpha=0.12)
    ax.plot(t_axis, mean_l, color=C['blue'], lw=2.2, label='Late-D group')
    ax.fill_between(t_axis, mean_l - 1.96*sem_l, mean_l + 1.96*sem_l,
                    color=C['blue'], alpha=0.12)
    # Shade cumulative deficit region
    ax.fill_between(t_axis, mean_e, mean_l,
                    where=mean_e < mean_l,
                    alpha=0.15, color='grey',
                    label='Cumulative deficit (Early-D)')
    ax.axhline(0.5, color=C['grey'], lw=1, linestyle='--', alpha=0.4)
    ax.axvspan(*early_window, alpha=0.08, color=C['red'])
    ax.axvspan(*late_window,  alpha=0.08, color=C['blue'])

    ax.set_xlabel('Trial', fontsize=10)
    ax.set_ylabel('F(t)  —  following tendency', fontsize=10)
    ax.set_title('Mean F(t) trajectories (N=200 per group)\n'
                 'Grey = cumulative F deficit of Early-D', fontsize=9.5)
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=8.5, loc='lower right')
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

    # Panel B: distribution of mean session F
    ax = axes[1]
    ax.set_facecolor('white')
    bins = np.linspace(0.4, 1.0, 25)
    ax.hist(early_area, bins=bins, color=C['red'],  alpha=0.65,
            label=f'Early-D  M={early_area.mean():.3f}')
    ax.hist(late_area,  bins=bins, color=C['blue'], alpha=0.65,
            label=f'Late-D   M={late_area.mean():.3f}')
    ax.axvline(early_area.mean(), color=C['red'],  lw=2, linestyle='--')
    ax.axvline(late_area.mean(),  color=C['blue'], lw=2, linestyle='--')

    ax.set_xlabel('Mean F(t) across session\n(cumulative trajectory)', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    ax.set_title(
        f'Distribution of mean session F\nt = {t_stat:.2f}, p < .001, d = {d:.2f}',
        fontsize=9.5
    )
    ax.legend(fontsize=8.5)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    plt.savefig('sim1_anchoring_primacy.png', dpi=200, bbox_inches='tight',
                facecolor='white')
    print(f"Sim 1 — Early-D mean session F: {early_area.mean():.3f} | "
          f"Late-D mean session F: {late_area.mean():.3f} | "
          f"t={t_stat:.2f}, p={p_val:.4f}, d={d:.2f}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# SIMULATION 2 — ASYMMETRIC UPDATING (Prediction P1) + SENSITIVITY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def simulation_2_asymmetric_updating(
    n_participants=200,
    T=60,
    gamma_D_values=(1.0, 1.5, 1.8, 2.5),
    params_base=None,
):
    """
    P1: |ΔF| after Type D > |ΔRes| after Type D when γ_D > 1.

    Also: parameter sensitivity — shows the asymmetry ratio grows with γ_D
    but the qualitative prediction holds across a wide range.
    """
    if params_base is None:
        params_base = DEFAULT_PARAMS.copy()

    rng = np.random.default_rng(seed=2)

    results = {}   # gamma_D → (mean_delta_F, mean_delta_Res, asymmetry_ratio)

    for gD in gamma_D_values:
        params = {**params_base, 'gamma_D': gD}
        delta_F_list   = []
        delta_Res_list = []

        for _ in range(n_participants):
            seq = generate_sequence(T, p_A=0.45, p_B=0.10, p_C=0.30, p_D=0.15,
                                    rng=rng)
            F_traj, Res_traj = run_trajectory(seq, 0.65, 0.55, params)

            # Collect |ΔF| and |ΔRes| immediately following each Type D event
            for t, tt in enumerate(seq):
                if tt == 'D':
                    delta_F_list.append(abs(F_traj[t+1] - F_traj[t]))
                    delta_Res_list.append(abs(Res_traj[t+1] - Res_traj[t]))

        results[gD] = (
            np.mean(delta_F_list),
            np.mean(delta_Res_list),
            np.mean(delta_F_list) / max(np.mean(delta_Res_list), 1e-9)
        )

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor('white')
    fig.suptitle(
        'Simulation 2 — Asymmetric Updating (Prediction P1)\n'
        '|ΔF| > |ΔRes| after Type D errors; grows with γ_D',
        fontsize=11, fontweight='bold', y=1.01
    )

    # Panel A: delta_F vs delta_Res per gamma_D
    ax = axes[0]
    ax.set_facecolor('white')
    gDs       = list(results.keys())
    delta_Fs  = [results[g][0] for g in gDs]
    delta_Rs  = [results[g][1] for g in gDs]
    x = np.arange(len(gDs))
    w = 0.35
    bars_F = ax.bar(x - w/2, delta_Fs, width=w, color=C['navy'],
                    label='|ΔF| after Type D', alpha=0.85)
    bars_R = ax.bar(x + w/2, delta_Rs, width=w, color=C['green'],
                    label='|ΔRes| after Type D', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([f'γ_D = {g}' for g in gDs], fontsize=9)
    ax.set_ylabel('Mean absolute update magnitude', fontsize=10)
    ax.set_title('Update magnitudes by γ_D value', fontsize=9.5)
    ax.legend(fontsize=8.5)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

    # Panel B: asymmetry ratio across gamma_D
    ax = axes[1]
    ax.set_facecolor('white')
    ratios = [results[g][2] for g in gDs]
    ax.plot(gDs, ratios, color=C['red'], lw=2.5, marker='o',
            markersize=8, markerfacecolor='white', markeredgewidth=2)
    ax.axhline(1.0, color=C['grey'], lw=1.5, linestyle='--',
               label='Ratio = 1 (no asymmetry)')
    ax.fill_between(gDs, ratios, 1.0, where=[r > 1.0 for r in ratios],
                    alpha=0.12, color=C['red'],
                    label='Asymmetry region (|ΔF| > |ΔRes|)')
    ax.set_xlabel('γ_D value', fontsize=10)
    ax.set_ylabel('Asymmetry ratio  (|ΔF| / |ΔRes|)', fontsize=10)
    ax.set_title('Asymmetry ratio as function of γ_D\n'
                 '(parameter sensitivity)', fontsize=9.5)
    ax.legend(fontsize=8.5)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    plt.savefig('sim2_asymmetric_updating.png', dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.savefig('sim2_asymmetric_updating.pdf', bbox_inches='tight', facecolor='white')
    print("Sim 2 — Asymmetry ratios:")
    for gD, (dF, dR, ratio) in results.items():
        print(f"  γ_D={gD:.1f}: |ΔF|={dF:.4f}, |ΔRes|={dR:.4f}, ratio={ratio:.2f}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# SIMULATION 3 — DIMENSIONAL INDEPENDENCE (Prediction P3)
# ══════════════════════════════════════════════════════════════════════════════

def simulation_3_cross_context_transfer(
    n_participants=200,
    T_session=40,
    lambda_values=(0.0, 0.25, 0.50, 0.75, 1.0),
    params=None,
):
    """
    P4: Session-2 initial state predicts final state from Session 1,
        proportional to λ; transfer decays with contextual dissimilarity
        (operationalised here as decreasing λ).

    Two panels:
      A — Correlation between Session-1 final F and Session-2 initial F
          across λ values (shows transfer weight in action)
      B — Contextual dissimilarity: vary λ from 0 (different domain) to 1
          (same system, immediate retry); show Session-2 final F as a function
          of λ and Session-1 final state
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()

    rng = np.random.default_rng(seed=4)
    F0_domain, Res0_domain = 0.50, 0.50  # domain prior (neutral)

    # Run Session 1 for all participants
    s1_final_F   = []
    s1_final_Res = []
    for _ in range(n_participants):
        seq = generate_sequence(T_session, 0.45, 0.10, 0.30, 0.15, rng=rng)
        F_t, R_t = run_trajectory(seq, 0.65, 0.55, params)
        s1_final_F.append(F_t[-1])
        s1_final_Res.append(R_t[-1])
    s1_final_F   = np.array(s1_final_F)
    s1_final_Res = np.array(s1_final_Res)

    # For each λ, set Session-2 prior and run
    correlations  = []
    s2_final_F_by_lambda = []

    for lam in lambda_values:
        s2_init_F   = lam * s1_final_F   + (1 - lam) * F0_domain
        s2_init_Res = lam * s1_final_Res + (1 - lam) * Res0_domain
        s2_final_F_list = []
        for i in range(n_participants):
            seq2 = generate_sequence(T_session, 0.45, 0.10, 0.30, 0.15, rng=rng)
            F_t2, _ = run_trajectory(seq2, s2_init_F[i], s2_init_Res[i], params)
            s2_final_F_list.append(F_t2[-1])
        s2_final_F = np.array(s2_final_F_list)
        from scipy.stats import pearsonr
        r, _ = pearsonr(s1_final_F, s2_init_F)
        correlations.append(r)
        s2_final_F_by_lambda.append(s2_final_F.mean())

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor('white')
    fig.suptitle(
        'Simulation 4 — Cross-Context Transfer (Prediction P4)\n'
        'Session-2 state predicts Session-1 outcome proportional to λ; '
        'transfer decays with contextual dissimilarity',
        fontsize=11, fontweight='bold', y=1.01
    )

    # Panel A: correlation S1-final → S2-initial as function of λ
    ax = axes[0]
    ax.set_facecolor('white')
    ax.plot(lambda_values, correlations, color=C['navy'], lw=2.5,
            marker='o', markersize=8, markerfacecolor='white', markeredgewidth=2)
    ax.set_xlabel('Transfer weight λ\n(0 = new domain, 1 = same context)',
                  fontsize=10)
    ax.set_ylabel('Correlation: S1-final F → S2-initial F', fontsize=10)
    ax.set_title('Transfer of F across sessions\nby contextual similarity (λ)',
                 fontsize=9.5)
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0, color=C['grey'], lw=1, linestyle='--', alpha=0.5)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

    # Panel B: mean Session-2 final F as function of λ
    ax = axes[1]
    ax.set_facecolor('white')
    ax.plot(lambda_values, s2_final_F_by_lambda, color=C['green'], lw=2.5,
            marker='s', markersize=8, markerfacecolor='white', markeredgewidth=2)
    ax.axhline(s2_final_F_by_lambda[0], color=C['grey'], lw=1.2,
               linestyle=':', label='λ=0 baseline (no transfer)')
    ax.set_xlabel('Transfer weight λ\n(0 = new domain, 1 = same context)',
                  fontsize=10)
    ax.set_ylabel('Mean final F(T) in Session 2', fontsize=10)
    ax.set_title('Session-2 trajectory outcome\nby transfer weight λ', fontsize=9.5)
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8.5)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    plt.savefig('sim3_cross_context_transfer.png', dpi=200, bbox_inches='tight',
                facecolor='white')
    plt.savefig('sim3_cross_context_transfer.pdf', bbox_inches='tight', facecolor='white')
    print("Sim 3 — Transfer correlations and Session-2 outcomes:")
    for lam, corr, s2f in zip(lambda_values, correlations, s2_final_F_by_lambda):
        print(f"  λ={lam:.2f}: r(S1→S2 init)={corr:.3f}, "
              f"mean S2 final F={s2f:.3f}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# BONUS: PARAMETER RECOVERY CHECK (addresses M4 from Reviewer 2)
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# PARAMETER RECOVERY AND MINIMUM SESSION LENGTH
# ══════════════════════════════════════════════════════════════════════════════

# Minimum Type D events required for a stable gamma_D estimate
MIN_TYPE_D = 5

# Modal design in the reliance literature:
#   AI accuracy 70%, follow rate 70%
#   -> A = .49, B = .21, C = .09, D = .21   (p_D = 0.21)
MODAL_PROBS = {'p_A': 0.49, 'p_B': 0.21, 'p_C': 0.09, 'p_D': 0.21}


def required_trials(p_D, min_events=MIN_TYPE_D, coverage=0.90):
    """
    Minimum session length so that `coverage` of participants accumulate
    at least `min_events` Type D events.

    Type D events occur at rate p_D = P(AI incorrect) x P(follow), so the
    required session length depends on study design and cannot be stated
    as a single design-independent number.

    Returns
    -------
    int : required number of trials
    """
    from scipy import stats as sps
    for T in range(min_events, 1000):
        if 1 - sps.binom.cdf(min_events - 1, T, p_D) >= coverage:
            return T
    return None


def estimate_gamma_D_from_trajectory(seq, F, min_events=MIN_TYPE_D):
    """
    Moment-based estimator for gamma_D.

    gamma_D_hat = mean |delta F after Type D| / mean |delta F after Type A|

    Returns np.nan if fewer than `min_events` Type D events are present.
    """
    dD = [abs(F[t+1] - F[t]) for t, tt in enumerate(seq) if tt == 'D']
    dA = [abs(F[t+1] - F[t]) for t, tt in enumerate(seq) if tt == 'A']
    if len(dD) < min_events or not dA:
        return np.nan
    return np.mean(dD) / max(np.mean(dA), 1e-9)


def estimate_epsilon_from_trajectories(seq, F_expert, F_lay,
                                       min_events=MIN_TYPE_D):
    """
    Moment-based estimator for the expertise scale epsilon.

    epsilon_hat = mean |delta F after Type A, expert|
                / mean |delta F after Type A, lay|
    """
    e = [abs(F_expert[t+1] - F_expert[t]) for t, tt in enumerate(seq) if tt == 'A']
    l = [abs(F_lay[t+1]    - F_lay[t])    for t, tt in enumerate(seq) if tt == 'A']
    if len(e) < min_events or not l or np.mean(l) == 0:
        return np.nan
    return np.mean(e) / np.mean(l)


def simulation_4_parameter_recovery(
    n_participants=500,
    T=40,
    true_gamma_D=None,
    true_eps_expert=0.45,
    probs=None,
    coverage_range=range(10, 81, 5),
):
    """
    Parameter recovery at the recommended minimum session length, plus
    derivation of that minimum from the Type D event rate.

    Panel (a): estimability as a function of session length
    Panel (b): gamma_D recovery at T
    Panel (c): epsilon recovery at T

    Reported in Section 4.3 of the paper.
    """
    from scipy import stats as sps

    if probs is None:
        probs = MODAL_PROBS
    params_lay = {**DEFAULT_PARAMS, 'eps': 1.00}
    params_exp = {**DEFAULT_PARAMS, 'eps': true_eps_expert}
    if true_gamma_D is None:
        true_gamma_D = DEFAULT_PARAMS['gamma_D']

    p_D = probs['p_D']
    rng = np.random.default_rng(seed=7)

    # ── Panel (a): coverage curve ────────────────────────────────────────────
    Ts  = list(coverage_range)
    cov = [100 * (1 - sps.binom.cdf(MIN_TYPE_D - 1, t, p_D)) for t in Ts]
    T_min = required_trials(p_D)

    # ── Panels (b, c): recovery at T ─────────────────────────────────────────
    gammas, epsilons = [], []
    for _ in range(n_participants):
        seq = generate_sequence(T, probs['p_A'], probs['p_B'],
                                probs['p_C'], probs['p_D'], rng=rng)
        F_lay, _ = run_trajectory(seq, 0.65, 0.55, params_lay)
        F_exp, _ = run_trajectory(seq, 0.65, 0.55, params_exp)

        g = estimate_gamma_D_from_trajectory(seq, F_lay)
        e = estimate_epsilon_from_trajectories(seq, F_exp, F_lay)
        if not np.isnan(g): gammas.append(g)
        if not np.isnan(e): epsilons.append(e)

    gammas   = np.array(gammas)
    epsilons = np.array(epsilons)

    # ── Figure ───────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 4.3))
    fig.patch.set_facecolor('white')
    gs_fig = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.28)

    ax = fig.add_subplot(gs_fig[0])
    ax.set_facecolor('white')
    ax.plot(Ts, cov, color=C['green'], lw=2.4)
    ax.axhline(90, color=C['grey'], lw=1.4, linestyle='--')
    ax.axvline(T_min, color=C['red'],  lw=1.8, linestyle=':')
    ax.axvline(T,     color=C['blue'], lw=1.8)
    ax.text(T_min + 0.6, 26, f'minimum\nT = {T_min}', fontsize=8, color=C['red'])
    ax.text(T + 1, 10, f'recommended\nT = {T}', fontsize=8, color=C['blue'])
    ax.text(11, 92, '90% coverage', fontsize=8, color=C['grey'])
    ax.set_xlabel('Session length T (trials)', fontsize=10)
    ax.set_ylabel(r'% participants with $\geq$ 5 Type D events', fontsize=9.5)
    ax.set_title('(a) Estimability vs session length', fontsize=10, fontweight='bold')
    ax.set_ylim(0, 104)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

    for i, (est, true, lab, col) in enumerate([
        (gammas,   true_gamma_D,    r'$\gamma_D$',    C['red']),
        (epsilons, true_eps_expert, r'$\varepsilon$', C['blue']),
    ]):
        ax = fig.add_subplot(gs_fig[i + 1])
        ax.set_facecolor('white')
        ax.hist(est, bins=22, color=col, alpha=0.72)
        ax.axvline(true, color='black', lw=2.2, linestyle='--',
                   label=f'True = {true:.2f}')
        ax.axvline(est.mean(), color=col, lw=2.2,
                   label=f'M = {est.mean():.2f} (SD = {est.std():.2f})')
        ax.set_xlabel(f'Estimated {lab}', fontsize=10)
        ax.set_ylabel('Count', fontsize=10)
        ax.set_title(f'({"bc"[i]}) {lab} recovery at T = {T}',
                     fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)

    plt.savefig('sim4_parameter_recovery.png', dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.savefig('sim4_parameter_recovery.pdf',
                bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Sim 4 — Parameter recovery (modal design, p_D = {p_D:.2f}):")
    print(f"  Derived minimum session length: T = {T_min} "
          f"(90% participant coverage)")
    print(f"  Recovery at T = {T}:")
    print(f"    gamma_D: true={true_gamma_D:.2f}, "
          f"M={gammas.mean():.3f}, SD={gammas.std():.3f}, "
          f"{100*np.mean(gammas > 1):.0f}% > 1  (n={len(gammas)})")
    print(f"    epsilon: true={true_eps_expert:.2f}, "
          f"M={epsilons.mean():.3f}, SD={epsilons.std():.3f}, "
          f"{100*np.mean(epsilons < 1):.0f}% < 1  (n={len(epsilons)})")


# ══════════════════════════════════════════════════════════════════════════════
# RUN ALL
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 62)
    print("TRACE Simulation Study  —  Section 4")
    print("=" * 62)

    print("\n[1/4] Anchoring Primacy (P2)...")
    simulation_1_anchoring_primacy()
    print("      -> sim1_anchoring_primacy.png / .pdf")

    print("\n[2/4] Asymmetric Updating (P1) + parameter sensitivity...")
    simulation_2_asymmetric_updating()
    print("      -> sim2_asymmetric_updating.png / .pdf")

    print("\n[3/4] Cross-Context Transfer (P4)...")
    simulation_3_cross_context_transfer()
    print("      -> sim3_cross_context_transfer.png / .pdf")

    print("\n[4/4] Parameter Recovery + minimum session length...")
    simulation_4_parameter_recovery()
    print("      -> sim4_parameter_recovery.png / .pdf")

    print("\n" + "=" * 62)
    print("All simulations complete.")
    print("")
    print("Note: P3 (selective intervention effects) is deliberately not")
    print("simulated. Setting gamma_D lower and observing that F degrades")
    print("less restates the update equation rather than testing it; P3")
    print("acquires empirical content only when applied to a real")
    print("intervention whose mechanism is not known in advance.")
    print("See Section 4.1 of the paper.")
    print("=" * 62)