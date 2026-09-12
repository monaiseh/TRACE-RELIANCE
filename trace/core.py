"""
trace/core.py  (updated for revision)
======================================
Core algorithm for the TRACE model:
Trajectory of Reliance Across Cumulative Experience.

This version adds Component 3 (Decision Function) to the
existing update function, making the full generative model
available for simulation and parameter estimation.

The decision function is now consistent with:
  - The pseudocode in Algorithm 1
  - The text description in Section 3.4

Reference
---------
Naiseh et al. (2026). Reliance as a Trajectory: The TRACE Model of
Dynamic Human Reliance on AI. International Journal of Human-Computer
Interaction.

Components
----------
  Component 1  —  Prior [F0, Res0]
  Component 2  —  Update Function (4 trial types, asymmetric)
  Component 3  —  Decision Function (SDT-grounded)
  Component 4  —  Transfer Function (cross-context)
"""

import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
from scipy.stats import norm   # for Phi (standard normal CDF)


# ── Trial classification ──────────────────────────────────────────────────────

def classify_trials(ai_recommendation, human_decision, ground_truth) -> pd.Series:
    """
    Classify each trial into one of the four TRACE trial types.

    Types
    -----
    A — AI correct   + human followed    (appropriate reliance)
    B — AI correct   + human resisted    (under-reliance error)
    C — AI incorrect + human resisted    (appropriate self-reliance)
    D — AI incorrect + human followed    (over-reliance error)

    Parameters
    ----------
    ai_recommendation, human_decision, ground_truth : array-like

    Returns
    -------
    pd.Series of str  ('A', 'B', 'C', or 'D')
    """
    ai  = np.array(ai_recommendation)
    hum = np.array(human_decision)
    gt  = np.array(ground_truth)

    ai_correct    = (ai == gt).astype(bool)
    human_follows = (hum == ai).astype(bool)

    result = np.empty(len(ai), dtype='U1')
    result[ ai_correct &  human_follows] = 'A'
    result[ ai_correct & ~human_follows] = 'B'
    result[~ai_correct & ~human_follows] = 'C'
    result[~ai_correct &  human_follows] = 'D'

    return pd.Series(result)


# ── Component 2: Update Function ─────────────────────────────────────────────

def trace_update(F, Res, trial_type, params):
    """
    Apply one TRACE update step (Component 2).

    Parameters
    ----------
    F, Res : float in [0, 1]
        Current latent state.
    trial_type : str in {'A', 'B', 'C', 'D'}
    params : dict with keys:
        alpha_A  — reinforcement rate for Type A
        alpha_B  — penalty rate for Type B
        alpha_C  — reinforcement rate for Type C
        gamma_D  — loss-aversion asymmetry weight (> 1)
        delta_D  — cross-dimensional contamination from Type D
        eps      — expertise update scale (< 1 for experts)

    Returns
    -------
    F_new, Res_new : float, both in [0, 1]
    """
    aA  = params['alpha_A']
    aB  = params['alpha_B']
    aC  = params['alpha_C']
    gD  = params['gamma_D']
    dD  = params['delta_D']
    eps = params['eps']

    F_new, Res_new = F, Res

    if trial_type == 'A':
        F_new   = F + eps * aA
        Res_new = Res                          # unaffected

    elif trial_type == 'B':
        F_new   = F   - eps * aB
        Res_new = Res + eps * aB              # resistance confirmed

    elif trial_type == 'C':
        F_new   = F                            # unaffected
        Res_new = Res + eps * aC

    elif trial_type == 'D':
        F_new   = F   - eps * gD * aA         # loss-aversion amplified
        Res_new = Res - eps * dD * aC         # cross-dimensional contamination

    return float(np.clip(F_new, 0, 1)), float(np.clip(Res_new, 0, 1))


# ── Component 3: Decision Function ───────────────────────────────────────────

def trace_decision(F, Res, context=None):
    """
    Map the latent state [F, Res] to a follow probability (Component 3).

    This implements the SDT-consistent decision function described in
    Section 3.4. It is consistent with signal detection theory but not
    formally derived from it.

    Discriminability
    ----------------
    d_prime(t) = (F(t) + Res(t)) / 2

    High F + high Res → high discriminability (appropriately reliant user).
    Low F  + low Res  → low discriminability  (disengaged user).
    Imbalanced state  → intermediate discriminability.

    Response bias
    -------------
    c(t) = c_state(t) + c_ctx(t)
    c_state(t) = -(F(t) - Res(t)) / 2    # directional bias from latent state
    c_ctx(t)   = f(confidence, stakes, format)  # contextual modulation

    High F relative to Res → liberal bias (negative c → more following).
    High Res relative to F → conservative bias (positive c → more resistance).
    F == Res               → no directional bias (c = 0).

    Follow probability
    ------------------
    p(t) = Φ(d'(t) − c(t))
    where Φ is the standard normal CDF.

    Parameters
    ----------
    F, Res : float in [0, 1]
        Current latent state.
    context : dict, optional
        Contextual modulators:
          confidence : float in [-1, 1]  (negative = low confidence → lower criterion)
          stakes     : float in [-1, 1]  (positive = high stakes → raise criterion)
          format     : float in [-1, 1]  (positive = uncertainty display → higher d')
        Defaults to zero (no contextual modulation).

    Returns
    -------
    p_follow : float in (0, 1)
        Probability of following the AI recommendation on this trial.
    d_prime  : float >= 0
        Discriminability.
    c        : float
        Combined response criterion.
    """
    if context is None:
        context = {'confidence': 0.0, 'stakes': 0.0, 'format': 0.0}

    # Discriminability — mean of both latent dimensions
    # High F + high Res → high discriminability (appropriately reliant)
    # Low F  + low Res  → low discriminability  (disengaged)
    # Imbalanced (high F, low Res or vice versa) → intermediate
    d_prime = (F + Res) / 2.0

    # Presentation format can improve discriminability
    d_prime_eff = float(np.clip(d_prime + context.get('format', 0.0), 0.0, 1.0))

    # Response bias — signed difference between dimensions
    # High F relative to Res → liberal bias (negative c → more following)
    # High Res relative to F → conservative bias (positive c → more resistance)
    # F == Res → no directional bias (c = 0)
    c_state = -(F - Res) / 2.0

    # Contextual criterion shift
    # High confidence → lower threshold (more following)
    # High stakes     → higher threshold (more caution)
    c_ctx = (context.get('stakes', 0.0) - context.get('confidence', 0.0)) * 0.5

    c = c_state + c_ctx

    # Follow probability via probit: p = Φ(d'(t) − c(t))
    p_follow = float(norm.cdf(d_prime_eff - c))
    p_follow = float(np.clip(p_follow, 1e-6, 1 - 1e-6))

    return p_follow, d_prime_eff, c


def generate_decision(F, Res, context=None, rng=None):
    """
    Generate a binary follow/resist decision from the latent state.

    Parameters
    ----------
    F, Res : float in [0, 1]
    context : dict, optional  (see trace_decision)
    rng : numpy RandomGenerator, optional

    Returns
    -------
    decision : int  (1 = follow, 0 = resist)
    p_follow : float
    """
    if rng is None:
        rng = np.random.default_rng()
    p_follow, _, _ = trace_decision(F, Res, context)
    return int(rng.random() < p_follow), p_follow


# ── Component 4: Transfer Function ───────────────────────────────────────────

def trace_transfer(R_final, P_domain, lam):
    """
    Compute the initial state for the next context (Component 4).

    R0_next = λ · R_final + (1 - λ) · P_domain

    Parameters
    ----------
    R_final : tuple (F_final, Res_final)
        Final state at end of context k.
    P_domain : tuple (F_domain, Res_domain)
        Domain-level baseline prior for context k+1.
    lam : float in [0, 1]
        Transfer weight. 0 = no transfer, 1 = full transfer.
        Moderated by contextual similarity, temporal proximity,
        and AI system continuity.

    Returns
    -------
    F0_next, Res0_next : float, float
        Initial state for context k+1.
    """
    F_next   = lam * R_final[0] + (1 - lam) * P_domain[0]
    Res_next = lam * R_final[1] + (1 - lam) * P_domain[1]
    return float(np.clip(F_next, 0, 1)), float(np.clip(Res_next, 0, 1))


# ── Full generative model ─────────────────────────────────────────────────────

def run_full_trace(
    ai_sequence,
    ground_truth,
    F0, Res0,
    params,
    context_sequence=None,
    rng=None,
):
    """
    Run the full TRACE generative model for one participant-session.

    Generates decisions trial by trial using Components 2 and 3.
    Ground truth and AI recommendations are used to classify trials
    AFTER the decision is made (Component 3 generates the decision;
    the trial type follows from the outcome).

    Parameters
    ----------
    ai_sequence : array-like of int/bool
        AI recommendation on each trial (1 = recommend follow, 0 = recommend resist).
    ground_truth : array-like of int/bool
        Correct answer on each trial.
    F0, Res0 : float
        Prior state.
    params : dict
        Update function parameters (see trace_update).
    context_sequence : list of dict, optional
        Contextual modulators per trial (see trace_decision).
    rng : numpy RandomGenerator, optional

    Returns
    -------
    pd.DataFrame with columns:
        trial, ai, gt, decision, trial_type, F, Res,
        p_follow, d_prime, criterion
    """
    if rng is None:
        rng = np.random.default_rng()

    ai  = np.array(ai_sequence)
    gt  = np.array(ground_truth)
    T   = len(ai)

    if context_sequence is None:
        context_sequence = [None] * T

    rows = []
    F, Res = F0, Res0

    for t in range(T):
        ctx = context_sequence[t]

        # Component 3: generate decision
        decision, p_follow = generate_decision(F, Res, context=ctx, rng=rng)
        _, d_prime, c      = trace_decision(F, Res, context=ctx)

        # Classify trial outcome
        ai_correct    = (ai[t] == gt[t])
        human_follows = (decision == ai[t])

        if   ai_correct  and     human_follows: tt = 'A'
        elif ai_correct  and not human_follows: tt = 'B'
        elif not ai_correct and not human_follows: tt = 'C'
        else:                                   tt = 'D'

        rows.append({
            'trial':     t + 1,
            'ai':        int(ai[t]),
            'gt':        int(gt[t]),
            'decision':  decision,
            'trial_type': tt,
            'F':         F,
            'Res':       Res,
            'p_follow':  p_follow,
            'd_prime':   d_prime,
            'criterion': c,
        })

        # Component 2: update state
        F, Res = trace_update(F, Res, tt, params)

    return pd.DataFrame(rows)


# ── Trajectory computation (from observed data) ───────────────────────────────

def compute_trajectories(trial_types, burn_in=5):
    """
    Compute running RAIR(t) and RSR(t) from observed trial type labels.

    Parameters
    ----------
    trial_types : pd.Series of str ('A', 'B', 'C', 'D')
    burn_in : int
        Number of initial trials to mark as NaN (small-sample instability).

    Returns
    -------
    pd.DataFrame with columns: trial, trial_type, rair, rsr,
                                n_ai_correct, n_ai_incorrect
    """
    types = trial_types.reset_index(drop=True)
    n = len(types)

    rair = np.full(n, np.nan)
    rsr  = np.full(n, np.nan)
    n_correct   = np.zeros(n, dtype=int)
    n_incorrect = np.zeros(n, dtype=int)

    cum_a = cum_b = cum_c = cum_d = 0

    for i, t in enumerate(types):
        if   t == 'A': cum_a += 1
        elif t == 'B': cum_b += 1
        elif t == 'C': cum_c += 1
        elif t == 'D': cum_d += 1

        ai_corr   = cum_a + cum_b
        ai_incorr = cum_c + cum_d

        n_correct[i]   = ai_corr
        n_incorrect[i] = ai_incorr

        if i >= burn_in:
            rair[i] = cum_a / ai_corr   if ai_corr   > 0 else np.nan
            rsr[i]  = cum_c / ai_incorr if ai_incorr > 0 else np.nan

    return pd.DataFrame({
        'trial':          np.arange(1, n + 1),
        'trial_type':     types.values,
        'rair':           rair,
        'rsr':            rsr,
        'n_ai_correct':   n_correct,
        'n_ai_incorrect': n_incorrect,
    })


def compute_trajectories_by_participant(
    df, participant_col='participant_id', trial_col='trial',
    ai_col='ai_recommendation', human_col='human_decision',
    gt_col='ground_truth', burn_in=5,
):
    """
    Apply classify_trials + compute_trajectories to every participant.
    """
    results = []
    for pid, group in df.groupby(participant_col):
        group = group.sort_values(trial_col).reset_index(drop=True)
        types = classify_trials(group[ai_col], group[human_col], group[gt_col])
        traj  = compute_trajectories(types, burn_in=burn_in)
        group = group.copy()
        group['trial_type']     = traj['trial_type'].values
        group['rair']           = traj['rair'].values
        group['rsr']            = traj['rsr'].values
        group['n_ai_correct']   = traj['n_ai_correct'].values
        group['n_ai_incorrect'] = traj['n_ai_incorrect'].values
        results.append(group)
    return pd.concat(results, ignore_index=True)


# ── Parameter estimation ──────────────────────────────────────────────────────

def estimate_gamma_D(traj_df):
    """
    Estimate γ_D from the asymmetry ratio of update magnitudes.

    γ_D_hat = mean |ΔF after Type D| / mean |ΔF after Type A|
    """
    rair = traj_df['rair'].values
    types = traj_df['trial_type'].values

    delta_D, delta_A = [], []
    for i in range(1, len(rair)):
        if np.isnan(rair[i]) or np.isnan(rair[i-1]):
            continue
        if types[i-1] == 'D':
            delta_D.append(abs(rair[i] - rair[i-1]))
        elif types[i-1] == 'A':
            delta_A.append(abs(rair[i] - rair[i-1]))

    if not delta_A or not delta_D:
        warnings.warn("Insufficient Type A or D events for γ_D estimation.")
        return np.nan

    return float(np.mean(delta_D) / max(np.mean(delta_A), 1e-9))


def estimate_lambda(session1_final, session2_initial,
                    participant_col='participant_id',
                    rair_col='rair_final', rsr_col='rsr_final'):
    """
    Estimate transfer weight λ from two-session data.
    λ is estimated as the regression coefficient of
    session-1 final RAIR predicting session-2 initial RAIR.
    """
    merged = session1_final.merge(
        session2_initial, on=participant_col, suffixes=('_s1', '_s2')
    ).dropna(subset=[rair_col+'_s1', rair_col+'_s2'])

    n = len(merged)
    if n < 3:
        warnings.warn("Fewer than 3 matched participants — λ estimate unreliable.")
        return {'lambda_rair': np.nan, 'lambda_rsr': np.nan, 'n': n}

    lam_rair = float(np.polyfit(merged[rair_col+'_s1'], merged[rair_col+'_s2'], 1)[0])
    lam_rsr  = float(np.polyfit(merged[rsr_col+'_s1'],  merged[rsr_col+'_s2'],  1)[0])

    return {'lambda_rair': lam_rair, 'lambda_rsr': lam_rsr, 'n': n}


# ── Utility ───────────────────────────────────────────────────────────────────

def get_quadrant(rair, rsr):
    """Return the TRACE state space quadrant for a given [rair, rsr] point."""
    if np.isnan(rair) or np.isnan(rsr):
        return 'unknown'
    if rair >= 0.5 and rsr >= 0.5: return 'appropriate_reliance'
    if rair >= 0.5 and rsr <  0.5: return 'over_reliance'
    if rair <  0.5 and rsr >= 0.5: return 'under_reliance'
    return 'disengagement'


DEFAULT_PARAMS = {
    'alpha_A': 0.04,
    'alpha_B': 0.03,
    'alpha_C': 0.04,
    'gamma_D': 1.80,
    'delta_D': 0.50,
    'eps':     1.00,
}