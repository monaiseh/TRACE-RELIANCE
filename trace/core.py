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
Naiseh, M. (2026). Reliance as a Trajectory: The TRACE Model of
Dynamic Human Reliance on AI. Manuscript under review.

Components
----------
  Component 1  —  Prior [F0, Res0]
  Component 2  —  Update Function (4 trial types, asymmetric)
  Component 3  —  Decision Function (SDT-grounded)
  Component 4  —  Transfer Function (cross-context)
"""

import warnings
import numpy as np

from . import model as _model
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

def _model_params(params):
    """Map this module's parameter names onto the canonical model's.

    Both spellings are accepted: the original `alpha_A`/`alpha_B`/`alpha_C`
    and the canonical `a_A`/`a_B`/`b_B`/`a_C`. Anything absent falls back to
    the canonical defaults.
    """
    p = dict(_model.default_params())
    alias = {'alpha_A': 'a_A', 'alpha_B': 'a_B', 'beta_B': 'b_B',
             'alpha_C': 'a_C', 'c_context': 'c_ctx'}
    for k, v in (params or {}).items():
        if k == 'eps':
            continue
        p[alias.get(k, k)] = v
    # Type B raises Res at its own rate; if only alpha_B was given, reuse it,
    # which is what the original single-rate parameterisation assumed.
    if params and 'alpha_B' in params and 'beta_B' not in params \
            and 'b_B' not in params:
        p['b_B'] = params['alpha_B']
    return p


def trace_update(F, Res, trial_type, params):
    """
    Apply one TRACE update step (Component 2).

    Updates are proportional to the distance from the relevant bound, so the
    state cannot leave [0, 1] and no corner is absorbing:

        A   F   += eps * alpha_A * (1 - F)
        B   F   -= eps * alpha_B * F ;        Res += eps * beta_B * (1 - Res)
        C   Res += eps * alpha_C * (1 - Res)
        D   F   -= eps * gamma_D * alpha_A * F ;
            Res -= eps * delta_D * alpha_C * Res

    Parameters
    ----------
    F, Res : float in [0, 1]
        Current latent state.
    trial_type : str in {'A', 'B', 'C', 'D'}
    params : dict
        alpha_A / a_A, alpha_B / a_B, beta_B / b_B, alpha_C / a_C,
        gamma_D, delta_D, eps.

    Returns
    -------
    F_new, Res_new : float, both in [0, 1]
    """
    if trial_type not in ('A', 'B', 'C', 'D'):
        raise ValueError(f"unknown trial type {trial_type!r}")
    p = _model_params(params)
    eps = (params or {}).get('eps', 1.0)
    ai_correct = trial_type in ('A', 'B')
    followed = trial_type in ('A', 'D')
    return _model._update(F, Res, ai_correct, followed, p, eps, rule='delta')


# ── Component 3: Decision Function ───────────────────────────────────────────

def trace_decision(F, Res, context=None, params=None):
    """
    Map the latent state [F, Res] to the two response rates (Component 3).

    The four trial types are the signal-detection confusion matrix, so the
    decision function emits two correctness-conditioned rates rather than one
    follow probability:

        d'(t) = kappa * (F + Res)
        c(t)  = -eta * (F - Res) + c_ctx
        hit   = P(follow | AI correct)   = Phi( d'/2 - c)
        fa    = P(follow | AI incorrect) = Phi(-d'/2 - c)

    RAIR is the hit rate and RSR is one minus the false-alarm rate, so the
    field's two appropriateness measures are the model's response rates rather
    than quantities computed afterwards from counts.

    A single follow probability would not do: with kappa = eta = 1/2 it reduces
    to Phi(F - c_ctx), and Res(t) drops out of the readout entirely however the
    update rules move it.

    Parameters
    ----------
    F, Res : float in [0, 1]
    context : dict, optional
        'stakes' and 'confidence' shift the criterion; 'format' shifts
        discriminability.
    params : dict, optional
        kappa, eta, c_ctx. Defaults to the canonical values.

    Returns
    -------
    hit, fa : float
        P(follow) when the AI is correct, and when it is not.
    d_prime, c : float
    """
    ctx = context or {}
    p = _model_params(params)
    p['c_ctx'] = p.get('c_ctx', 0.0) + \
        (ctx.get('stakes', 0.0) - ctx.get('confidence', 0.0)) * 0.5
    d_prime = p['kappa'] * (F + Res) + ctx.get('format', 0.0)
    c = -p['eta'] * (F - Res) + p['c_ctx']
    hit = _model._Phi(0.5 * d_prime - c)
    fa = _model._Phi(-0.5 * d_prime - c)
    return float(hit), float(fa), float(d_prime), float(c)


def generate_decision(F, Res, ai_correct, context=None, rng=None, params=None):
    """
    Generate a binary follow/resist decision from the latent state.

    `ai_correct` is required: the response rate differs by whether the advice
    is correct, and that is a property of the trial the experimenter sets, not
    of the participant. The choice is emitted here; the trial type follows from
    it afterwards.

    Returns
    -------
    decision : int  (1 = followed the advice, 0 = resisted it)
    p_follow : float
    """
    if rng is None:
        rng = np.random.default_rng()
    hit, fa, _, _ = trace_decision(F, Res, context, params)
    p_follow = hit if ai_correct else fa
    return int(rng.random() < p_follow), float(p_follow)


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

        # Whether the advice is correct is a property of the trial, fixed by
        # the design and known before the participant responds.
        ai_correct = bool(ai[t] == gt[t])

        # Component 3: emit the choice. The trial type is classified only
        # afterwards, because it is defined by the choice.
        decision, p_follow = generate_decision(
            F, Res, ai_correct, context=ctx, rng=rng, params=params)
        _, _, d_prime, c = trace_decision(F, Res, context=ctx, params=params)

        human_follows = bool(decision)

        if   ai_correct     and     human_follows: tt = 'A'
        elif ai_correct     and not human_follows: tt = 'B'
        elif not ai_correct and not human_follows: tt = 'C'
        else:                                      tt = 'D'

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
    # update function (Component 2)
    'alpha_A': 0.04,
    'alpha_B': 0.03,
    'beta_B':  0.03,
    'alpha_C': 0.04,
    'gamma_D': 1.80,
    'delta_D': 0.50,
    'eps':     1.00,
    # decision function (Component 3)
    'kappa':   1.60,
    'eta':     0.90,
    'c_ctx':   0.10,
}

# gamma_D is a free positive parameter, not a constrained one. The model
# predicts gamma_D > 1; fitted to human data in the accompanying paper it is
# estimated near 0.2, with 1 excluded. The default above is the predicted
# value and is used for simulation, not as an estimate.