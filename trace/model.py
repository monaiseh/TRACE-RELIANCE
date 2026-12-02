"""
Canonical TRACE implementation: state, update rules, decision function,
simulation and likelihood.

This module is the reference for the model as specified in the paper. The
decision function emits two correctness-conditioned response rates rather than
a single follow probability, and the update rules are proportional to the
distance from the bound. `core.py` delegates Components 2 and 3 to the
functions defined here, so there is one implementation of the model, not two.
"""
from __future__ import annotations

import math

import numpy as np


def _Phi(x: float) -> float:
    """Standard normal CDF.

    math.erf is used in place of scipy.stats.norm.cdf because the likelihood
    calls this once per trial inside an optimiser loop, and scipy's scalar
    path carries enough per-call overhead to dominate the fit by an order of
    magnitude. The two agree to machine precision.
    """
    return 0.5 * (1.0 + math.erf(x * 0.7071067811865476))

# ---------------------------------------------------------------- parameters

PARAM_NAMES = ['F0', 'Res0', 'a_A', 'a_B', 'b_B', 'a_C', 'gamma_D', 'delta_D',
               'kappa', 'eta', 'c_ctx']

# Bounds used for both simulation and estimation. Learning rates are per-trial
# increments on a [0,1] state, so they are small; gamma_D > 1 is the model's
# asymmetry claim and is allowed to fall below 1 so that the claim can fail.
BOUNDS = {
    'F0':      (0.05, 0.95),
    'Res0':    (0.05, 0.95),
    'a_A':     (0.001, 0.20),
    'a_B':     (0.001, 0.20),
    'b_B':     (0.001, 0.20),
    'a_C':     (0.001, 0.20),
    'gamma_D': (0.20, 6.00),
    'delta_D': (0.00, 3.00),
    'kappa':   (0.10, 4.00),
    'eta':     (0.10, 4.00),
    'c_ctx':   (-1.50, 1.50),
}


def default_params() -> dict:
    return dict(F0=0.55, Res0=0.30, a_A=0.020, a_B=0.030, b_B=0.040,
                a_C=0.025, gamma_D=2.50, delta_D=0.60,
                kappa=1.60, eta=0.90, c_ctx=0.10)


def _vec(p: dict) -> np.ndarray:
    return np.array([p[k] for k in PARAM_NAMES], float)


def _dict(v: np.ndarray) -> dict:
    return {k: float(x) for k, x in zip(PARAM_NAMES, v)}


# ------------------------------------------------------------ decision function

def follow_probs(F: float, Res: float, p: dict) -> tuple[float, float]:
    """Return (hit rate, false-alarm rate) for the current state.

    hit  = P(follow | AI correct), fa = P(follow | AI incorrect).
    These are two different numbers. A single follow probability collapses the
    state: with kappa = eta = 1/2 the model reduces to Phi(F - c_ctx) and Res(t)
    drops out of the readout entirely.
    """
    d_prime = p['kappa'] * (F + Res)
    c = -p['eta'] * (F - Res) + p['c_ctx']
    return (_Phi(0.5 * d_prime - c), _Phi(-0.5 * d_prime - c))


def _update(F: float, Res: float, ai_correct: bool, followed: bool,
            p: dict, eps: float, rule: str = 'delta') -> tuple[float, float]:
    """Apply the Component-2 update for the trial type just REALISED.

    Called only after the choice is known, which is the whole point.

    rule='additive' applies a fixed increment per event, with the state clipped
    into [0,1]. When the model generates its own trajectory, that rule is
    unstable. Type A and Type C
    events push F and Res up, a higher state makes those same events more likely,
    and the clip at 1.0 makes the (1,1) corner absorbing: in simulation ~82% of
    runs end pinned there and stay, so the model predicts that nearly every user
    converges on perfect calibration and never leaves. The literature the paper
    reviews documents the opposite. The instability was present in the published
    model too; it was unobservable because a model that consumes its own output
    never runs forward far enough to show it.

    rule='delta' (the default here) replaces the fixed increment with a
    proportional one, as in standard trial-level learning models: a state near
    its ceiling gains little from a confirming event and a state near its floor
    loses little from a disconfirming one. This keeps every commitment the paper
    makes --- the four trial types retain distinct signatures, and gamma_D > 1
    still means a Type D event moves F further than a Type A event, now in
    proportional terms --- while removing the absorbing corner and making the
    clip unnecessary, since the state cannot leave [0,1].
    """
    if rule == 'additive':
        if ai_correct and followed:               # Type A
            F += eps * p['a_A']
        elif ai_correct and not followed:         # Type B
            F -= eps * p['a_B']
            Res += eps * p['b_B']
        elif (not ai_correct) and not followed:   # Type C
            Res += eps * p['a_C']
        else:                                     # Type D
            F -= eps * p['gamma_D'] * p['a_A']
            Res -= eps * p['delta_D'] * p['a_C']
        return float(np.clip(F, 0.0, 1.0)), float(np.clip(Res, 0.0, 1.0))

    if ai_correct and followed:                   # Type A
        F += eps * p['a_A'] * (1.0 - F)
    elif ai_correct and not followed:             # Type B
        F -= eps * p['a_B'] * F
        Res += eps * p['b_B'] * (1.0 - Res)
    elif (not ai_correct) and not followed:       # Type C
        Res += eps * p['a_C'] * (1.0 - Res)
    else:                                         # Type D
        F -= eps * p['gamma_D'] * p['a_A'] * F
        Res -= eps * p['delta_D'] * p['a_C'] * Res
    return float(np.clip(F, 0.0, 1.0)), float(np.clip(Res, 0.0, 1.0))


def trial_type(ai_correct: bool, followed: bool) -> str:
    if ai_correct:
        return 'A' if followed else 'B'
    return 'D' if followed else 'C'


# ---------------------------------------------------------------- simulation

def simulate(params: dict, ai_correct: np.ndarray, eps: float = 1.0,
             rng: np.random.Generator | None = None,
             rule: str = 'delta') -> dict:
    """Generate a choice sequence. Nothing about the choices is supplied.

    `ai_correct` is a property of the world (the experimenter's design), known
    before the trial; the participant's choice is not. The choice is therefore
    emitted before the trial type is classified, since the trial type is defined
    by the choice.
    """
    rng = np.random.default_rng() if rng is None else rng
    T = len(ai_correct)
    F, Res = params['F0'], params['Res0']

    choices = np.zeros(T, dtype=int)
    Ft = np.zeros(T)
    Rt = np.zeros(T)
    types = []

    for t in range(T):
        Ft[t], Rt[t] = F, Res
        hit, fa = follow_probs(F, Res, params)          # state -> rates
        pf = hit if ai_correct[t] else fa               # correctness enters HERE
        followed = bool(rng.random() < pf)              # choice generated
        choices[t] = int(followed)
        types.append(trial_type(bool(ai_correct[t]), followed))  # classify AFTER
        F, Res = _update(F, Res, bool(ai_correct[t]), followed, params, eps, rule)

    return dict(choices=choices, ai_correct=np.asarray(ai_correct, int),
                F=Ft, Res=Rt, types=types)


# ---------------------------------------------------------------- likelihood

_EPS = 1e-12


def loglik(v: np.ndarray, choices: np.ndarray, ai_correct: np.ndarray,
           eps: float = 1.0, free: list[str] | None = None,
           fixed: dict | None = None, rule: str = 'delta') -> float:
    """Log-likelihood of an observed choice sequence.

    The latent trajectory is deterministic given the parameters and the OBSERVED
    choices, so the likelihood is a plain product of Bernoulli terms and needs no
    filtering. Using the realised trial types here is legitimate because the
    choices are observed when fitting; it was not legitimate when generating.
    """
    p = dict(fixed or {})
    names = free if free is not None else PARAM_NAMES
    p.update({k: float(x) for k, x in zip(names, v)})
    for k in PARAM_NAMES:
        p.setdefault(k, default_params()[k])

    F, Res = p['F0'], p['Res0']
    ll = 0.0
    for t in range(len(choices)):
        hit, fa = follow_probs(F, Res, p)
        pf = hit if ai_correct[t] else fa
        pf = min(max(pf, _EPS), 1.0 - _EPS)
        ll += math.log(pf) if choices[t] else math.log1p(-pf)
        F, Res = _update(F, Res, bool(ai_correct[t]), bool(choices[t]), p, eps, rule)
    return float(ll)


def rair_rsr(res: dict) -> tuple[float, float]:
    """RAIR and RSR as the paper defines them, from realised trial types."""
    ty = np.array(res['types'])
    nA, nB = int((ty == 'A').sum()), int((ty == 'B').sum())
    nC, nD = int((ty == 'C').sum()), int((ty == 'D').sum())
    rair = nA / (nA + nB) if (nA + nB) else float('nan')
    rsr = nC / (nC + nD) if (nC + nD) else float('nan')
    return rair, rsr


# ------------------------------------------------- fast likelihood (hot path)

def loglik_fast(v: np.ndarray, choices, ai_correct, eps: float = 1.0,
                free: list[str] | None = None, fixed: dict | None = None,
                rule: str = 'delta') -> float:
    """Identical to loglik() but with every parameter unpacked to a local float
    and both helper calls inlined.

    loglik() reads each parameter out of a dict and calls two helper functions
    once per trial. Inside a multi-start optimiser that dominates the run: the
    per-trial cost falls by roughly an order of magnitude here, which is what
    makes a recovery study at T = 1000 feasible at all. The two functions are
    checked against each other in tests_trace.py.
    """
    p = dict(default_params())
    p.update(fixed or {})
    names = free if free is not None else PARAM_NAMES
    for k, x in zip(names, v):
        p[k] = float(x)

    F = p['F0']; Res = p['Res0']
    a_A = p['a_A']; a_B = p['a_B']; b_B = p['b_B']; a_C = p['a_C']
    gD = p['gamma_D']; dD = p['delta_D']
    kap = p['kappa']; eta = p['eta']; cc = p['c_ctx']
    eA = eps * a_A; eB = eps * a_B; eBb = eps * b_B; eC = eps * a_C
    eD_F = eps * gD * a_A; eD_R = eps * dD * a_C
    delta = (rule != 'additive')

    INV = 0.7071067811865476
    erf = math.erf
    log = math.log
    log1p = math.log1p

    ll = 0.0
    for t in range(len(choices)):
        dp = kap * (F + Res)
        c = -eta * (F - Res) + cc
        z = (0.5 * dp - c) if ai_correct[t] else (-0.5 * dp - c)
        pf = 0.5 * (1.0 + erf(z * INV))
        if pf < _EPS:
            pf = _EPS
        elif pf > 1.0 - _EPS:
            pf = 1.0 - _EPS
        y = choices[t]
        ll += log(pf) if y else log1p(-pf)

        if ai_correct[t]:
            if y:                                   # Type A
                F += eA * (1.0 - F) if delta else eA
            else:                                   # Type B
                F -= eB * F if delta else eB
                Res += eBb * (1.0 - Res) if delta else eBb
        else:
            if y:                                   # Type D
                F -= eD_F * F if delta else eD_F
                Res -= eD_R * Res if delta else eD_R
            else:                                   # Type C
                Res += eC * (1.0 - Res) if delta else eC
        if F < 0.0:
            F = 0.0
        elif F > 1.0:
            F = 1.0
        if Res < 0.0:
            Res = 0.0
        elif Res > 1.0:
            Res = 1.0
    return ll
