"""
Parameter recovery for TRACE from OBSERVED CHOICE SEQUENCES.

The reviewer's objection: the manuscript recovered gamma_D and epsilon from
synthetic F(t) and Res(t), which are latent and never observed. What a study
records is whether the participant followed or resisted on each trial. So the
identifiability question is whether the parameters can be recovered from noisy
binary choices, which is a far harder problem than inverting the equations that
defined the latent states in the first place.

This script answers that question. It also tests the epsilon identifiability
claim directly, and it reports which parameters do NOT recover, because a
recovery study that only reports successes is not a recovery study.

Run: python trace_recovery.py
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trace.model import (PARAM_NAMES, BOUNDS, default_params, simulate,
                         loglik, loglik_fast, follow_probs, _update)

RULE = 'delta'


def gen_params(rng) -> dict:
    """Draw a generating parameter set from the interior of the bounds."""
    p = dict(
        F0=rng.uniform(0.25, 0.75), Res0=rng.uniform(0.15, 0.65),
        a_A=rng.uniform(0.04, 0.14), a_B=rng.uniform(0.04, 0.16),
        b_B=rng.uniform(0.04, 0.16), a_C=rng.uniform(0.04, 0.14),
        gamma_D=rng.uniform(1.2, 4.0), delta_D=rng.uniform(0.2, 1.2),
        kappa=rng.uniform(0.8, 2.4), eta=rng.uniform(0.4, 1.6),
        c_ctx=rng.uniform(-0.5, 0.5))
    return p


def fit(choices, ai_correct, free, fixed, n_starts=8, seed=0, rule=RULE):
    """MLE from binary choices by multi-start L-BFGS-B."""
    rng = np.random.default_rng(seed)
    bnds = [BOUNDS[k] for k in free]
    best = None
    for _ in range(n_starts):
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in bnds])
        try:
            r = minimize(lambda v: -loglik_fast(v, choices, ai_correct, 1.0,
                                                free, fixed, rule),
                         x0, method='L-BFGS-B', bounds=bnds)
        except Exception:
            continue
        if r.success or np.isfinite(r.fun):
            if best is None or r.fun < best.fun:
                best = r
    return best


def recovery_study(T, n_sims=40, free=None, seed=0):
    free = free if free is not None else list(PARAM_NAMES)
    rng = np.random.default_rng(seed)
    true_vals = {k: [] for k in free}
    est_vals = {k: [] for k in free}

    for i in range(n_sims):
        p = gen_params(rng)
        ai = (rng.random(T) < 0.7).astype(int)
        data = simulate(p, ai, rng=rng, rule=RULE)
        fixed = {k: p[k] for k in PARAM_NAMES if k not in free}
        r = fit(data['choices'], ai, free, fixed, seed=i, rule=RULE)
        if r is None:
            continue
        for k, v in zip(free, r.x):
            true_vals[k].append(p[k])
            est_vals[k].append(float(v))

    out = {}
    for k in free:
        t = np.array(true_vals[k]); e = np.array(est_vals[k])
        if len(t) < 3:
            out[k] = (float('nan'), float('nan'), len(t))
            continue
        rho = float(np.corrcoef(t, e)[0, 1]) if t.std() > 0 else float('nan')
        rmse = float(np.sqrt(np.mean((t - e) ** 2)))
        out[k] = (rho, rmse, len(t))
    return out


def epsilon_check():
    """Show that epsilon is not separately identifiable from the learning rates.

    Every update is scaled by epsilon, so (epsilon, rates) and
    (c*epsilon, rates/c) imply the same trajectory and the same likelihood.
    """
    rng = np.random.default_rng(7)
    T = 400
    ai = (rng.random(T) < 0.7).astype(int)
    p = default_params(); p.update(a_A=0.08, a_B=0.10, b_B=0.12, a_C=0.09)
    data = simulate(p, ai, rng=np.random.default_rng(3), rule=RULE)

    print('  epsilon   scaled rates          log-likelihood')
    base = None
    for eps in (0.25, 0.5, 1.0, 2.0, 4.0):
        q = dict(p)
        for k in ('a_A', 'a_B', 'b_B', 'a_C'):
            q[k] = p[k] / eps
        v = np.array([q[k] for k in PARAM_NAMES])
        ll = loglik_fast(v, data['choices'], ai, eps, PARAM_NAMES, None, RULE)
        if base is None:
            base = ll
        print(f'  {eps:>7.2f}   a_A={q["a_A"]:.4f} ...      {ll:>14.6f}'
              f'   (diff {ll - base:+.2e})')
    print('\n  Identical to numerical precision: epsilon is not separately')
    print('  identifiable. It is estimable only against fixed learning rates,')
    print('  or as a between-group contrast (experts vs lay).')


def main():
    np.seterr(all='ignore')

    print('=' * 72)
    print('PARAMETER RECOVERY FROM BINARY CHOICE SEQUENCES')
    print('=' * 72)

    print('\n--- A. all 11 parameters free ---')
    print(f'{"param":>9} {"corr(true,est)":>16} {"RMSE":>9}   T')
    for T in (200, 500, 1000):
        res = recovery_study(T, n_sims=30, seed=11)
        print(f'  T = {T}')
        for k in PARAM_NAMES:
            rho, rmse, n = res[k]
            flag = '' if (rho == rho and rho >= 0.5) else '   <- poor'
            print(f'{k:>9} {rho:>16.3f} {rmse:>9.3f}   n={n}{flag}')

    print('\n--- B. SDT mapping and context fixed by design (kappa, eta, c_ctx) ---')
    free = ['F0', 'Res0', 'a_A', 'a_B', 'b_B', 'a_C', 'gamma_D', 'delta_D']
    print(f'{"param":>9} {"corr(true,est)":>16} {"RMSE":>9}   T')
    for T in (200, 500, 1000):
        res = recovery_study(T, n_sims=30, free=free, seed=23)
        print(f'  T = {T}')
        for k in free:
            rho, rmse, n = res[k]
            flag = '' if (rho == rho and rho >= 0.5) else '   <- poor'
            print(f'{k:>9} {rho:>16.3f} {rmse:>9.3f}   n={n}{flag}')

    print('\n--- C. epsilon identifiability ---')
    epsilon_check()


if __name__ == '__main__':
    main()
