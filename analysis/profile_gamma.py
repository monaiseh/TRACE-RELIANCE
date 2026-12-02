"""
Where does gamma_D actually want to sit, and how certain is that?

The pooled fit put gamma_D at 0.200, its lower bound, which says only that the
data wants it lower -- not how much lower, and not whether 1.0 is excluded.
This computes the profile likelihood: gamma_D is fixed at each point on a grid
and every other parameter refitted, which gives the curve of best achievable
log-likelihood against gamma_D and a 95% interval from the usual 1.92 drop in
log-likelihood (half of the chi-square(1) 95% point).

P1 claims gamma_D > 1. If the interval excludes 1, the data contradicts P1
rather than merely failing to support it.

Usage
-----
    python profile_gamma.py trace_trials_sequential.csv [--conflict-only]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trace.model import PARAM_NAMES, BOUNDS
import fit_human_data as fhd

GRID = [0.001, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0, 6.0]
FREE = [k for k in PARAM_NAMES if k != 'gamma_D']


def fit_at(g, AIC, Y, M, n_starts=3, seed=0):
    bnds = [BOUNDS[k] for k in FREE]

    def nll(v):
        pars = dict(zip(FREE, v))
        pars['gamma_D'] = g
        pf = fhd.pf_trace(pars, AIC, Y, M)
        return -float(np.sum(fhd.logp_from_pf(pf, Y) * M))

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in bnds])
        try:
            r = minimize(nll, x0, method='L-BFGS-B', bounds=bnds,
                         options={'maxiter': 400})
        except Exception:
            continue
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    return -float(best.fun), best.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--conflict-only', action='store_true')
    ap.add_argument('--starts', type=int, default=3)
    a = ap.parse_args()

    header, recs = fhd._read_table(a.path)
    cols = fhd.detect_columns(header)
    seqs = fhd.build_sequences(recs, cols, conflict_only=a.conflict_only)
    _, AIC, Y, M = fhd.pack(seqs)
    print(f"  trials {int(np.sum(M)):,}  participants {AIC.shape[0]}\n")

    print(f"  {'gamma_D':>9s} {'logL':>12s} {'drop':>8s}")
    out = []
    for g in GRID:
        ll, th = fit_at(g, AIC, Y, M, n_starts=a.starts)
        out.append((g, ll, th))
        print(f"  {g:9.3f} {ll:12.2f}", flush=True)

    lls = np.array([o[1] for o in out])
    best_i = int(np.argmax(lls))
    best_g, best_ll = out[best_i][0], lls[best_i]
    print(f"\n  profile maximum at gamma_D = {best_g}  (logL {best_ll:.2f})")
    print(f"  {'gamma_D':>9s} {'logL':>12s} {'drop':>8s}  in 95% interval")
    inside = []
    for g, ll, _ in out:
        d = best_ll - ll
        ok = d <= 1.92
        inside.append(ok)
        print(f"  {g:9.3f} {ll:12.2f} {d:8.2f}  {'yes' if ok else 'no'}")

    gs = [g for (g, _, _), ok in zip(out, inside) if ok]
    if gs:
        print(f"\n  95% profile interval spans the grid points "
              f"[{min(gs)}, {max(gs)}]")
    ll_at_1 = dict((g, ll) for g, ll, _ in out).get(1.0)
    if ll_at_1 is not None:
        d1 = best_ll - ll_at_1
        print(f"  log-likelihood drop at gamma_D = 1 (P1's boundary): {d1:.2f}")
        print("  " + ("gamma_D = 1 is EXCLUDED at 95%: the data contradicts P1"
                      if d1 > 1.92 else
                      "gamma_D = 1 is NOT excluded: the data is silent on P1"))

    th = out[best_i][2]
    print("\n  parameters at the profile maximum:")
    print("   ", "  ".join(f"{k}={v:.3f}" for k, v in zip(FREE, th)))


if __name__ == '__main__':
    main()
