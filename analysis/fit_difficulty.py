"""
Does TRACE still earn its state once trial difficulty is in the model?

The objection this answers
--------------------------
In Tejeda et al.'s task, images carry eight levels of phase noise, and
difficulty drives behaviour hard: as noise rises from 0 to 170 the AI's
accuracy falls from 0.935 to 0.156 and the follow rate from 0.902 to 0.472.
None of the four models in fit_human_data.py knows about difficulty, so a
reviewer can reasonably ask whether TRACE's advantage is really its
two-dimensional state or just extra flexibility soaking up difficulty-driven
variance.

Two facts bear on it. First, noise level is randomised with respect to trial
position (r = -0.0003 with trial number, and AI correctness r = 0.0081), so
difficulty cannot manufacture a trend that a learning model would read as
learning. Second -- and this is what the script tests -- difficulty can be put
in the models directly and the comparison rerun.

Each model gains two terms, with z the standardised noise level of the trial:

    d'(t) -> d'(t) + kappa_z * z(t)
    c(t)  -> c(t)  + c_z * z(t)

so a static model can track difficulty trial by trial without any state at
all. If TRACE's margin survives, the state is doing the work. If a
difficulty-aware static model wins, we need to know that before submitting,
not after.

Usage
-----
    python fit_difficulty.py trace_trials_sequential.csv
    python fit_difficulty.py trace_trials_sequential.csv --conflict-only
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trace.model import PARAM_NAMES, BOUNDS, default_params
import fit_human_data as fhd

_EPS = 1e-12
Z_BOUNDS = [(-3.0, 3.0), (-3.0, 3.0)]        # kappa_z, c_z


def pack_with_z(seqs):
    """As fit_human_data.pack, plus the standardised difficulty covariate."""
    pids = sorted(seqs)
    T = max(len(seqs[p]['followed']) for p in pids)
    n = len(pids)
    AIC = np.zeros((n, T), bool)
    Y = np.zeros((n, T), np.int8)
    Z = np.zeros((n, T))
    M = np.zeros((n, T), bool)
    for i, p in enumerate(pids):
        s = seqs[p]
        L = len(s['followed'])
        AIC[i, :L] = s['ai_correct']
        Y[i, :L] = s['followed']
        M[i, :L] = True
        Z[i, :L] = np.asarray(s['z'], float)
    mu, sd = Z[M].mean(), Z[M].std()
    Z = np.where(M, (Z - mu) / (sd if sd else 1.0), 0.0)
    return pids, AIC, Y, Z, M


# ----------------------------------------------------------------- readouts

def pf_static_z(v, AIC, Y, Z, M):
    dp0, c0, kz, cz = (float(x) for x in v)
    dp = dp0 + kz * Z
    c = c0 + cz * Z
    z = np.where(AIC, 0.5 * dp - c, -0.5 * dp - c)
    return np.clip(ndtr(z), _EPS, 1 - _EPS)


def pf_onedim_z(v, AIC, Y, Z, M):
    R0, a, kap, cc, kz, cz = (float(x) for x in v)
    n, T = AIC.shape
    R = np.full(n, R0)
    pf = np.empty((n, T))
    for t in range(T):
        dp = kap * R + kz * Z[:, t]
        c = cc + cz * Z[:, t]
        a_t = AIC[:, t]
        pf[:, t] = ndtr(np.where(a_t, 0.5 * dp - c, -0.5 * dp - c))
        f_t = (Y[:, t] == 1)
        ok = (a_t & f_t) | (~a_t & ~f_t)
        dR = np.where(ok, a * (1.0 - R), -a * R)
        R = np.clip(R + np.where(M[:, t], dR, 0.0), 0.0, 1.0)
    return np.clip(pf, _EPS, 1 - _EPS)


def pf_trace_z(pars, kz, cz, AIC, Y, Z, M, eps=1.0):
    p = dict(default_params()); p.update(pars)
    n, T = AIC.shape
    F = np.full(n, float(p['F0']))
    Res = np.full(n, float(p['Res0']))
    eA = eps * p['a_A']; eB = eps * p['a_B']; eBb = eps * p['b_B']
    eC = eps * p['a_C']
    eD_F = eps * p['gamma_D'] * p['a_A']
    eD_R = eps * p['delta_D'] * p['a_C']
    kap, eta, cc = p['kappa'], p['eta'], p['c_ctx']

    pf = np.empty((n, T))
    for t in range(T):
        dp = kap * (F + Res) + kz * Z[:, t]
        c = -eta * (F - Res) + cc + cz * Z[:, t]
        a_t = AIC[:, t]
        pf[:, t] = ndtr(np.where(a_t, 0.5 * dp - c, -0.5 * dp - c))
        f_t = (Y[:, t] == 1)
        dF = np.where(a_t & f_t,  eA * (1.0 - F),
             np.where(a_t & ~f_t, -eB * F,
             np.where(~a_t & f_t, -eD_F * F, 0.0)))
        dR = np.where(a_t & ~f_t,  eBb * (1.0 - Res),
             np.where(~a_t & f_t, -eD_R * Res,
             np.where(~a_t & ~f_t, eC * (1.0 - Res), 0.0)))
        m = M[:, t]
        F = np.clip(F + np.where(m, dF, 0.0), 0.0, 1.0)
        Res = np.clip(Res + np.where(m, dR, 0.0), 0.0, 1.0)
    return np.clip(pf, _EPS, 1 - _EPS)


MODELS = {
    'D0 static + diff':      dict(k=4),
    'D1 one-dim + diff':     dict(k=6),
    'D2 TRACE gD=1 + diff':  dict(k=12),
    'D3 TRACE full + diff':  dict(k=13),
}


def _free(model):
    if model.startswith('D3'):
        return list(PARAM_NAMES)
    if model.startswith('D2'):
        return [k for k in PARAM_NAMES if k != 'gamma_D']
    return None


def bounds_for(model):
    if model.startswith('D0'):
        return [(0.0, 4.0), (-2.0, 2.0)] + Z_BOUNDS
    if model.startswith('D1'):
        return [(0.0, 1.0), (0.0, 0.2), (0.0, 4.0), (-1.5, 1.5)] + Z_BOUNDS
    return [BOUNDS[k] for k in _free(model)] + Z_BOUNDS


def pf_of(model, v, AIC, Y, Z, M):
    if model.startswith('D0'):
        return pf_static_z(v, AIC, Y, Z, M)
    if model.startswith('D1'):
        return pf_onedim_z(v, AIC, Y, Z, M)
    names = _free(model)
    pars = dict(zip(names, v[:len(names)]))
    if model.startswith('D2'):
        pars['gamma_D'] = 1.0
    kz, cz = float(v[len(names)]), float(v[len(names) + 1])
    return pf_trace_z(pars, kz, cz, AIC, Y, Z, M)


def fit(model, AIC, Y, Z, M, n_starts=6, seed=0):
    bnds = bounds_for(model)

    def nll(v):
        pf = pf_of(model, v, AIC, Y, Z, M)
        lp = np.where(Y == 1, np.log(pf), np.log1p(-pf))
        return -float(np.sum(lp * M))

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
    if best is None:
        raise RuntimeError(f"{model}: every start failed")
    return best.x, -float(best.fun)


def score(model, theta, AIC, Y, Z, M):
    pf = pf_of(model, theta, AIC, Y, Z, M)
    lp = np.where(Y == 1, np.log(pf), np.log1p(-pf))
    n = int(np.sum(M))
    acc = float(np.sum(((pf >= 0.5).astype(np.int8) == Y) & M) / n)
    return -float(np.sum(lp * M)) / n, acc, n


def kfold(AIC, Y, Z, M, k=5, n_starts=6, seed=0):
    n = AIC.shape[0]
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    folds = np.array_split(order, k)
    rows = {m: {'ll': [], 'acc': []} for m in MODELS}
    for f, held in enumerate(folds):
        tr = np.setdiff1d(order, held)
        for m in MODELS:
            th, _ = fit(m, AIC[tr], Y[tr], Z[tr], M[tr],
                        n_starts=n_starts, seed=seed + f)
            ll, acc, _ = score(m, th, AIC[held], Y[held], Z[held], M[held])
            rows[m]['ll'].append(ll)
            rows[m]['acc'].append(acc)
        print(f"    fold {f + 1}/{k} done", flush=True)
    return rows


def report(AIC, Y, Z, M, k=5, n_starts=6, seed=0):
    n_tot = int(np.sum(M))
    print("\n" + "=" * 74)
    print("DIFFICULTY-AWARE MODELS: POOLED FIT")
    print("=" * 74)
    print(f"  trials {n_tot:,}  participants {AIC.shape[0]}")
    print(f"\n  {'model':24s} {'k':>3s} {'logL':>12s} {'AIC':>11s} {'BIC':>11s}")
    fits = {}
    for m in MODELS:
        th, ll = fit(m, AIC, Y, Z, M, n_starts=n_starts, seed=seed)
        kk = MODELS[m]['k']
        fits[m] = dict(theta=th, logL=ll, k=kk, AIC=-2 * ll + 2 * kk,
                       BIC=-2 * ll + kk * math.log(n_tot))
        print(f"  {m:24s} {kk:3d} {ll:12.1f} {fits[m]['AIC']:11.1f} "
              f"{fits[m]['BIC']:11.1f}")
    print(f"\n  best AIC: {min(fits, key=lambda m: fits[m]['AIC'])}"
          f"   best BIC: {min(fits, key=lambda m: fits[m]['BIC'])}")
    print(f"  TRACE's state over a difficulty-aware static model: "
          f"{fits['D0 static + diff']['AIC'] - fits['D3 TRACE full + diff']['AIC']:+.1f} AIC")
    print(f"  free gamma_D, with difficulty in the model:         "
          f"{fits['D2 TRACE gD=1 + diff']['AIC'] - fits['D3 TRACE full + diff']['AIC']:+.1f} AIC")

    print("\n" + "=" * 74)
    print(f"DIFFICULTY-AWARE MODELS: HELD-OUT PREDICTION ({k}-fold)")
    print("=" * 74)
    rows = kfold(AIC, Y, Z, M, k=k, n_starts=n_starts, seed=seed)
    print(f"\n  {'model':24s} {'log-loss':>10s} {'(sd)':>8s} {'accuracy':>10s}")
    for m, r in rows.items():
        print(f"  {m:24s} {np.mean(r['ll']):10.4f} {np.std(r['ll']):8.4f} "
              f"{np.mean(r['acc']):10.3f}")
    best = min(rows, key=lambda m: np.mean(rows[m]['ll']))
    print(f"\n  best held-out: {best}")
    return fits, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--conflict-only', action='store_true')
    ap.add_argument('--difficulty-col', default='noise_level')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--starts', type=int, default=6)
    a = ap.parse_args()

    header, recs = fhd._read_table(a.path)
    if a.difficulty_col not in header:
        raise SystemExit(f"no column {a.difficulty_col!r} in {a.path}")
    cols = fhd.detect_columns(header)
    seqs = fhd.build_sequences(recs, cols, conflict_only=a.conflict_only)

    # attach the difficulty covariate, in the same per-participant order
    want = {}
    for r in recs:
        pid = str(r.get(cols['participant']))
        if a.conflict_only and cols.get('conflict'):
            if fhd._truthy(r.get(cols['conflict'])) is not True:
                continue
        try:
            tr = float(r.get(cols['trial']))
        except (TypeError, ValueError):
            tr = len(want.get(pid, []))
        want.setdefault(pid, []).append((tr, float(r.get(a.difficulty_col))))
    for pid, s in seqs.items():
        vals = [v for _, v in sorted(want[pid])]
        if len(vals) != len(s['followed']):
            raise SystemExit(f"difficulty rows ({len(vals)}) do not match "
                             f"trials ({len(s['followed'])}) for {pid}")
        s['z'] = vals

    _, A, Y, Z, M = pack_with_z(seqs)
    report(A, Y, Z, M, k=a.folds, n_starts=a.starts)


if __name__ == '__main__':
    main()
