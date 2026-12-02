"""
Fit TRACE to trial-level human data and compare it against cheaper accounts,
using the evaluation protocol the published comparators use.

Why this file exists
--------------------
Every published computational model of reliance or trust in this space is
evaluated the same way: fit to human trial-level data, then show the model
predicts held-out behaviour better than something simpler.

    Li, Lu & Yin (AAAI 2023)      245 x 20 trials, out-of-sample prediction
                                  against 5 baselines, 5-fold CV
    Lu et al. (HCOMP 2024)        prediction against baselines on real data
    Guo & Yang (IJSR 2021)        REUSED a 39 x 100 dataset, per-participant
                                  RMSE against 2 prior models, leave-one-out
    Soh et al. (trust transfer)   NLL + MAE, leave-one-participant-out and
                                  leave-one-task-out
    Tejeda et al. (CB&B 2022)     latent policies vs directly observed ones,
                                  10-fold CV out-of-sample prediction

None of them reports parameter recovery or identifiability. This script
produces what they report.

What it needs from the data
---------------------------
Per trial, for each participant, two bits:

    ai_correct   did the AI's recommendation match ground truth?
    followed     did the person's response match the AI's recommendation?

Those two give the four TRACE trial types (A/B/C/D). Everything else is
optional. A graded confidence column, if present, is carried through for the
graded observation model (not fitted here -- see NOTE at the bottom).

Models compared
---------------
    M0  static SDT      fixed d' and c, no learning                   (k=2)
    M1  one-dimensional  single reliance state, delta rule            (k=4)
    M2  TRACE, gamma_D=1 two-dimensional, symmetric updating         (k=10)
    M3  TRACE, full      two-dimensional, asymmetric updating        (k=11)

Usage
-----
    python fit_human_data.py --inspect data.csv       columns and shapes only
    python fit_human_data.py data.csv                 full run
    python fit_human_data.py data.csv --map participant=worker_id,ai=cnn_label
    python fit_human_data.py --selftest               validate on simulated data
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr                 # vectorised standard normal CDF

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trace.model import (PARAM_NAMES, BOUNDS, default_params, loglik_fast,
                         simulate)

_EPS = 1e-12
RULE = 'delta'


# ====================================================================== loading

SCHEMA_HINTS = {
    'participant': ['participant', 'subject', 'worker', 'pid', 'subj',
                    'user', 'uid', 'respondent'],
    'trial':       ['trial', 'trialnum', 'trial_index', 'order', 'sequence',
                    'item_order', 'round'],
    'human':       ['human_label', 'human_pred', 'response', 'final_label',
                    'final_response', 'choice', 'answer', 'human_choice',
                    'participant_label', 'final'],
    # pre-advice judgment, present in sequential designs. With it, reliance can
    # be scored on the conflict subset -- the definition RAIR and RSR use.
    'human_initial': ['initial_label', 'initial_response', 'pre_label',
                      'pre_advice', 'independent_label', 'first_response',
                      'initial', 'own_label', 'unaided'],
    'ai':          ['ai_label', 'ai_pred', 'model_label', 'model_pred',
                    'advice', 'recommendation', 'cnn_label', 'ai_advice',
                    'suggestion', 'ai'],
    'truth':       ['truth', 'ground_truth', 'true_label', 'correct_label',
                    'target', 'gt', 'label'],
    'confidence':  ['confidence', 'conf', 'certainty', 'final_confidence'],
    'ai_on':       ['ai_on', 'assisted', 'has_ai', 'advice_shown', 'condition',
                    'block_type', 'with_ai'],
    # pre-computed alternatives: if these exist the derivation is skipped
    'ai_correct':  ['ai_correct', 'model_correct', 'advice_correct'],
    'followed':    ['followed', 'follow', 'relied', 'accepted', 'agreed'],
    'conflict':    ['conflict', 'disagree', 'disagreement', 'differed'],
}


def _read_table(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.xlsx', '.xls'):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        rows = ws.iter_rows(values_only=True)
        header = [str(c).strip() if c is not None else '' for c in next(rows)]
        return header, [dict(zip(header, r)) for r in rows]
    if ext == '.json':
        import json
        with open(path) as fh:
            obj = json.load(fh)
        recs = obj if isinstance(obj, list) else obj[list(obj)[0]]
        return (list(recs[0]) if recs else []), recs
    import csv
    delim = '\t' if ext in ('.tsv', '.tab') else ','
    with open(path, newline='', encoding='utf-8-sig') as fh:
        rdr = csv.DictReader(fh, delimiter=delim)
        recs = list(rdr)
        return list(rdr.fieldnames or []), recs


def detect_columns(header: list[str], override: dict | None = None) -> dict:
    """Map our roles onto this file's column names: exact hit, then substring."""
    override = override or {}
    low = {h.lower().strip(): h for h in header if h}
    found: dict[str, str | None] = {}
    for role, hints in SCHEMA_HINTS.items():
        if role in override:
            found[role] = override[role]
            continue
        hit = None
        for h in hints:
            if h in low:
                hit = low[h]
                break
        if hit is None:
            for h in hints:
                for col_low, col in low.items():
                    if h in col_low:
                        hit = col
                        break
                if hit:
                    break
        found[role] = hit
    return found


def _truthy(x):
    if x is None or x == '':
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    s = str(x).strip().lower()
    if s in ('1', 'true', 't', 'yes', 'y', 'correct', 'ai', 'assisted', 'on'):
        return True
    if s in ('0', 'false', 'f', 'no', 'n', 'incorrect', 'wrong', 'off',
             'unassisted', 'none'):
        return False
    try:
        return bool(float(s))
    except ValueError:
        return None


def build_sequences(recs, cols, drop_ai_off=True, verbose=True,
                    conflict_only=False):
    """-> {participant: {'ai_correct': bool[], 'followed': int[], 'conf': ...}}

    conflict_only restricts to trials where the person's pre-advice judgment
    disagreed with the AI, and defines `followed` as switching to the AI. That
    is how RAIR and RSR are defined in the reliance literature, so it is the
    construction that matches TRACE's readout; it needs a pre-advice label
    column and discards the agreement trials, on which reliance is undefined.
    """
    pid_c = cols.get('participant')
    if pid_c is None:
        raise SystemExit("No participant column. Pass --map participant=<col>.")
    if conflict_only and not (cols.get('conflict') or
                              (cols.get('human_initial') and cols.get('ai'))):
        raise SystemExit("--conflict-only needs either a conflict flag column "
                         "or a pre-advice label column alongside the AI label; "
                         "pass --map conflict=<col> or human_initial=<col>.")

    direct = cols.get('ai_correct') and cols.get('followed')
    if not direct and not all([cols.get('human'), cols.get('ai'),
                               cols.get('truth')]):
        raise SystemExit(
            "Cannot derive the two required bits. Need either\n"
            "  (a) ai_correct and followed columns, or\n"
            "  (b) human-label, ai-label and ground-truth columns.\n"
            f"Detected: {cols}\nUse --map to name them.")

    by_pid: dict[str, dict[str, list]] = {}
    n_skipped = 0
    for r in recs:
        pid = r.get(pid_c)
        if pid is None or pid == '':
            n_skipped += 1
            continue
        if cols.get('ai_on') and drop_ai_off and _truthy(r.get(cols['ai_on'])) is False:
            continue

        norm = lambda x: str(x).strip().lower()

        # The conflict filter applies whether the two bits are pre-computed in
        # the file or derived here.
        if conflict_only:
            if cols.get('conflict'):
                conf = _truthy(r.get(cols['conflict']))
            else:
                h0, a0 = r.get(cols['human_initial']), r.get(cols['ai'])
                conf = (None if h0 in (None, '') or a0 in (None, '')
                        else norm(h0) != norm(a0))
            if conf is None:
                n_skipped += 1
                continue
            if not conf:                   # agreement: reliance undefined
                continue

        if direct:
            aic = _truthy(r.get(cols['ai_correct']))
            fol = _truthy(r.get(cols['followed']))
        else:
            h, a, g = (r.get(cols['human']), r.get(cols['ai']),
                       r.get(cols['truth']))
            if h in (None, '') or a in (None, '') or g in (None, ''):
                n_skipped += 1
                continue
            aic, fol = norm(a) == norm(g), norm(h) == norm(a)

        if aic is None or fol is None:
            n_skipped += 1
            continue

        d = by_pid.setdefault(str(pid), {'ai_correct': [], 'followed': [],
                                         'conf': [], 'order': []})
        d['ai_correct'].append(bool(aic))
        d['followed'].append(int(bool(fol)))
        if cols.get('confidence'):
            d['conf'].append(r.get(cols['confidence']))
        if cols.get('trial'):
            try:
                d['order'].append(float(r.get(cols['trial'])))
            except (TypeError, ValueError):
                d['order'].append(float(len(d['order'])))

    out = {}
    for pid, d in by_pid.items():
        idx = (np.argsort(d['order']) if len(d['order']) == len(d['followed'])
               else np.arange(len(d['followed'])))
        out[pid] = {'ai_correct': np.asarray(d['ai_correct'], bool)[idx],
                    'followed':   np.asarray(d['followed'], int)[idx],
                    'conf': ([d['conf'][i] for i in idx] if d['conf'] else None)}

    if verbose:
        lens = [len(v['followed']) for v in out.values()]
        print(f"  participants      {len(out)}")
        print(f"  trials/participant median {int(np.median(lens))} "
              f"(min {min(lens)}, max {max(lens)})")
        print(f"  trials total      {sum(lens)}")
        if n_skipped:
            print(f"  rows skipped      {n_skipped} (missing fields)")
    return out


def pack(seqs):
    """Ragged sequences -> (pids, AIC, Y, M) matrices, n_participants x T."""
    pids = sorted(seqs)
    T = max(len(seqs[p]['followed']) for p in pids)
    n = len(pids)
    AIC = np.zeros((n, T), bool)
    Y = np.zeros((n, T), np.int8)
    M = np.zeros((n, T), bool)
    for i, p in enumerate(pids):
        s = seqs[p]
        L = len(s['followed'])
        AIC[i, :L] = s['ai_correct']
        Y[i, :L] = s['followed']
        M[i, :L] = True
    return pids, AIC, Y, M


def trial_type_counts(AIC, Y, M):
    a, f = AIC & M, (Y == 1) & M
    c = {'A': int(np.sum(a & f)), 'B': int(np.sum(a & ~f & M)),
         'C': int(np.sum(~AIC & ~f & M)), 'D': int(np.sum(~AIC & f & M))}
    c['median_D_per_participant'] = float(np.median(np.sum(~AIC & f & M, axis=1)))
    return c


# ============================================== follow probabilities (vectorised)
#
# Each model returns pf, an n_participants x T matrix of P(follow = 1).
# The trajectory always runs over every observed trial; masking decides only
# which trials contribute to an objective or a score.

def pf_trace(pars: dict, AIC, Y, M, eps=1.0):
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
        dp = kap * (F + Res)
        c = -eta * (F - Res) + cc
        a_t = AIC[:, t]
        z = np.where(a_t, 0.5 * dp - c, -0.5 * dp - c)
        pf[:, t] = ndtr(z)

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


def pf_static(v, AIC, Y, M):
    hit, fa = ndtr(0.5 * v[0] - v[1]), ndtr(-0.5 * v[0] - v[1])
    return np.clip(np.where(AIC, hit, fa), _EPS, 1 - _EPS)


def pf_onedim(v, AIC, Y, M):
    R0, a, kap, cc = (float(x) for x in v)
    n, T = AIC.shape
    R = np.full(n, R0)
    pf = np.empty((n, T))
    for t in range(T):
        dp = kap * R
        a_t = AIC[:, t]
        pf[:, t] = ndtr(np.where(a_t, 0.5 * dp - cc, -0.5 * dp - cc))
        f_t = (Y[:, t] == 1)
        ok = (a_t & f_t) | (~a_t & ~f_t)                  # appropriate response
        dR = np.where(ok, a * (1.0 - R), -a * R)
        R = np.clip(R + np.where(M[:, t], dR, 0.0), 0.0, 1.0)
    return np.clip(pf, _EPS, 1 - _EPS)


MODELS = {
    'M0 static SDT':   dict(k=2,  bounds=[(0.0, 4.0), (-2.0, 2.0)]),
    'M1 one-dim':      dict(k=4,  bounds=[(0.0, 1.0), (0.0, 0.2),
                                          (0.0, 4.0), (-1.5, 1.5)]),
    'M2 TRACE, gD=1':  dict(k=10, bounds=None),
    'M3 TRACE full':   dict(k=11, bounds=None),
}


def _free_names(model):
    if model.startswith('M3'):
        return list(PARAM_NAMES)
    return [k for k in PARAM_NAMES if k != 'gamma_D']


def bounds_for(model):
    if model.startswith('M2') or model.startswith('M3'):
        return [BOUNDS[k] for k in _free_names(model)]
    return MODELS[model]['bounds']


def pf_of(model, theta, AIC, Y, M):
    if model.startswith('M2') or model.startswith('M3'):
        pars = dict(zip(_free_names(model), theta))
        if model.startswith('M2'):
            pars['gamma_D'] = 1.0
        return pf_trace(pars, AIC, Y, M)
    if model.startswith('M0'):
        return pf_static(theta, AIC, Y, M)
    return pf_onedim(theta, AIC, Y, M)


def logp_from_pf(pf, Y):
    return np.where(Y == 1, np.log(pf), np.log1p(-pf))


# ============================================================ fitting / scoring

def fit_model(model, AIC, Y, M, n_starts=6, seed=0):
    bnds = bounds_for(model)

    def nll(v):
        lp = logp_from_pf(pf_of(model, v, AIC, Y, M), Y)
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


def score(model, theta, AIC, Y, M):
    """-> (log-loss per trial, accuracy, n_trials)."""
    pf = pf_of(model, theta, AIC, Y, M)
    lp = logp_from_pf(pf, Y)
    n = int(np.sum(M))
    acc = float(np.sum(((pf >= 0.5).astype(np.int8) == Y) & M) / n)
    return -float(np.sum(lp * M)) / n, acc, n


def trajectory_rmse(model, theta, AIC, Y, M, nbins=12):
    """Observed vs predicted follow rate over trial bins (Li, Lu & Yin's metric)."""
    pf = pf_of(model, theta, AIC, Y, M)
    T = AIC.shape[1]
    b = np.minimum(np.arange(T) * nbins // T, nbins - 1)
    o, p = [], []
    for j in range(nbins):
        sel = M[:, b == j]
        if not sel.any():
            continue
        o.append(float(Y[:, b == j][sel].mean()))
        p.append(float(pf[:, b == j][sel].mean()))
    return float(np.sqrt(np.mean((np.array(o) - np.array(p)) ** 2)))


def kfold_participants(AIC, Y, M, k=5, n_starts=6, seed=0, models=None):
    """Held-out prediction across participants -- the headline evaluation."""
    models = models or list(MODELS)
    n = AIC.shape[0]
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    folds = np.array_split(order, k)
    rows = {m: {'ll': [], 'acc': []} for m in models}
    for f, held in enumerate(folds):
        tr = np.setdiff1d(order, held)
        for m in models:
            theta, _ = fit_model(m, AIC[tr], Y[tr], M[tr],
                                 n_starts=n_starts, seed=seed + f)
            ll, acc, _ = score(m, theta, AIC[held], Y[held], M[held])
            rows[m]['ll'].append(ll)
            rows[m]['acc'].append(acc)
        print(f"    fold {f + 1}/{k} done", flush=True)
    return rows


# ====================================================================== reports

def report(seqs, k=5, n_starts=6, seed=0):
    pids, AIC, Y, M = pack(seqs)

    print("\n" + "=" * 74)
    print("TRIAL TYPES")
    print("=" * 74)
    tc = trial_type_counts(AIC, Y, M)
    tot = sum(tc[x] for x in 'ABCD')
    for x, nm in [('A', 'followed, AI right'), ('B', 'resisted, AI right'),
                  ('C', 'resisted, AI wrong'), ('D', 'followed, AI wrong')]:
        print(f"  Type {x}  {tc[x]:7d}  ({tc[x] / tot:5.1%})  {nm}")
    print(f"  median Type D per participant: {tc['median_D_per_participant']:.0f}"
          "   (the only event identifying gamma_D)")

    print("\n" + "=" * 74)
    print("POOLED FIT (all participants, in-sample)")
    print("=" * 74)
    n_tot = int(np.sum(M))
    print(f"  {'model':18s} {'k':>3s} {'logL':>12s} {'AIC':>10s} {'BIC':>10s}"
          f" {'traj RMSE':>10s}")
    fits = {}
    for m in MODELS:
        theta, ll = fit_model(m, AIC, Y, M, n_starts=n_starts, seed=seed)
        kk = MODELS[m]['k']
        aic, bic = -2 * ll + 2 * kk, -2 * ll + kk * math.log(n_tot)
        rmse = trajectory_rmse(m, theta, AIC, Y, M)
        fits[m] = dict(theta=theta, logL=ll, AIC=aic, BIC=bic, rmse=rmse)
        print(f"  {m:18s} {kk:3d} {ll:12.1f} {aic:10.1f} {bic:10.1f} {rmse:10.4f}")
    print(f"  best AIC: {min(fits, key=lambda m: fits[m]['AIC'])}"
          f"   best BIC: {min(fits, key=lambda m: fits[m]['BIC'])}")

    th3 = fits['M3 TRACE full']['theta']
    print("\n  M3 parameter estimates:")
    print("   ", "  ".join(f"{nm}={v:.3f}" for nm, v in
                           zip(_free_names('M3 TRACE full'), th3)))

    print("\n" + "=" * 74)
    print(f"HELD-OUT PREDICTION ({k}-fold over participants)")
    print("=" * 74)
    rows = kfold_participants(AIC, Y, M, k=k, n_starts=n_starts, seed=seed)
    print(f"\n  {'model':18s} {'log-loss':>10s} {'(sd)':>8s} {'accuracy':>10s}"
          f" {'(sd)':>8s}")
    base = None
    for m, r in rows.items():
        ll = float(np.mean(r['ll']))
        if m.startswith('M0'):
            base = ll
        print(f"  {m:18s} {ll:10.4f} {np.std(r['ll']):8.4f} "
              f"{np.mean(r['acc']):10.3f} {np.std(r['acc']):8.3f}")
    best = min(rows, key=lambda m: np.mean(rows[m]['ll']))
    print(f"\n  best held-out log-loss: {best}")
    if base is not None:
        print(f"  improvement over the static baseline: "
              f"{base - np.mean(rows[best]['ll']):+.4f} nats/trial")
    return fits, rows


# ===================================================================== self-test

def _selftest(seed=0, n_part=75, T=192, k=5, n_starts=6):
    print("SELF-TEST: simulated data, "
          f"{n_part} participants x {T} trials")
    print("(shaped like the Tejeda et al. 2022 sequential study)\n")
    rng = np.random.default_rng(seed)
    seqs = {}
    for i in range(n_part):
        p = dict(default_params())
        p['F0'] = float(rng.uniform(0.35, 0.75))
        p['Res0'] = float(rng.uniform(0.15, 0.50))
        p['gamma_D'] = float(rng.uniform(1.2, 4.0))
        acc = float(rng.choice([0.60, 0.72, 0.84]))        # three classifiers
        ai_correct = rng.random(T) < acc
        r = simulate(p, ai_correct, rule=RULE,
                     rng=np.random.default_rng(1000 + i))
        seqs[f"p{i:03d}"] = {'ai_correct': ai_correct,
                             'followed': np.asarray(r['choices'], int),
                             'conf': None}

    # the vectorised likelihood must agree with the scalar one in trace_model
    s = seqs['p000']
    _, A1, Y1, M1 = pack({'x': s})
    pf = pf_trace(default_params(), A1, Y1, M1)
    a = float(np.sum(logp_from_pf(pf, Y1) * M1))
    v = np.array([default_params()[kk] for kk in PARAM_NAMES])
    b = loglik_fast(v, s['followed'], s['ai_correct'], rule=RULE)
    print(f"  pf_trace vs loglik_fast: {a:.10f} vs {b:.10f} "
          f"(diff {abs(a - b):.2e})")
    assert abs(a - b) < 1e-8, "vectorised and scalar likelihoods disagree"

    report(seqs, k=k, n_starts=n_starts, seed=seed)
    print("\nSelf-test complete: the pipeline runs end to end.")


# ========================================================================= main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path', nargs='?', help='csv/tsv/xlsx/json of trial-level data')
    ap.add_argument('--inspect', action='store_true',
                    help='report detected columns and shapes, fit nothing')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--map', default='', help='role=column pairs, comma separated')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--starts', type=int, default=6)
    ap.add_argument('--keep-ai-off', action='store_true',
                    help='keep trials where AI advice was not shown')
    ap.add_argument('--conflict-only', action='store_true',
                    help='score reliance only on trials where the pre-advice '
                         'judgment disagreed with the AI (the RAIR/RSR '
                         'definition); needs a pre-advice label column')
    a = ap.parse_args()

    if a.selftest:
        _selftest()
        return
    if not a.path:
        ap.error('give a data file, or --selftest')

    override = {}
    for pair in filter(None, a.map.split(',')):
        role, _, col = pair.partition('=')
        override[role.strip()] = col.strip()

    header, recs = _read_table(a.path)
    print(f"file     {a.path}")
    print(f"rows     {len(recs)}")
    print(f"columns  {header}\n")
    cols = detect_columns(header, override)
    print("detected mapping (override with --map role=column):")
    for role in SCHEMA_HINTS:
        print(f"  {role:12s} -> {cols.get(role)}")
    print()

    seqs = build_sequences(recs, cols, drop_ai_off=not a.keep_ai_off,
                           conflict_only=a.conflict_only)
    if a.inspect:
        _, AIC, Y, M = pack(seqs)
        tc = trial_type_counts(AIC, Y, M)
        print("\ntrial types:", {x: tc[x] for x in 'ABCD'})
        print("median Type D per participant:",
              tc['median_D_per_participant'])
        return
    report(seqs, k=a.folds, n_starts=a.starts)


# NOTE on confidence.
# A graded confidence column is read and carried on each participant's record
# but is not yet fitted. Using it means replacing the Bernoulli observation
# model with an ordered-probit readout on the same (d', c) pair: the thresholds
# become free parameters and each trial carries more than one bit. That is the
# change our own analysis says gamma_D needs, and it is the next step once the
# column layout of the real file is known.

if __name__ == '__main__':
    main()
