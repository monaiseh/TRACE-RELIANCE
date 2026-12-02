"""Do P1, P2 and P4 appear once the model generates its own behaviour?

Each phenomenon is measured twice: in the latent state, which the update
equations govern directly, and in the realised choice sequence, which is all an
experiment records. The trial types are outputs of the simulation rather than
inputs to it, so nothing about the trajectory is supplied in advance.
"""
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trace.model import default_params, simulate, rair_rsr, follow_probs

RULE = 'delta'
P = default_params(); P.update(a_A=.08, a_B=.10, b_B=.12, a_C=.09)


def run_many(ai_builder, n=400, p=None, seed0=0):
    p = p or P
    F, R, follow, rair, rsr = [], [], [], [], []
    for s in range(n):
        rng = np.random.default_rng(seed0 + s)
        ai = ai_builder(rng)
        d = simulate(p, ai, rng=rng, rule=RULE)
        F.append(d['F'][-1]); R.append(d['Res'][-1])
        follow.append(d['choices'].mean())
        a, b = rair_rsr(d)
        rair.append(a); rsr.append(b)
    f = lambda x: (np.nanmean(x), np.nanstd(x))
    return dict(F=f(F), Res=f(R), follow=f(follow), rair=f(rair), rsr=f(rsr))


# ---------------------------------------------------------------- P2 anchoring
def front_loaded_errors(T=200, acc=0.7):
    """All AI errors in the first half; same overall accuracy."""
    def b(rng):
        n_err = int(T * (1 - acc))
        ai = np.ones(T, int)
        ai[rng.choice(T // 2, size=min(n_err, T // 2), replace=False)] = 0
        return ai
    return b


def back_loaded_errors(T=200, acc=0.7):
    def b(rng):
        n_err = int(T * (1 - acc))
        ai = np.ones(T, int)
        idx = rng.choice(T // 2, size=min(n_err, T // 2), replace=False) + T // 2
        ai[idx] = 0
        return ai
    return b


def uniform_errors(T=200, acc=0.7):
    def b(rng):
        return (rng.random(T) < acc).astype(int)
    return b


print('=' * 74)
print('P2 --- ANCHORING PRIMACY: does early experience dominate the endpoint?')
print('=' * 74)
print('Same overall AI accuracy (0.70), errors placed early vs late.\n')
print(f'{"condition":<18}{"final F":>16}{"final Res":>16}{"follow rate":>16}')
for name, b in [('errors early', front_loaded_errors()),
                ('errors late', back_loaded_errors()),
                ('errors uniform', uniform_errors())]:
    r = run_many(b)
    print(f'{name:<18}{r["F"][0]:>8.3f}+-{r["F"][1]:<6.3f}'
          f'{r["Res"][0]:>8.3f}+-{r["Res"][1]:<6.3f}'
          f'{r["follow"][0]:>8.3f}+-{r["follow"][1]:<6.3f}')

# ---------------------------------------------------------------- P1 asymmetry
print()
print('=' * 74)
print('P1 --- ASYMMETRIC UPDATING: is gamma_D visible in behaviour?')
print('=' * 74)
print('Section 4 claims P1 is "structural rather than parameter-dependent".')
print('If so, varying gamma_D must move observable behaviour.\n')
print(f'{"gamma_D":>9}{"final F":>16}{"follow rate":>16}{"RAIR":>12}{"RSR":>12}')
base = None
for g in (1.0, 1.5, 2.5, 4.0, 6.0):
    p = dict(P); p['gamma_D'] = g
    r = run_many(uniform_errors(), n=400, p=p, seed0=5000)
    if base is None:
        base = r['follow'][0]
    print(f'{g:>9.1f}{r["F"][0]:>8.3f}+-{r["F"][1]:<6.3f}'
          f'{r["follow"][0]:>8.3f}+-{r["follow"][1]:<6.3f}'
          f'{r["rair"][0]:>12.3f}{r["rsr"][0]:>12.3f}')
print(f'\n  follow-rate swing across a 6x range of gamma_D: '
      f'{abs(r["follow"][0]-base):.3f}')
print(f'  between-participant SD of the follow rate: ~{r["follow"][1]:.3f}')

# ------------------------------------------------------------------ P4 transfer
print()
print('=' * 74)
print('P4 --- CROSS-CONTEXT TRANSFER')
print('=' * 74)
print('R_0(k+1) = lambda*R_final(k) + (1-lambda)*P_domain(k+1) is a weighted')
print('average, so carry-over holds by construction for any lambda in (0,1].')
print('The testable content is whether the transferred prior leaves a trace in')
print('the SECOND context\'s behaviour after it has had time to relearn.\n')
print(f'{"lambda":>7}{"ctx2 start F":>15}{"ctx2 follow (first 40)":>24}'
      f'{"ctx2 follow (last 40)":>24}')
for lam in (0.0, 0.5, 1.0):
    firsts, lasts, starts = [], [], []
    for s in range(400):
        rng = np.random.default_rng(9000 + s)
        ai1 = (rng.random(200) < 0.9).astype(int)       # benign first context
        d1 = simulate(P, ai1, rng=rng, rule=RULE)
        p2 = dict(P)
        p2['F0'] = lam * d1['F'][-1] + (1 - lam) * P['F0']
        p2['Res0'] = lam * d1['Res'][-1] + (1 - lam) * P['Res0']
        starts.append(p2['F0'])
        ai2 = (rng.random(200) < 0.5).astype(int)       # hostile second context
        d2 = simulate(p2, ai2, rng=rng, rule=RULE)
        firsts.append(d2['choices'][:40].mean())
        lasts.append(d2['choices'][-40:].mean())
    print(f'{lam:>7.1f}{np.mean(starts):>15.3f}{np.mean(firsts):>24.3f}'
          f'{np.mean(lasts):>24.3f}')
