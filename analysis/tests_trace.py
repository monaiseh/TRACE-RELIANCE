"""
Checks on the corrected TRACE specification.

Each test corresponds to one claim made about the model, so that the claims are
verifiable rather than asserted. Run: python tests_trace.py
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trace.model import (PARAM_NAMES, _Phi, default_params, follow_probs,
                         loglik, loglik_fast, rair_rsr, simulate, trial_type)
from trace_recovery import gen_params

FAILS = []


def check(name, ok, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ''))
    if not ok:
        FAILS.append(name)


# --------------------------------------------------------------------- tests

def test_phi_matches_scipy():
    xs = np.linspace(-8, 8, 4001)
    worst = max(abs(_Phi(float(x)) - float(norm.cdf(x))) for x in xs)
    check('_Phi agrees with scipy norm.cdf', worst < 1e-12, f'max diff {worst:.2e}')


def test_published_parameterisation_cancels_Res():
    """The defect being repaired: with kappa=eta=1/2 and a single follow
    probability Phi(d'-c), Res drops out of the model identically."""
    worst = 0.0
    for F in np.linspace(0, 1, 41):
        for Res in np.linspace(0, 1, 41):
            for g in (-0.5, 0.0, 0.3, 0.9):
                d_prime = (F + Res) / 2.0
                c = -(F - Res) / 2.0 + g
                worst = max(worst, abs(_Phi(d_prime - c) - _Phi(F - g)))
    check('published d\'/c mapping reduces to Phi(F - c_ctx), erasing Res',
          worst < 1e-12, f'max diff {worst:.2e}')


def test_corrected_decision_depends_on_Res():
    """In the corrected model Res must change behaviour, and specifically must
    lower the false-alarm rate far more than it lowers the hit rate."""
    p = default_params()
    hit_lo, fa_lo = follow_probs(0.5, 0.0, p)
    hit_hi, fa_hi = follow_probs(0.5, 1.0, p)
    check('raising Res lowers the false-alarm rate', fa_hi < fa_lo - 0.2,
          f'{fa_lo:.3f} -> {fa_hi:.3f}')
    check('raising Res barely moves the hit rate', abs(hit_hi - hit_lo) < 0.10,
          f'{hit_lo:.3f} -> {hit_hi:.3f}')
    check('hit rate exceeds false-alarm rate (d\' > 0)', hit_hi > fa_hi)


def test_dprime_is_the_rate_separation():
    """d' = 0 must mean the two rates are equal: no discrimination."""
    p = dict(default_params()); p['kappa'] = 0.0
    hit, fa = follow_probs(0.6, 0.2, p)
    check('kappa = 0 gives hit == fa (no discrimination)', abs(hit - fa) < 1e-12,
          f'{hit:.6f} vs {fa:.6f}')


def test_bias_shifts_both_rates_together():
    p = dict(default_params())
    h0, f0 = follow_probs(0.5, 0.4, p)
    p['c_ctx'] = p['c_ctx'] + 0.5
    h1, f1 = follow_probs(0.5, 0.4, p)
    check('raising c lowers both rates', h1 < h0 and f1 < f0,
          f'hit {h0:.3f}->{h1:.3f}, fa {f0:.3f}->{f1:.3f}')


def test_generation_uses_no_future_information():
    """The model must produce a choice sequence from AI correctness alone."""
    p = default_params()
    rng = np.random.default_rng(4)
    ai = (rng.random(300) < 0.7).astype(int)
    d = simulate(p, ai, rng=np.random.default_rng(9))
    ok = (len(d['choices']) == 300 and set(np.unique(d['choices'])) <= {0, 1}
          and len(d['types']) == 300)
    check('simulate() emits a full choice sequence from s(t) only', ok)
    # trial types must be exactly the (correctness x choice) crossing
    derived = [trial_type(bool(a), bool(y)) for a, y in zip(ai, d['choices'])]
    check('trial types are a function of (correctness, choice)',
          derived == d['types'])


def test_additive_rule_has_absorbing_corner():
    """The fixed-increment rule is unstable under self-generated trajectories."""
    p = default_params(); p.update(a_A=.08, a_B=.10, b_B=.12, a_C=.09)
    rng = np.random.default_rng(1)
    ai = (rng.random(200) < 0.7).astype(int)
    pin = {}
    for rule in ('additive', 'delta'):
        n = sum(1 for s in range(200)
                if (lambda r: r['F'][-1] > .99 and r['Res'][-1] > .99)(
                    simulate(p, ai, rng=np.random.default_rng(s), rule=rule)))
        pin[rule] = n
    check('additive rule drives most runs into the (1,1) corner',
          pin['additive'] > 120, f"{pin['additive']}/200")
    check('delta rule does not', pin['delta'] < 20, f"{pin['delta']}/200")


def test_loglik_implementations_agree():
    rng = np.random.default_rng(0)
    worst = 0.0
    for T in (120, 400, 900):
        ai = (rng.random(T) < 0.7).astype(int)
        for s in range(5):
            p = gen_params(np.random.default_rng(s))
            d = simulate(p, ai, rng=np.random.default_rng(s + 7))
            q = gen_params(np.random.default_rng(s + 40))
            v = np.array([q[k] for k in PARAM_NAMES])
            for rule in ('delta', 'additive'):
                a = loglik(v, d['choices'], ai, 1.0, PARAM_NAMES, None, rule)
                b = loglik_fast(v, d['choices'], ai, 1.0, PARAM_NAMES, None, rule)
                worst = max(worst, abs(a - b))
    check('loglik and loglik_fast agree exactly', worst == 0.0,
          f'max diff {worst:.2e}')


def test_epsilon_not_identifiable():
    """epsilon and the learning rates enter only as products, so rescaling one
    against the other leaves the likelihood unchanged."""
    rng = np.random.default_rng(7)
    ai = (rng.random(400) < 0.7).astype(int)
    p = default_params(); p.update(a_A=.08, a_B=.10, b_B=.12, a_C=.09)
    d = simulate(p, ai, rng=np.random.default_rng(3))
    lls = []
    for eps in (0.25, 0.5, 1.0, 2.0, 4.0):
        q = dict(p)
        for k in ('a_A', 'a_B', 'b_B', 'a_C'):
            q[k] = p[k] / eps
        v = np.array([q[k] for k in PARAM_NAMES])
        lls.append(loglik_fast(v, d['choices'], ai, eps, PARAM_NAMES, None, 'delta'))
    spread = max(lls) - min(lls)
    check('epsilon is not separately identifiable from the learning rates',
          spread < 1e-8, f'log-lik spread over 16x range of epsilon: {spread:.2e}')


def test_gamma_D_is_a_ratio_and_survives_rescaling():
    """gamma_D is a ratio of increments, so unlike epsilon it is not absorbed
    by a common rescaling of the learning rates."""
    rng = np.random.default_rng(11)
    ai = (rng.random(400) < 0.7).astype(int)
    p = default_params(); p.update(a_A=.08, a_B=.10, b_B=.12, a_C=.09)
    d = simulate(p, ai, rng=np.random.default_rng(5))
    base = loglik_fast(np.array([p[k] for k in PARAM_NAMES]),
                       d['choices'], ai, 1.0, PARAM_NAMES, None, 'delta')
    q = dict(p); q['gamma_D'] = p['gamma_D'] * 2.0
    alt = loglik_fast(np.array([q[k] for k in PARAM_NAMES]),
                      d['choices'], ai, 1.0, PARAM_NAMES, None, 'delta')
    check('doubling gamma_D changes the likelihood', abs(alt - base) > 1e-6,
          f'{base:.4f} -> {alt:.4f}')


def test_rair_rsr_recoverable_from_types():
    p = default_params()
    rng = np.random.default_rng(2)
    ai = (rng.random(400) < 0.7).astype(int)
    d = simulate(p, ai, rng=np.random.default_rng(6))
    rair, rsr = rair_rsr(d)
    ok = (np.isnan(rair) or 0 <= rair <= 1) and (np.isnan(rsr) or 0 <= rsr <= 1)
    check('RAIR and RSR fall in [0,1]', ok, f'RAIR {rair:.3f}, RSR {rsr:.3f}')


def main():
    np.seterr(all='ignore')
    print('=' * 70)
    print('TRACE specification checks')
    print('=' * 70)
    for fn in [test_phi_matches_scipy,
               test_published_parameterisation_cancels_Res,
               test_corrected_decision_depends_on_Res,
               test_dprime_is_the_rate_separation,
               test_bias_shifts_both_rates_together,
               test_generation_uses_no_future_information,
               test_additive_rule_has_absorbing_corner,
               test_loglik_implementations_agree,
               test_epsilon_not_identifiable,
               test_gamma_D_is_a_ratio_and_survives_rescaling,
               test_rair_rsr_recoverable_from_types]:
        print(f'\n{fn.__name__}')
        fn()
    print('\n' + '=' * 70)
    print(f'{"ALL CHECKS PASSED" if not FAILS else "FAILURES: " + ", ".join(FAILS)}')


if __name__ == '__main__':
    main()
