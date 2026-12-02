"""
Turn the Tejeda et al. (2022) sequential-paradigm file into TRACE's inputs.

Structure of the source file (confirmed against the data, not assumed):
each image is shown TWICE to the same participant, as two consecutive
task_numbers sharing one image_id --

    model_on = 0   the unaided judgment, with its own confidence
    model_on = 1   the judgment after the AI's advice, with its own confidence

so total_images = 384 is 192 images x 2 stages. Feedback is given after the
advice stage, which is what makes trial-by-trial updating possible at all.

Output: one row per image per participant, in presentation order, with

    ai_correct  model_prediction == image_category
    followed    final label == model_prediction
    conflict    initial label != model_prediction  (reliance is only defined
                here: on agreement trials "following" cannot be distinguished
                from simply holding one's own view)

Usage
-----
    python prep_tejeda.py <source.csv> [-o trace_trials.csv]
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

KEEP = ['participant_id', 'worker_id', 'experiment_type', 'task_number',
        'model_performance_level', 'model_level_int', 'model_architecture',
        'image_id', 'image_category', 'noise_level',
        'model_prediction', 'model_correct', 'model_on',
        'participant_classification', 'correct', 'confidence',
        'classification_time', 'experiment_feedback']


def load(path):
    df = pd.read_csv(path, usecols=lambda c: c in KEEP, low_memory=False)
    for c in ('model_on', 'model_correct', 'correct', 'experiment_feedback'):
        if c in df and df[c].dtype == object:
            df[c] = df[c].map({'t': True, 'f': False, 'true': True,
                               'false': False, '1': True, '0': False,
                               1: True, 0: False}).astype('boolean')
        elif c in df:
            df[c] = df[c].astype(bool)
    return df


def audit(df):
    print("=" * 74)
    print("SOURCE FILE")
    print("=" * 74)
    print(f"  rows                  {len(df):,}")
    print(f"  participants          {df.participant_id.nunique()}")
    print(f"  experiment_type       {sorted(df.experiment_type.unique())}")
    print(f"  model_on split        {dict(df.model_on.value_counts())}")
    print(f"  performance levels    {dict(df.model_performance_level.value_counts())}")
    print(f"  noise levels          {sorted(df.noise_level.unique())}")
    print(f"  confidence values     {sorted(df.confidence.dropna().unique())}")

    per = df.groupby('participant_id').size()
    print(f"  rows per participant  median {int(per.median())} "
          f"(min {per.min()}, max {per.max()})")

    # pairing integrity: every (participant, image) should have exactly one
    # unaided row and one advice row
    g = df.groupby(['participant_id', 'image_id']).model_on.agg(
        n='size', n_on='sum')
    ok = ((g.n == 2) & (g.n_on == 1)).sum()
    print(f"  (participant, image) pairs    {len(g):,}")
    print(f"    complete pre+post pairs     {ok:,} ({ok / len(g):.1%})")
    bad = g[(g.n != 2) | (g.n_on != 1)]
    if len(bad):
        print(f"    malformed                   {len(bad):,}  "
              f"shapes {dict(bad.groupby(['n', 'n_on']).size())}")
    return bad


def build(df):
    pre = df[~df.model_on.astype(bool)].copy()
    post = df[df.model_on.astype(bool)].copy()

    key = ['participant_id', 'image_id']
    pre = pre.sort_values(key + ['task_number']).drop_duplicates(key)
    post = post.sort_values(key + ['task_number']).drop_duplicates(key)

    m = post.merge(
        pre[key + ['participant_classification', 'confidence', 'correct',
                   'task_number']],
        on=key, suffixes=('', '_pre'), how='inner', validate='one_to_one')

    norm = lambda s: s.astype(str).str.strip().str.lower()
    m['ai_correct'] = norm(m.model_prediction) == norm(m.image_category)
    m['followed'] = (norm(m.participant_classification) ==
                     norm(m.model_prediction)).astype(int)
    m['conflict'] = (norm(m.participant_classification_pre) !=
                     norm(m.model_prediction))
    m['switched'] = (norm(m.participant_classification) !=
                     norm(m.participant_classification_pre))

    # presentation order: the unaided stage's task_number orders the images
    m = m.sort_values(['participant_id', 'task_number_pre'])
    m['trial'] = m.groupby('participant_id').cumcount() + 1

    out = m[['participant_id', 'trial', 'task_number', 'task_number_pre',
             'image_id', 'image_category', 'noise_level',
             'model_performance_level', 'model_level_int',
             'model_prediction', 'ai_correct',
             'participant_classification_pre', 'confidence_pre', 'correct_pre',
             'participant_classification', 'confidence', 'correct',
             'followed', 'conflict', 'switched']].reset_index(drop=True)
    out.columns = ['participant_id', 'trial', 'task_number_post',
                   'task_number_pre', 'image_id', 'truth', 'noise_level',
                   'ai_level', 'ai_level_int', 'ai_label', 'ai_correct',
                   'initial_label', 'confidence_initial', 'initial_correct',
                   'final_label', 'confidence_final', 'final_correct',
                   'followed', 'conflict', 'switched']
    return out


def types(sub, label):
    a, f = sub.ai_correct.to_numpy(bool), sub.followed.to_numpy() == 1
    n = len(sub)
    c = {'A': int((a & f).sum()), 'B': int((a & ~f).sum()),
         'C': int((~a & ~f).sum()), 'D': int((~a & f).sum())}
    perD = sub.assign(_d=(~a & f)).groupby('participant_id')._d.sum()
    print(f"\n  {label}  ({n:,} trials, "
          f"{sub.participant_id.nunique()} participants, "
          f"median {int(sub.groupby('participant_id').size().median())}/participant)")
    for x, nm in [('A', 'followed, AI right'), ('B', 'resisted, AI right'),
                  ('C', 'resisted, AI wrong'), ('D', 'followed, AI wrong')]:
        print(f"    Type {x}  {c[x]:7,d}  ({c[x] / n:5.1%})  {nm}")
    print(f"    Type D per participant: median {int(perD.median())}, "
          f"min {int(perD.min())}, max {int(perD.max())}")
    rair = c['A'] / (c['A'] + c['B']) if (c['A'] + c['B']) else float('nan')
    rsr = c['C'] / (c['C'] + c['D']) if (c['C'] + c['D']) else float('nan')
    print(f"    follow rate {(c['A'] + c['D']) / n:.3f} | "
          f"RAIR {rair:.3f} | RSR {rsr:.3f}")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('-o', '--out', default='trace_trials_sequential.csv')
    a = ap.parse_args()

    df = load(a.path)
    audit(df)
    out = build(df)

    print("\n" + "=" * 74)
    print("DERIVED TRIALS")
    print("=" * 74)
    print(f"  paired trials         {len(out):,}")
    print(f"  participants          {out.participant_id.nunique()}")
    print(f"  trials/participant    median "
          f"{int(out.groupby('participant_id').size().median())} "
          f"(min {out.groupby('participant_id').size().min()}, "
          f"max {out.groupby('participant_id').size().max()})")
    print(f"  AI accuracy overall   {out.ai_correct.mean():.3f}")
    print("  AI accuracy by level  " +
          ", ".join(f"{k}: {v:.3f}" for k, v in
                    out.groupby('ai_level').ai_correct.mean().items()))
    print(f"  unaided accuracy      {out.initial_correct.mean():.3f}")
    print(f"  final accuracy        {out.final_correct.mean():.3f}")
    print(f"  conflict trials       {out.conflict.sum():,} "
          f"({out.conflict.mean():.1%} of trials)")
    print(f"  switched after advice {out.switched.mean():.1%}")

    types(out, 'ALL advice trials')
    types(out[out.conflict], 'CONFLICT trials only (the RAIR/RSR definition)')

    out.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}  ({len(out):,} rows)")
    print("\nthen:")
    print(f"  python3 fit_human_data.py {a.out} \\")
    print("      --map participant=participant_id,human=final_label,"
          "ai=ai_label,truth=truth,human_initial=initial_label,"
          "confidence=confidence_final")


if __name__ == '__main__':
    sys.exit(main())
