#!/usr/bin/env python3
"""Fibre anchor off-rates of finished kit held passes: the kit's equal-fibre rate (mean of per-fibre rates) next to
pooled point counts. Args: LABEL=scores_trim.json ... ; per-fibre compare for pairs given as A-B after '--'."""
import json, sys
args = sys.argv[1:]; cut = args.index('--') if '--' in args else len(args)
S = {a.split('=', 1)[0]: json.load(open(a.split('=', 1)[1])) for a in args[:cut]}
for n, s in S.items():
    for k, lab in (('anchors_train', 'train'), ('anchors_held', 'held')):
        f = s[k]['fibers'].values()
        print(f"{n} {lab}: off {sum(x['off'] for x in f)} of {sum(x['evaluated'] for x in f)} points, "
              f"{len(f)} fibres, equal-fibre rate {s[k]['equal_fiber_off_rate']:.4f}")
for p in args[cut + 1:]:
    a, b = p.split('-')
    for k, lab in (('anchors_train', 'train'), ('anchors_held', 'held')):
        A, B = S[a][k]['fibers'], S[b][k]['fibers']; assert set(A) == set(B)
        d = [A[f]['off'] / max(1, A[f]['evaluated']) - B[f]['off'] / max(1, B[f]['evaluated']) for f in A]
        print(f"{a} against {b}, {lab}: worse on {sum(v > 0 for v in d)} fibres, better on {sum(v < 0 for v in d)}, equal on {sum(v == 0 for v in d)}")
