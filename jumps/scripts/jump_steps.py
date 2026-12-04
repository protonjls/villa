#!/usr/bin/env python3
"""Are the extra 'jumps' of a finer-lattice PHerc0332 fit sheet switches or threshold crossings?

    python jump_steps.py OUT A B      (OUT holds points_A.npz and points_B.npz from diag_slices.py, same lines/points)

For each neighbouring pair of scored line points (as diag_slices counts jumps: |dW| > 0.5), compares the step dW of
fit A and fit B on the SAME pair. Prints the |dW| distribution of each fit's jumps, A's |dW| at B-only jump pairs, the
residual |res| on both sides, and how many pairs are 'switches' (|dW| > 0.75) vs 'near-threshold' (0.5 < |dW| <= 0.75)."""
import sys
import numpy as np
out, na, nb = sys.argv[1:4]
A = dict(np.load(f'{out}/points_{na}.npz')); B = dict(np.load(f'{out}/points_{nb}.npz'))
for k in ('line', 'z', 'y', 'x'):
    assert np.array_equal(A[k], B[k]), k
sc = A['scored'] & B['scored']
pairs = []  # (i0, i1) neighbouring points scored in both fits
for li in np.unique(A['line']):
    idx = np.flatnonzero((A['line'] == li) & sc)
    pairs.append(np.stack([idx[:-1], idx[1:]], 1))
P = np.concatenate(pairs)
dA = A['W'][P[:, 1]] - A['W'][P[:, 0]]; dB = B['W'][P[:, 1]] - B['W'][P[:, 0]]
jA = np.abs(dA) > 0.5; jB = np.abs(dB) > 0.5
print(f'pairs scored in both: {len(P)}; jumps {na} {jA.sum()} | {nb} {jB.sum()} | both {np.sum(jA & jB)} | {nb} only {np.sum(jB & ~jA)} | {na} only {np.sum(jA & ~jB)}')
def q(v):
    v = np.abs(v); return f'n {len(v)}  median {np.median(v):.2f}  p10 {np.percentile(v, 10):.2f}  p90 {np.percentile(v, 90):.2f}  >0.75 {np.mean(v > 0.75):.0%}  >0.9 {np.mean(v > 0.9):.0%}'
print(f'|dW| at {na} jumps: ' + q(dA[jA]))
print(f'|dW| at {nb} jumps: ' + q(dB[jB]))
print(f'|dW| of {nb} at {nb}-only jump pairs: ' + q(dB[jB & ~jA]))
print(f'|dW| of {na} at {nb}-only jump pairs: ' + q(dA[jB & ~jA]))
print(f'|dW| of {na} at {na}-only jump pairs: ' + q(dA[jA & ~jB]))
print(f'|dW| of {nb} at {na}-only jump pairs: ' + q(dB[jA & ~jB]))
print(f'|dW| at all pairs: {na} median {np.median(np.abs(dA)):.3f} p99 {np.percentile(np.abs(dA), 99):.2f} | {nb} median {np.median(np.abs(dB)):.3f} p99 {np.percentile(np.abs(dB), 99):.2f}')
for t in (0.4, 0.5, 0.6, 0.75, 0.9):
    print(f'  pairs with |dW| > {t}: {na} {np.sum(np.abs(dA) > t)}  {nb} {np.sum(np.abs(dB) > t)}')
# residual on both sides of B-only jumps: pass = |res| < 0.25 (f025 criterion)
m = jB & ~jA
for nm, M in ((na, A), (nb, B)):
    r0 = np.abs(M['res'][P[m, 0]]); r1 = np.abs(M['res'][P[m, 1]])
    both = np.mean((r0 < 0.25) & (r1 < 0.25)); none = np.mean((r0 >= 0.25) & (r1 >= 0.25))
    print(f'{nb}-only jump pairs, {nm} residual: both sides pass {both:.0%}, one side {1 - both - none:.0%}, neither {none:.0%}')
# same-sign check: does B's step continue A's slope (same sign, larger) or reverse it
same = np.sign(dA[m]) == np.sign(dB[m])
print(f'{nb}-only jumps where {na} steps the same way: {same.mean():.0%}; ratio |dW_{nb}|/|dW_{na}| median {np.median(np.abs(dB[m]) / np.maximum(np.abs(dA[m]), 1e-6)):.2f}')
