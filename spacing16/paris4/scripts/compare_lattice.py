"""Paired comparison, PHercParis4 flow lattice spacing 16 (L16) against 32 (L32). usage: compare_lattice.py held_L32_s1 held_L32_s2 held_L16_s1 held_L16_s2 (json).
Resamples collections / fibres, not points. Same method as compare.py; the interval was named in PLAN_lattice.md before the fits."""
import json, sys
import numpy as np
D = {n: next(iter(json.load(open(f)).values())) for n, f in zip(('L32_s1', 'L32_s2', 'L16_s1', 'L16_s2'), sys.argv[1:5])}
rng = np.random.default_rng(0); K = sorted(D['L32_s1']['per']); assert all(sorted(d['per']) == K for d in D.values())
N = np.array([len(D['L32_s1']['per'][k]) for k in K], float); f = lambda n, t: np.array([sum(abs(x) < t for x in D[n]['per'][k]) for k in K], float)
for t in (.1, .15, .2, .25, .3, .4, .5): print('t', t, {n: round(float(f(n, t).sum() / N.sum()), 4) for n in D})
for m in ('f025_median', 'step025', 'fibre_off', 'fibre_f025', 'med_abs'): print(m, {n: round(D[n][m], 4) for n in D})
ix = rng.integers(0, len(K), (20000, len(K)))
def show(lab, d, M, jx): s = d[jx].sum(1) / M[jx].sum(1); print(lab, 'diff %.4f' % (d.sum() / M.sum()), 'bootstrap 95%% [%.4f, %.4f]' % tuple(np.percentile(s, [2.5, 97.5])), 'groups up/down', int((d > 0).sum()), int((d < 0).sum()))
g = {n: f(n, .25) for n in D}
for s in '12': show(f'f025 L16_s{s} - L32_s{s}', g['L16_s' + s] - g['L32_s' + s], N, ix)
show('f025 seed mean L16 - L32', (g['L16_s1'] + g['L16_s2'] - g['L32_s1'] - g['L32_s2']) / 2, N, ix)
for a in ('L16', 'L32'): show(f'f025 seeds {a}_s2 - {a}_s1', g[a + '_s2'] - g[a + '_s1'], N, ix)
F = sorted(D['L32_s1']['fibres']); M = np.array([D['L32_s1']['fibres'][k][1] for k in F], float); o = {n: np.array([D[n]['fibres'][k][0] for k in F], float) for n in D}; jx = rng.integers(0, len(F), (10000, len(F)))
for s in '12': show(f'fibre off L16_s{s} - L32_s{s}', o['L16_s' + s] - o['L32_s' + s], M, jx)
show('fibre off seed mean L16 - L32', (o['L16_s1'] + o['L16_s2'] - o['L32_s1'] - o['L32_s2']) / 2, M, jx)
