"""Paired comparison of the PHercParis4 arms. usage: compare.py held_B_s1.json held_B_s2.json held_S_s1.json held_S_s2.json. Resamples collections / fibres, not points.
Everything below the first table was chosen after the scores were seen (post hoc)."""
import json, sys
import numpy as np
D = {}
for f in sys.argv[1:]: D.update(json.load(open(f)))
rng = np.random.default_rng(0)
K = sorted(D['B_s1']['per'])
f = lambda n, t: np.array([sum(abs(x) < t for x in D[n]['per'][k]) for k in K], float); N = np.array([len(D['B_s1']['per'][k]) for k in K], float)
for t in (.1, .15, .2, .25, .3, .4, .5):
    print('t', t, {n: round(float(f(n, t).sum() / N.sum()), 4) for n in D})
ix = rng.integers(0, len(K), (20000, len(K)))
for a, b in (('S_s1', 'B_s1'), ('S_s2', 'B_s2'), ('B_s2', 'B_s1'), ('S_s2', 'S_s1')):
    d = f(a, .25) - f(b, .25); s = d[ix].sum(1) / N[ix].sum(1); print(a, '-', b, 'f025 diff %.4f' % (d.sum() / N.sum()), 'points', int(d.sum()), 'bootstrap 95%% [%.4f, %.4f] P(<0) %.3f' % (*np.percentile(s, [2.5, 97.5]), (s < 0).mean()), 'collections up/down', int((d > 0).sum()), int((d < 0).sum()), 'worst', sorted(zip(d.astype(int).tolist(), K))[:5], 'best', sorted(zip(d.astype(int).tolist(), K))[-4:])
d = (f('S_s1', .25) + f('S_s2', .25) - f('B_s1', .25) - f('B_s2', .25)) / 2; s = d[ix].sum(1) / N[ix].sum(1)
print('seed mean diff %.4f' % (d.sum() / N.sum()), 'bootstrap 95%% [%.4f, %.4f] P(<0) %.3f' % (*np.percentile(s, [2.5, 97.5]), (s < 0).mean()))
for n in D: v = np.concatenate([D[n]['per'][k] for k in K]); print(n, 'signed residual mean %.4f median %.4f std(clipped .5) %.4f' % (v.mean(), np.median(v), np.clip(v, -.5, .5).std()))
A = {n: np.concatenate([D[n]['per'][k] for k in K]) for n in D}
print('residual correlation B1-B2 %.3f S1-S2 %.3f B1-S1 %.3f' % tuple(np.corrcoef(np.clip(A[a], -1, 1), np.clip(A[b], -1, 1))[0, 1] for a, b in (('B_s1', 'B_s2'), ('S_s1', 'S_s2'), ('B_s1', 'S_s1'))))
F = sorted(D['B_s1']['fibres']); o = lambda n: np.array([D[n]['fibres'][k][0] for k in F], float); M = np.array([D['B_s1']['fibres'][k][1] for k in F], float); jx = rng.integers(0, len(F), (10000, len(F)))
for a, b in (('S_s1', 'B_s1'), ('S_s2', 'B_s2')):
    d = o(a) - o(b); s = d[jx].sum(1) / M[jx].sum(1); print(a, '-', b, 'fibre off diff %.4f' % (d.sum() / M.sum()), 'bootstrap 95%% [%.4f, %.4f]' % tuple(np.percentile(s, [2.5, 97.5])))
