"""Density-matched control for wsm_lines_check.py band numbers: shift every profile by a random integer offset
(uniform in [-10, 10] voxels, i.e. about +-dr/2, edges padded) so ridge density stays but alignment with the traced
point is lost; recompute ridge_at_line and nearest-ridge snap f025 for WSM band and m7 (thr64 prom16 w8).
usage: snap_control.py samples.npz m7profiles.npz out.json"""
import sys, json
import numpy as np
S = np.load(sys.argv[1]); M = np.load(sys.argv[2])
offs = np.arange(-30, 31, dtype=float)
def ridges(prof, thr, prom, W):
    s = prof.copy(); s[:, 1:-1] = 0.25 * prof[:, :-2] + 0.5 * prof[:, 1:-1] + 0.25 * prof[:, 2:]
    n, m = s.shape
    pad = np.pad(s, ((0, 0), (W, W)), mode='edge')
    win = np.lib.stride_tricks.sliding_window_view(pad, W + 1, axis=1)
    lm = win[:, :m].min(-1); rm = win[:, W:W + m].min(-1)
    pk = np.zeros_like(s, bool); pk[:, 1:-1] = (s[:, 1:-1] >= s[:, :-2]) & (s[:, 1:-1] > s[:, 2:])
    return pk & (s >= thr) & (s - np.maximum(lm, rm) >= prom)
def nearest(mask, t):
    d = np.where(mask, np.abs(offs[None] - t[:, None]), np.inf); j = d.argmin(1)
    return offs[j], np.isfinite(d[np.arange(len(j)), j])
def shift(prof, k):
    n, m = prof.shape; P = np.pad(prof, ((0, 0), (10, 10)), mode='edge'); out = np.empty_like(prof)
    for s in range(-10, 11):
        sel = k == s
        out[sel] = P[sel, 10 + s:10 + s + m]
    return out
idx = S['idx']; v = S['valid']; dr = float(S['dr']); r = S['res'].astype(float)
pos = {int(t): i for i, t in enumerate(M['idx'])}
p7 = M['prof'][[pos[int(t)] for t in idx]].astype(float)
pw = S['band'].astype(float)
rv = r[v]; orig = np.abs(rv) <= 0.25; tol = 0.25 * dr
out = {'points': int(v.sum()), 'fit_f025': float(orig.mean())}
rng = np.random.default_rng(1)
for name, prof in (('wsm_band', pw[v]), ('m7', p7[v])):
    for tag, P in (('aligned', prof), ('shifted', shift(prof, rng.integers(-10, 11, len(prof))))):
        mk = ridges(P, 64, 16, 8)
        o0, h0 = nearest(mk, np.zeros(len(rv))); at_line = h0 & (np.abs(o0) <= tol)
        o_s, hs = nearest(mk, -rv * dr); snapped = np.where(hs, np.abs(o_s) <= tol, orig)
        out[f'{name}_{tag}'] = {'ridges_per_profile': float(mk.sum(1).mean()), 'ridge_at_line': float(at_line.mean()),
                                'snap_f025': float(snapped.mean()), 'recovered_of_failing': float(snapped[~orig].mean()),
                                'broken_of_passing': float((~snapped[orig]).mean())}
json.dump(out, open(sys.argv[3], 'w'), indent=1); print(json.dumps(out, indent=1))
