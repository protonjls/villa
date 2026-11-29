#!/usr/bin/env python3
"""Before/after map of the PHerc0332 slice-line residuals: lines as published ('none') vs lines moved by the
CT-fitted translation ('t_ct'), smooth residual (running median over WIN revolutions per line) at the traced x/y,
plus a per-30-degree-sector table (f025 and median residual) about the line-cloud centre.
    tools/b/py.sh tools/b/map_translate.py DIAG_POINTS_NPZ GT_SHIFT_NPZ(with ok_*) OUT_PNG OUT_TXT [WIN]"""
import sys
import numpy as np
from scipy.ndimage import median_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = np.load(sys.argv[1]); g = np.load(sys.argv[2]); WIN = float(sys.argv[5]) if len(sys.argv) > 5 else 0.04
L, rev, x, y = d['line'], d['rev'], d['x'], d['y']
assert len(g['ok_none']) == len(x) and (g['ok_none'] == d['scored']).all(), 'gt_shift none mask must equal the diag scored mask'
assert np.abs(g['res_none'] - d['res'][d['scored']]).max() == 0
out = open(sys.argv[4], 'w')
def log(s): print(s); out.write(s + '\n')
V = {}
for vn in ('none', 't_ct'):
    ok = g[f'ok_{vn}'].astype(bool); res = np.full(len(x), np.nan); res[ok] = g[f'res_{vn}']
    S = np.full(len(x), np.nan)
    for li in np.unique(L):
        m = (L == li) & ok
        drev = np.median(np.abs(np.diff(rev[m]))); w = max(3, int(round(WIN / drev)) | 1)
        S[m] = median_filter(res[m], size=w, mode='nearest')
    V[vn] = (ok, res, S)
okb = V['none'][0] & V['t_ct'][0]
cx, cy = x[okb].mean(), y[okb].mean(); ang = np.degrees(np.arctan2(y - cy, x - cx)) % 360
log(f'points scored: none {V["none"][0].sum()}, t_ct {V["t_ct"][0].sum()}, both {okb.sum()}')
for vn in V:
    ok, res, S = V[vn]
    log(f'{vn:5s}: f025 {np.mean(np.abs(res[ok]) < 0.25):.4f}  smooth-residual |S|>0.25 fraction {np.mean(np.abs(S[ok]) > 0.25):.3f}  std(S) {np.std(S[ok]):.3f}')
log(f'per 30-degree sector about the line-cloud centre ({cx:.0f}, {cy:.0f}): n, f025 none / t_ct, median residual none / t_ct (windings)')
for a0 in range(0, 360, 30):
    k = okb & (ang >= a0) & (ang < a0 + 30)
    rn, rt = V['none'][1][k], V['t_ct'][1][k]
    log(f'  {a0:3d}-{a0 + 30:3d} n={k.sum():6d}  f025 {np.mean(np.abs(rn) < 0.25):.3f} / {np.mean(np.abs(rt) < 0.25):.3f}'
        f'  med res {np.median(rn):+.2f} / {np.median(rt):+.2f}  (x~{np.median(x[k]):.0f}, y~{np.median(y[k]):.0f})')
fig, axs = plt.subplots(1, 3, figsize=(22, 7.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
for ax, vn, ttl in [(axs[0], 'none', 'lines as published'), (axs[1], 't_ct', 'lines moved by t = (-0.50, -1.86) L2 voxels (fitted to CT only)')]:
    ok, res, S = V[vn]; o = np.argsort(np.abs(np.nan_to_num(S)))
    o = o[ok[o]]
    sc_ = ax.scatter(x[o], y[o], c=np.clip(S[o], -1, 1), cmap='coolwarm', s=0.5, vmin=-1, vmax=1)
    ax.set_aspect('equal'); ax.set_title(f'{ttl}\nsmooth residual (windings), f025 {np.mean(np.abs(res[ok]) < 0.25):.4f}')
    ax.set_xlabel('x (L2 voxels)'); ax.set_ylabel('y (L2 voxels)'); ax.invert_yaxis()
plt.colorbar(sc_, ax=axs[:2], shrink=0.8, label='smooth residual (windings)')
bins = np.arange(0, 361, 15)
for vn, mk in (('none', 'o-'), ('t_ct', 's-')):
    ok, res, S = V[vn]
    f = [np.mean(np.abs(res[ok & (ang >= a) & (ang < b)]) < 0.25) for a, b in zip(bins[:-1], bins[1:])]
    axs[2].plot(bins[:-1] + 7.5, f, mk, label=f'f025 per 15-degree sector, {vn}')
axs[2].set_xlabel('angle about the line-cloud centre (degrees, atan2(y, x))'); axs[2].set_ylim(0, 1); axs[2].legend()
fig.savefig(sys.argv[3], dpi=80)
