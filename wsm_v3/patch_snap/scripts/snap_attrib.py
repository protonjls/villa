#!/usr/bin/env python3
"""Is a PHerc0332 window-fit f025 gain a global offset toward the traced slice lines' convention, or a better fit?
    snap_attrib.py UMBILICUS_JSON GT_SHIFT_NPZ NAME=DIAG_POINTS_NPZ [...]
Per arm (diag_slices.py points npz: per-point res in windings, x/y/z, scored), on the scored points:
  raw          f025 = share |res| < 0.25 (reproduces diag summary)
  ct+/ct-      lines moved by the November (line, 30-degree sector) CT peak offsets (gt_shift.py shift_sector, same
               point order), first-order: res -/+ shift/dr (the sign that raises base f025 is the calibrated one; the
               other is the negated control)
  detrans      res minus the arm's own least-squares radial model const + tx*ux + ty*uy (u = in-slice unit vector
               from the umbilicus), fitted on |res| < 0.5 points, in voxels
Pairs (2nd and later arms vs the 1st): per-line f025 wins, signed mean res difference in voxels and its translation."""
import json, sys
import numpy as np
u = json.load(open(sys.argv[1]))['control_points']
g = np.load(sys.argv[2]); ss_all = g['shift_sector']
uz = np.array([p['z'] for p in u]); o = np.argsort(uz)
ux_ = np.array([p['x'] for p in u])[o]; uy_ = np.array([p['y'] for p in u])[o]; uz = uz[o]
arms = []
for spec in sys.argv[3:]:
    name, path = spec.split('=', 1); d = np.load(path)
    assert d['x'].shape == ss_all.shape, (d['x'].shape, ss_all.shape)
    arms.append((name, d))
def f025(r): return float((np.abs(r) < 0.25).mean())
def radial(d):
    cx = np.interp(d['z'], uz, ux_); cy = np.interp(d['z'], uz, uy_)
    D = np.stack([d['x'] - cx, d['y'] - cy], 1); return D / np.linalg.norm(D, axis=1, keepdims=True)
def model(rv, D, m):
    A = np.stack([np.ones(m.sum()), D[m, 0], D[m, 1]], 1)
    c, *_ = np.linalg.lstsq(A, rv[m], rcond=None)
    return c, np.stack([np.ones(len(rv)), D[:, 0], D[:, 1]], 1) @ c
base_line = None
print('arm            n      raw     ct+     ct-   detrans   model(const,tx,ty vx)')
res_by = {}
for name, d in arms:
    sc = d['scored'] & np.isfinite(d['res']); r = d['res'].astype(float); dr = float(d['dr']); D = radial(d)
    ss = np.where(np.isfinite(ss_all), ss_all, 0.0)
    rp = r - ss / dr; rm = r + ss / dr
    fit_m = sc & (np.abs(r) < 0.5)
    c, mod = model(r * dr, D, fit_m)
    rd = r - mod / dr
    print(f'{name:12s} {sc.sum():6d}  {f025(r[sc]):.4f}  {f025(rp[sc]):.4f}  {f025(rm[sc]):.4f}  {f025(rd[sc]):.4f}   ({c[0]:+.2f}, {c[1]:+.2f}, {c[2]:+.2f})')
    res_by[name] = (r, sc, dr, D, d['line'])
n0 = arms[0][0]; r0, sc0, dr0, D0, l0 = res_by[n0]
for name, _ in arms[1:]:
    r, sc, dr, D, l = res_by[name]; m = sc & sc0
    wins = ties = 0; nl = int(l.max()) + 1
    for i in range(nl):
        k = m & (l == i)
        if not k.any(): continue
        a, b = f025(r[k]), f025(r0[k]); wins += a > b; ties += a == b
    diff = (r * dr - r0 * dr0); k = m & (np.abs(r) < 0.5) & (np.abs(r0) < 0.5)
    c, _ = model(diff, D, k)
    print(f'{name} vs {n0}: lines better {wins}/{nl} (ties {ties}); mean res diff {diff[k].mean():+.3f} vx, '
          f'median {np.median(diff[k]):+.3f}, |diff| median {np.median(np.abs(diff[k])):.3f} vx; diff model (const,tx,ty) ({c[0]:+.2f}, {c[1]:+.2f}, {c[2]:+.2f})')
