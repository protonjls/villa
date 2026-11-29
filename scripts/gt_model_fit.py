#!/usr/bin/env python3
"""Fit radial-offset models (constant, translation, z-linear, scale, affine) to the PHerc0332 slice-line CT sector peak offsets.
    tools/b/py.sh tools/b/gt_model_fit.py DIAG_POINTS_NPZ GT_SHIFT_NPZ UMBILICUS_JSON"""
import json, sys
import numpy as np
d = np.load(sys.argv[1]); g = np.load(sys.argv[2]); u = json.load(open(sys.argv[3]))['control_points']
uz = np.array([p['z'] for p in u]); o = np.argsort(uz); ux = np.array([p['x'] for p in u])[o]; uy = np.array([p['y'] for p in u])[o]; uz = uz[o]
x, y, z, sc = d['x'], d['y'], d['z'], d['scored']
cx = np.interp(z, uz, ux); cy = np.interp(z, uz, uy); D = np.stack([x - cx, y - cy], 1); D /= np.linalg.norm(D, axis=1, keepdims=True)
ss = g['shift_sector']; m = sc & np.isfinite(ss) & (ss != 0)
dx, dy = D[:, 0], D[:, 1]; zz = (z - 3000) / 1000
print('cloud centre', x[m].mean(), y[m].mean(), 'umbilicus mean', cx[m].mean(), cy[m].mean())
cols = {
 'const': np.ones_like(dx),
 'tx': dx, 'ty': dy,
 'scale_origin': dx * x + dy * y,
 'scale_umb': dx * (x - cx) + dy * (y - cy),
 'rot_origin': dx * (-y) + dy * x,
 'sx_origin': dx * x, 'sy_origin': dy * y,
 'shear': dx * y + dy * x,
 'tx_z': dx * zz, 'ty_z': dy * zz,
}
def fit(names):
    A = np.stack([cols[n][m] for n in names], 1); v = ss[m]
    c, *_ = np.linalg.lstsq(A, v, rcond=None); r = v - A @ c
    return c, 1 - np.var(r) / np.var(v), np.sqrt(np.mean(r ** 2))
for names in [['const'], ['const','tx','ty'], ['const','tx','ty','scale_umb'], ['const','tx','ty','tx_z','ty_z'], ['const','tx','ty','sx_origin','sy_origin','rot_origin','shear'],['tx', 'ty'], ['scale_origin'], ['tx', 'ty', 'scale_origin'], ['tx', 'ty', 'scale_umb'],
              ['tx', 'ty', 'sx_origin', 'sy_origin'], ['tx', 'ty', 'sx_origin', 'sy_origin', 'rot_origin', 'shear'],
              ['tx', 'ty', 'tx_z', 'ty_z'], ['tx', 'ty', 'tx_z', 'ty_z', 'scale_umb']]:
    c, r2, rms = fit(names)
    print(f'{"+".join(names):55s} rms0 {np.sqrt(np.mean(ss[m]**2)):.3f} R2 {r2:.3f} rms {rms:.3f}  ' + '  '.join(f'{n}={v:+.5g}' for n, v in zip(names, c)))
