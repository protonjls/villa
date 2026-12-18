#!/usr/bin/env python3
"""Does a PHerc0332 spiral fit drift off the hand-traced slice lines where its Lasagna normals also drift?

A slice line traces one sheet, so the true winding W is constant along it. For each line (trace order) this compares,
over windows of arc length L, the fit's winding change dW_fit = W(s+L) - W(s) with the change a surface that follows
the Lasagna normals exactly would have: dW/ds = (n_out . t) / dr, n_out = in-plane Lasagna normal (level-4 zarr,
nearest voxel, (v-128)/127) turned to point away from the umbilicus, t = line tangent, integrated along the line
(trapezoid). Also with the normals smoothed along the line (Gaussian, sigma in voxels) and with random directions.
Integrator check: the same code integrating the fit's own dW/ds must return W - W[0].
usage: normal_drift.py --nx NX --ny NY --umb UMB.json --out DIR NAME=points.npz [...]
"""
import argparse, json, os
import numpy as np
import zarr

ap = argparse.ArgumentParser()
ap.add_argument('--nx', required=True); ap.add_argument('--ny', required=True); ap.add_argument('--umb', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--scale', type=float, default=4.0)
ap.add_argument('--windows', default='32,64,128,256,512'); ap.add_argument('--sigmas', default='8,16,32')
ap.add_argument('specs', nargs='+')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
NX = zarr.open(a.nx, mode='r'); NY = zarr.open(a.ny, mode='r')
u = json.load(open(a.umb))['control_points']
uz = np.array([p['z'] for p in u]); o = np.argsort(uz); ux = np.array([p['x'] for p in u])[o]; uy = np.array([p['y'] for p in u])[o]; uz = uz[o]
WINS = [float(w) for w in a.windows.split(',')]; SIGS = [float(s) for s in a.sigmas.split(',')]
cache = {}


def smooth(v, s, sig):
    """Gaussian smoothing of v along arc length s (both 1-D, one line)."""
    out = np.empty_like(v)
    for i in range(len(s)):
        lo, hi = np.searchsorted(s, s[i] - 3 * sig), np.searchsorted(s, s[i] + 3 * sig, side='right')
        w = np.exp(-0.5 * ((s[lo:hi] - s[i]) / sig) ** 2)
        out[i] = (w * v[lo:hi]).sum() / w.sum()
    return out


def integ(dwds, s):
    return np.concatenate([[0.0], np.cumsum(0.5 * (dwds[1:] + dwds[:-1]) * np.diff(s))])


summary = {}
for spec in a.specs:
    name, path = spec.split('=', 1)
    d = np.load(path)
    line, z, y, x, W, res, scored = (d[k] for k in ('line', 'z', 'y', 'x', 'W', 'res', 'scored'))
    dr = float(d['dr'])
    zi = np.clip(np.rint(z / a.scale).astype(int), 0, NX.shape[0] - 1)
    yi = np.clip(np.rint(y / a.scale).astype(int), 0, NX.shape[1] - 1)
    xi = np.clip(np.rint(x / a.scale).astype(int), 0, NX.shape[2] - 1)
    key = (int(zi.min()), int(zi.max()) + 1)
    if key not in cache:
        cache.clear(); print('reading z', key, flush=True)
        cache[key] = (np.asarray(NX[key[0]:key[1]]), np.asarray(NY[key[0]:key[1]]))
    bx, by = cache[key]
    vx = bx[zi - key[0], yi, xi].astype(np.float64); vy = by[zi - key[0], yi, xi].astype(np.float64)
    has = (vx != 0) | (vy != 0)
    nxa = (vx - 128.0) / 127.0; nya = (vy - 128.0) / 127.0
    # outward orientation from the umbilicus
    ox = x - np.interp(z, uz, ux); oy = y - np.interp(z, uz, uy)
    flip = (nxa * ox + nya * oy) < 0
    nxa[flip] *= -1; nya[flip] *= -1
    rng = np.random.default_rng(0)
    agg = {k: {L: ([], []) for L in WINS} for k in ['raw', 'rand'] + [f's{int(g)}' for g in SIGS]}
    check_err = []; dw_pairs = []; spacing = []
    nlines = 0
    for li in np.unique(line):
        idx = np.nonzero(line == li)[0]
        if len(idx) < 5:
            continue
        px, py = x[idx], y[idx]
        seg = np.hypot(np.diff(px), np.diff(py)); s = np.concatenate([[0.0], np.cumsum(seg)])
        keep = np.concatenate([[True], seg > 0])
        idx, px, py, s = idx[keep], px[keep], py[keep], s[keep]
        if len(idx) < 5:
            continue
        nlines += 1
        spacing.append(np.diff(s))
        tx = np.gradient(px, s); ty = np.gradient(py, s); tn = np.hypot(tx, ty); tx /= tn; ty /= tn
        Wl = W[idx]
        # integrator check: the fit's own dW/ds through the same integrator
        dwf = np.gradient(Wl, s)
        check_err.append(np.abs((integ(dwf, s) - (Wl - Wl[0]))))
        nx_l, ny_l = nxa[idx], nya[idx]; ok = has[idx]
        nx_l = np.where(ok, nx_l, 0.0); ny_l = np.where(ok, ny_l, 0.0)
        variants = {'raw': (nx_l, ny_l)}
        for g in SIGS:
            variants[f's{int(g)}'] = (smooth(nx_l, s, g), smooth(ny_l, s, g))
        phi = rng.uniform(0, 2 * np.pi, len(idx)); rx, ry = np.cos(phi), np.sin(phi)
        variants['rand'] = (rx, ry)
        dw_pairs.append(np.c_[dwf, ((nx_l * tx + ny_l * ty) / np.maximum(np.hypot(nx_l, ny_l), 1e-9)) / dr][ok & scored[idx]])
        sc = scored[idx]
        for k, (vxx, vyy) in variants.items():
            nn = np.maximum(np.hypot(vxx, vyy), 1e-9)
            dwl = (vxx * tx + vyy * ty) / nn / dr
            Wlas = integ(dwl, s)
            for L in WINS:
                j = np.searchsorted(s, s + L)
                m = j < len(s)
                i0 = np.nonzero(m)[0]; j0 = j[m]
                mm = sc[i0] & sc[j0]
                agg[k][L][0].append((Wl[j0] - Wl[i0])[mm]); agg[k][L][1].append((Wlas[j0] - Wlas[i0])[mm])
    ce = np.concatenate(check_err); dp = np.concatenate(dw_pairs); sp = np.concatenate(spacing)
    out = {'lines': nlines, 'dr': dr, 'spacing_median': float(np.median(sp)), 'spacing_p95': float(np.percentile(sp, 95)),
           'integrator_check_max_abs': float(ce.max()), 'integrator_check_p99': float(np.percentile(ce, 99)),
           'pointwise_corr_dWds_fit_vs_las_raw': float(np.corrcoef(dp[:, 0], dp[:, 1])[0, 1]),
           'pointwise_rms_dWds_fit': float(np.sqrt(np.mean(dp[:, 0] ** 2))), 'pointwise_rms_dWds_las': float(np.sqrt(np.mean(dp[:, 1] ** 2))),
           'windows': {}}
    for k in agg:
        for L in WINS:
            f = np.concatenate(agg[k][L][0]); g = np.concatenate(agg[k][L][1])
            if len(f) < 10:
                continue
            c = float(np.corrcoef(f, g)[0, 1])
            slope = float((f * g).sum() / max((g * g).sum(), 1e-12))
            out['windows'][f'{k}_L{int(L)}'] = {
                'n': int(len(f)), 'rms_fit': float(np.sqrt(np.mean(f ** 2))), 'rms_las': float(np.sqrt(np.mean(g ** 2))),
                'gt025_fit': float(np.mean(np.abs(f) > 0.25)), 'gt025_las': float(np.mean(np.abs(g) > 0.25)),
                'corr': c, 'slope_fit_on_las': slope,
                'rms_fit_minus_las': float(np.sqrt(np.mean((f - g) ** 2)))}
    summary[name] = out
    print(name, json.dumps(out, indent=1), flush=True)
json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1)
