#!/usr/bin/env python3
"""Upper bound for position supervision from the m7 TTA surface probability on the PHerc0332 slice lines.

At every scored slice-line point p (diag_slices.py points, L2 frame) sample the published m7 TTA probability
(spiral dataset predictions/m7_tta_prob_u8, L2, 192^3 chunks over HTTP, trilinear) along the line's outward in-slice
normal m at offsets o = -R..R voxels. Ridges = local maxima of the [1,2,1]-smoothed profile with value >= THR and
prominence >= PROM (drop to the lowest value within +-W on the lower side). The fit's sheet for this line's winding
passes at o_fit = -res * dr (W rises along the outward normal at 1/dr). Ideal local snap: move it to the nearest
ridge o_s; the point then passes the kit's 0.25-winding test iff |o_s| <= 0.25 dr. Reports, per ridge setting:
  ridge_at_line   share of points with a ridge within 0.25 dr of the traced point (control: random positions)
  snap_f025       share passing after the ideal snap (points with no ridge in range keep their state)
  recovered/broken  failing points that pass after the snap / passing points that fail after it
  sign check      ridge within 2 voxels of -res*dr vs of +res*dr for 0.25 < |res| < 0.75 (fits are trained on
                  objects drawn from this prediction, so the right sign should show more ridges)
usage: surface_snap_check.py --umb UMB.json --out DIR [--threads 32] NAME=points.npz [...]
"""
import argparse, json, os, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numcodecs import Blosc

ap = argparse.ArgumentParser()
ap.add_argument('--umb', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--threads', type=int, default=32); ap.add_argument('--R', type=int, default=30)
ap.add_argument('specs', nargs='+')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
URL = 'https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/predictions/m7_tta_prob_u8/prob_u8.zarr/0.{z}.{y}.{x}'
C = 192
offs = np.arange(-a.R, a.R + 1, dtype=float)
SETTINGS = [(64, 16, 8), (32, 8, 8), (128, 16, 8)]   # (THR, PROM, W); the first is the primary setting
u = json.load(open(a.umb))['control_points']
uz = np.array([p['z'] for p in u]); o = np.argsort(uz); ux = np.array([p['x'] for p in u])[o]; uy = np.array([p['y'] for p in u])[o]; uz = uz[o]
dec = Blosc()
chunks = {}


def fetch(k):
    url = URL.format(z=k[0], y=k[1], x=k[2])
    for attempt in range(4):
        try:
            b = urllib.request.urlopen(url, timeout=120).read()
            arr = np.frombuffer(dec.decode(b), np.uint8)
            return k, arr.reshape(C, C, C) if arr.size == C ** 3 else None
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return k, None
            if attempt == 3: raise
        except Exception:
            if attempt == 3: raise
        time.sleep(2 * (attempt + 1))


def sample(P):
    """Trilinear sample of the probability at L2 xyz points P (n, 3)."""
    f0 = np.floor(P).astype(np.int64)
    need = set()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                kk = np.unique(np.stack([(f0[:, 2] + dz) // C, (f0[:, 1] + dy) // C, (f0[:, 0] + dx) // C], 1), axis=0)
                need |= set(map(tuple, kk.tolist()))
    new = sorted(k for k in need if k not in chunks)
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        for k, arr in ex.map(fetch, new):
            chunks[k] = arr
    print(f'chunks needed {len(need)}, fetched {len(new)} ({sum(chunks[k] is not None for k in new)} stored) in {time.time() - t0:.0f} s', flush=True)
    acc = np.zeros(len(P))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                zi, yi, xi = f0[:, 2] + dz, f0[:, 1] + dy, f0[:, 0] + dx
                w = (1 - np.abs(P[:, 2] - zi)) * (1 - np.abs(P[:, 1] - yi)) * (1 - np.abs(P[:, 0] - xi))
                kz, ky, kx = zi // C, yi // C, xi // C
                lin = (kz * 100000 + ky) * 100000 + kx
                order = np.argsort(lin, kind='stable'); ls = lin[order]
                starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]]); ends = np.r_[starts[1:], len(ls)]
                v = np.zeros(len(P))
                for s0, s1 in zip(starts, ends):
                    idx = order[s0:s1]; k = (int(kz[idx[0]]), int(ky[idx[0]]), int(kx[idx[0]])); arr = chunks.get(k)
                    if arr is not None:
                        v[idx] = arr[zi[idx] - k[0] * C, yi[idx] - k[1] * C, xi[idx] - k[2] * C]
                acc += w * v
    return acc


def ridges(prof, thr, prom, W):
    s = prof.copy(); s[:, 1:-1] = 0.25 * prof[:, :-2] + 0.5 * prof[:, 1:-1] + 0.25 * prof[:, 2:]
    n, m = s.shape
    pad = np.pad(s, ((0, 0), (W, W)), mode='edge')
    win = np.lib.stride_tricks.sliding_window_view(pad, W + 1, axis=1)   # (n, m + W, W+1)
    left_min = win[:, :m].min(-1)        # min over [i-W, i]
    right_min = win[:, W:W + m].min(-1)  # min over [i, i+W]
    peak = np.zeros_like(s, bool)
    peak[:, 1:-1] = (s[:, 1:-1] >= s[:, :-2]) & (s[:, 1:-1] > s[:, 2:])
    return peak & (s >= thr) & (s - np.maximum(left_min, right_min) >= prom)


def nearest(mask, target):
    d = np.where(mask, np.abs(offs[None, :] - target[:, None]), np.inf)
    j = d.argmin(1)
    return offs[j], np.isfinite(d[np.arange(len(j)), j])


summary = {}
for spec in a.specs:
    name, path = spec.split('=', 1)
    d = np.load(path)
    line, z, y, x, res, sc = (d[k] for k in ('line', 'z', 'y', 'x', 'res', 'scored'))
    dr = float(d['dr'])
    mx = np.full(len(z), np.nan); my = np.full(len(z), np.nan)
    for li in np.unique(line):
        idx = np.nonzero(line == li)[0]
        if len(idx) < 5:
            continue
        tx = np.gradient(x[idx]); ty = np.gradient(y[idx]); tn = np.hypot(tx, ty)
        ok = tn > 0
        nx, ny = -ty / np.where(ok, tn, 1), tx / np.where(ok, tn, 1)
        ox = x[idx] - np.interp(z[idx], uz, ux); oy = y[idx] - np.interp(z[idx], uz, uy)
        flip = (nx * ox + ny * oy) < 0
        nx[flip] *= -1; ny[flip] *= -1
        mx[idx[ok]] = nx[ok]; my[idx[ok]] = ny[ok]
    use = sc & np.isfinite(mx)
    ii = np.nonzero(use)[0]
    P = np.empty((len(ii), len(offs), 3))
    P[..., 0] = x[ii, None] + offs[None] * mx[ii, None]
    P[..., 1] = y[ii, None] + offs[None] * my[ii, None]
    P[..., 2] = z[ii, None]
    prof = sample(P.reshape(-1, 3)).reshape(len(ii), len(offs))
    r = res[ii]; orig = np.abs(r) <= 0.25
    o_fit = -r * dr
    out = {'points': int(len(ii)), 'dr': dr, 'orig_f025': float(orig.mean()),
           'mean_profile': [round(float(v), 1) for v in prof.mean(0)], 'settings': {}}
    rng = np.random.default_rng(0)
    o_rand = rng.uniform(-dr / 2, dr / 2, len(ii))
    tol = 0.25 * dr
    for thr, prom, W in SETTINGS:
        mk = ridges(prof, thr, prom, W)
        has_any = mk.any(1)
        o0, h0 = nearest(mk, np.zeros(len(ii)))
        ridge_at_line = h0 & (np.abs(o0) <= tol)
        orr, hr = nearest(mk, o_rand)
        ridge_at_rand = hr & (np.abs(orr - o_rand) <= tol)
        o_s, hs = nearest(mk, o_fit)
        snapped = np.where(hs, np.abs(o_s) <= tol, orig)
        band = (np.abs(r) > 0.25) & (np.abs(r) < 0.75)
        of, hf = nearest(mk, o_fit); ob, hb = nearest(mk, -o_fit)
        right = hf & (np.abs(of - o_fit) <= 2); wrong = hb & (np.abs(ob + o_fit) <= 2)
        gaps = np.diff(np.nonzero(mk)[1])[np.diff(np.nonzero(mk)[0]) == 0]
        key = f'thr{thr}_prom{prom}_w{W}'
        out['settings'][key] = {
            'ridges_per_profile_mean': float(mk.sum(1).mean()), 'no_ridge_share': float((~has_any).mean()),
            'ridge_gap_median': float(np.median(gaps)) if len(gaps) else None,
            'ridge_gap_p25_p75': [float(np.percentile(gaps, 25)), float(np.percentile(gaps, 75))] if len(gaps) else None,
            'ridge_at_line': float(ridge_at_line.mean()), 'ridge_at_random_control': float(ridge_at_rand.mean()),
            'ridge_at_line_failing': float(ridge_at_line[~orig].mean()), 'ridge_at_line_passing': float(ridge_at_line[orig].mean()),
            'snap_f025': float(snapped.mean()), 'recovered_of_failing': float(snapped[~orig].mean()),
            'broken_of_passing': float((~snapped[orig]).mean()),
            'snap_f025_band_0.25_0.5': float(snapped[(np.abs(r) > 0.25) & (np.abs(r) <= 0.5)].mean()),
            'snap_f025_beyond_0.5': float(snapped[np.abs(r) > 0.5].mean()),
            'sign_check_ridge_at_minus_res_dr': float(right[band].mean()), 'sign_check_ridge_at_plus_res_dr': float(wrong[band].mean()),
            'sign_check_n': int(band.sum())}
    summary[name] = out
    print(name, json.dumps(out, indent=1), flush=True)
    np.savez_compressed(f'{a.out}/profiles_{name}.npz', prof=np.clip(np.rint(prof), 0, 255).astype(np.uint8), idx=ii,
                        res=r.astype(np.float32), mx=mx[ii].astype(np.float32), my=my[ii].astype(np.float32), dr=dr)
json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1)
