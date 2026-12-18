#!/usr/bin/env python3
"""Score winding surface model v2 outputs (fields.zarr: band u8 at L2, phase f32 at L2/2) on PHerc0332 kit slice lines.

A slice line traces one sheet, so a winding coordinate should be constant along it. On the lines whose median z lies
in --linez, at the points the surface-snap check used (--m7prof idx, its line normals mx/my):
  phase   phi at the traced points; per line unwrap the step increments to [-0.5, 0.5) (removes the branch cut's
          +-1 steps, and any real one-step jump of a whole winding), res_phi = phi_u - median(phi_u);
          f025_phi = share |res_phi| <= 0.25, next to the spacing-16 fit's f025 on the same points;
          drift share over 32-512 voxel windows of arc length (|d phi_u| > 0.25) next to the fit's |dW| > 0.25;
          known-answer check: |d phi / d offset| * dr along the line normal at the traced point (1 if one phase unit
          is one winding); frac test |phi - round(phi)| <= 0.25 at the traced point vs random offsets.
  band    ridges of the band along the line normal (-30..30 voxels), as surface_snap_check.py does for m7:
          ridge within 0.25 dr of the traced point, random-position control, ridge spacing, nearest-ridge snap f025;
          m7 numbers from --m7prof on the same points.
usage: wsm_lines_check.py --fields fields.zarr --points points.npz --m7prof profiles.npz --linez Z0 Z1 --out DIR
"""
import argparse, json, os
import numpy as np
import zarr

ap = argparse.ArgumentParser()
ap.add_argument('--fields', required=True); ap.add_argument('--points', required=True); ap.add_argument('--m7prof', required=True)
ap.add_argument('--linez', type=float, nargs=2, required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
g = zarr.open_group(a.fields, mode='r')
band, phase = g['band'], g['phase']
ds = int(g.attrs.get('q_phase_downsample', 2))
print('band', band.shape, band.chunks, 'phase', phase.shape, phase.chunks, 'ds', ds, 'attrs bbox', g.attrs.get('bbox_zyx'), flush=True)


class Sampler:
    """Trilinear sampler over a zarr array with a chunk cache; coords are L2 zyx, mapped to (c - off) / scale."""
    def __init__(self, arr, scale=1.0, off=0.0):
        self.a, self.s, self.o, self.C = arr, scale, off, arr.chunks[-3:]
        self.cache = {}

    def chunk(self, k):
        if k not in self.cache:
            sl = tuple(slice(k[i] * self.C[i], min((k[i] + 1) * self.C[i], self.a.shape[i])) for i in range(3))
            self.cache[k] = np.asarray(self.a[sl], dtype=np.float32)
        return self.cache[k]

    def __call__(self, P):
        Q = (P - self.o) / self.s
        f0 = np.floor(Q).astype(np.int64)
        acc = np.zeros(len(Q))
        shp = np.array(self.a.shape[:3])
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    I = np.clip(f0 + np.array([dz, dy, dx]), 0, shp - 1)
                    w = np.prod(1 - np.abs(Q - (f0 + np.array([dz, dy, dx]))), axis=1)
                    K = I // np.array(self.C)
                    lin = (K[:, 0] * 100000 + K[:, 1]) * 100000 + K[:, 2]
                    order = np.argsort(lin, kind='stable'); ls = lin[order]
                    st = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]]); en = np.r_[st[1:], len(ls)]
                    v = np.zeros(len(Q))
                    for s0, s1 in zip(st, en):
                        idx = order[s0:s1]; k = tuple(int(t) for t in K[idx[0]])
                        c = self.chunk(k); L = I[idx] - np.array(k) * np.array(self.C)
                        v[idx] = c[L[:, 0], L[:, 1], L[:, 2]]
                    acc += w * v
        return acc


def ridges(prof, thr, prom, W):
    s = prof.copy(); s[:, 1:-1] = 0.25 * prof[:, :-2] + 0.5 * prof[:, 1:-1] + 0.25 * prof[:, 2:]
    n, m = s.shape
    pad = np.pad(s, ((0, 0), (W, W)), mode='edge')
    win = np.lib.stride_tricks.sliding_window_view(pad, W + 1, axis=1)
    lm = win[:, :m].min(-1); rm = win[:, W:W + m].min(-1)
    pk = np.zeros_like(s, bool); pk[:, 1:-1] = (s[:, 1:-1] >= s[:, :-2]) & (s[:, 1:-1] > s[:, 2:])
    return pk & (s >= thr) & (s - np.maximum(lm, rm) >= prom)


offs = np.arange(-30, 31, dtype=float)


def nearest(mask, t):
    d = np.where(mask, np.abs(offs[None] - t[:, None]), np.inf); j = d.argmin(1)
    return offs[j], np.isfinite(d[np.arange(len(j)), j])


d = np.load(a.points); m7 = np.load(a.m7prof)
line, z, y, x, W = d['line'], d['z'], d['y'], d['x'], d['W']
dr = float(m7['dr']); idx = m7['idx']; res = m7['res'].astype(float); mx = m7['mx'].astype(float); my = m7['my'].astype(float)
lines = [li for li in np.unique(line[idx]) if a.linez[0] <= np.median(z[line == li]) <= a.linez[1]]
keep = np.isin(line[idx], lines)
ii = idx[keep]; r = res[keep]; nx = mx[keep]; ny = my[keep]; p7 = m7['prof'][keep].astype(float)
n = len(ii)
print(f'lines {len(lines)} points {n} dr {dr:.3f}', flush=True)
P = np.empty((n, len(offs), 3))
P[..., 0] = z[ii, None]; P[..., 1] = y[ii, None] + offs[None] * ny[:, None]; P[..., 2] = x[ii, None] + offs[None] * nx[:, None]
Sb = Sampler(band); Sp = Sampler(phase, scale=ds, off=(ds - 1) / 2.0)
pw = Sb(P.reshape(-1, 3)).reshape(n, len(offs)); print('band sampled', len(Sb.cache), 'chunks', flush=True)
ph = Sp(P.reshape(-1, 3)).reshape(n, len(offs)); print('phase sampled', len(Sp.cache), 'chunks', flush=True)
valid = (pw.max(1) > 0) & np.isfinite(ph).all(1) & (np.abs(ph).max(1) > 0)
print('valid points', int(valid.sum()), 'of', n, flush=True)
np.savez_compressed(f'{a.out}/samples.npz', idx=ii, res=r.astype(np.float32), band=np.clip(np.rint(pw), 0, 255).astype(np.uint8),
                    phase=ph.astype(np.float32), valid=valid, dr=dr)

out = {'lines': [int(l) for l in lines], 'points': int(n), 'valid': int(valid.sum()), 'dr': dr, 'band': {}, 'phase': {}}
v = valid; rv = r[v]; orig = np.abs(rv) <= 0.25
out['fit_f025_same_points'] = float(orig.mean()); out['fit_f05_same_points'] = float((np.abs(rv) <= 0.5).mean())
rng = np.random.default_rng(0); o_rand = rng.uniform(-dr / 2, dr / 2, int(v.sum())); tol = 0.25 * dr
for name, prof in (('wsm_band', pw[v]), ('m7', p7[v])):
    for thr, prom, Wn in ((64, 16, 8), (32, 8, 8), (128, 16, 8)):
        mk = ridges(prof, thr, prom, Wn)
        o0, h0 = nearest(mk, np.zeros(len(rv))); at_line = h0 & (np.abs(o0) <= tol)
        orr, hr = nearest(mk, o_rand); at_rand = hr & (np.abs(orr - o_rand) <= tol)
        o_s, hs = nearest(mk, -rv * dr); snapped = np.where(hs, np.abs(o_s) <= tol, orig)
        gaps = np.diff(np.nonzero(mk)[1])[np.diff(np.nonzero(mk)[0]) == 0]
        out['band'][f'{name}_thr{thr}_prom{prom}_w{Wn}'] = {
            'ridges_per_profile': float(mk.sum(1).mean()), 'ridge_gap_median': float(np.median(gaps)) if len(gaps) else None,
            'ridge_at_line': float(at_line.mean()), 'ridge_at_random': float(at_rand.mean()),
            'snap_f025': float(snapped.mean()), 'recovered_of_failing': float(snapped[~orig].mean()),
            'broken_of_passing': float((~snapped[orig]).mean())}
    out['band'][f'{name}_mean_profile'] = [round(float(t), 1) for t in prof.mean(0)]

# phase: known-answer slope, frac test, per-line unwrapped residual, windowed drift
php = ph[v]; c = 30
slope = (php[:, c + 2] - php[:, c - 2]) / 4.0
out['phase']['abs_slope_times_dr_median'] = float(np.median(np.abs(slope)) * dr)
out['phase']['abs_slope_times_dr_p25_p75'] = [float(np.percentile(np.abs(slope) * dr, q)) for q in (25, 75)]
fr = np.abs(php[:, c] - np.rint(php[:, c]))
pr = np.array([np.interp(t, offs, row) for t, row in zip(o_rand, php)])
out['phase']['frac_le_025_at_line'] = float((fr <= 0.25).mean())
out['phase']['frac_le_025_at_random'] = float((np.abs(pr - np.rint(pr)) <= 0.25).mean())
out['phase']['frac_circular_mean'] = float(np.angle(np.mean(np.exp(2j * np.pi * php[:, c]))) / (2 * np.pi))
rows = []; Lw = (32, 64, 128, 256, 512); cnt = {L: [0, 0, 0] for L in Lw}
resp_all = np.full(n, np.nan)
for li in lines:
    sel = np.nonzero((line[ii] == li) & valid)[0]
    if len(sel) < 10:
        continue
    phl = ph[sel, c]; inc = np.diff(phl); wr = inc - np.rint(inc)
    phu = np.r_[phl[0], phl[0] + np.cumsum(wr)]
    rp = phu - np.median(phu); resp_all[sel] = rp
    Wl = W[ii[sel]]; rl = r[sel]
    pts = np.stack([z[ii[sel]], y[ii[sel]], x[ii[sel]]], 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    for L in Lw:
        j = np.searchsorted(s, s + L); ok = j < len(s)
        cnt[L][0] += int(ok.sum())
        cnt[L][1] += int((np.abs(phu[j[ok]] - phu[ok]) > 0.25).sum())
        cnt[L][2] += int((np.abs(Wl[j[ok]] - Wl[ok]) > 0.25).sum())
    rows.append((int(li), float(np.median(z[ii[sel]])), len(sel), float((np.abs(rl) <= 0.25).mean()), float((np.abs(rp) <= 0.25).mean()),
                 int((np.abs(inc) > 0.5).sum()), int((np.abs(wr) > 0.25).sum()), float(np.percentile(np.abs(rp), 90))))
ok = np.isfinite(resp_all)
out['phase']['f025_phi'] = float((np.abs(resp_all[ok]) <= 0.25).mean()); out['phase']['f05_phi'] = float((np.abs(resp_all[ok]) <= 0.5).mean())
out['phase']['fit_f025_on_phase_points'] = float((np.abs(r[ok]) <= 0.25).mean())
out['phase']['both_pass'] = float(((np.abs(resp_all[ok]) <= 0.25) & (np.abs(r[ok]) <= 0.25)).mean())
out['phase']['phi_pass_fit_fail'] = float(((np.abs(resp_all[ok]) <= 0.25) & (np.abs(r[ok]) > 0.25)).mean())
out['phase']['raw_steps_over_05_total'] = int(sum(t[5] for t in rows)); out['phase']['wrapped_steps_over_025_total'] = int(sum(t[6] for t in rows))
out['phase']['drift_share'] = {f'L{L}': {'windows': cnt[L][0], 'phase': cnt[L][1] / max(cnt[L][0], 1), 'fit': cnt[L][2] / max(cnt[L][0], 1)} for L in Lw}
with open(f'{a.out}/lines.tsv', 'w') as f:
    f.write('line\tz\tpts\tfit_f025\tphi_f025\traw_steps_gt0.5\twrapped_steps_gt0.25\tphi_absres_p90\n')
    for t in rows:
        f.write('\t'.join(str(round(v_, 4)) if isinstance(v_, float) else str(v_) for v_ in t) + '\n')
json.dump(out, open(f'{a.out}/summary.json', 'w'), indent=1)
print(json.dumps({k: v_ for k, v_ in out.items() if k != 'band'}, indent=1))
print(json.dumps({k: v_ for k, v_ in out['band'].items() if 'profile' not in k}, indent=1))
