"""Pool the three WSM v3 slabs (51 PHerc0332 kit slice lines) and score each line on its own.
Per line: spacing-16 fit f025, nearest-ridge snap f025 to the WSM v3 band and to m7 (ridges value >= 64, prominence
>= 16 within 8 voxels, as wsm_lines_check.py / snap_control.py), and the same snap with profiles shifted at random.
Pooled numbers weight each slab by its valid points (= recomputing over all points).
usage: pool_lines.py points.npz m7profiles.npz out.json SLABDIR... (SLABDIR = runs/<run>/check, holding samples.npz)"""
import sys, json
import numpy as np
P = np.load(sys.argv[1]); M = np.load(sys.argv[2]); out_path = sys.argv[3]; slabs = sys.argv[4:]
offs = np.arange(-30, 31, dtype=float)


def ridges(prof, thr=64, prom=16, W=8):
    s = prof.copy(); s[:, 1:-1] = 0.25 * prof[:, :-2] + 0.5 * prof[:, 1:-1] + 0.25 * prof[:, 2:]
    n, m = s.shape
    pad = np.pad(s, ((0, 0), (W, W)), mode='edge')
    win = np.lib.stride_tricks.sliding_window_view(pad, W + 1, axis=1)
    lm = win[:, :m].min(-1); rm = win[:, W:W + m].min(-1)
    pk = np.zeros_like(s, bool); pk[:, 1:-1] = (s[:, 1:-1] >= s[:, :-2]) & (s[:, 1:-1] > s[:, 2:])
    return pk & (s >= thr) & (s - np.maximum(lm, rm) >= prom)


def snap(mask, rv, dr, orig):
    d = np.where(mask, np.abs(offs[None] + rv[:, None] * dr), np.inf); j = d.argmin(1)
    hit = np.isfinite(d[np.arange(len(j)), j])
    return np.where(hit, np.abs(offs[j]) <= 0.25 * dr, orig)  # ridge nearest the fit's sheet (-res*dr) vs the trace (0)


def shift(prof, k):
    n, m = prof.shape; Pd = np.pad(prof, ((0, 0), (10, 10)), mode='edge'); out = np.empty_like(prof)
    for s in range(-10, 11):
        sel = k == s
        out[sel] = Pd[sel, 10 + s:10 + s + m]
    return out


pos = {int(t): i for i, t in enumerate(M['idx'])}
line_of = P['line']; z_of = P['z']
rows, allv = [], {'fit': [], 'wsm': [], 'm7': [], 'wsm_shift': [], 'm7_shift': []}
rng = np.random.default_rng(1)
for sd in slabs:
    S = np.load(f'{sd}/samples.npz'); v = S['valid']; dr = float(S['dr'])
    idx = S['idx'][v]; rv = S['res'][v].astype(float); orig = np.abs(rv) <= 0.25
    pw = S['band'][v].astype(float); p7 = M['prof'][[pos[int(t)] for t in idx]].astype(float)
    res = {'fit': orig, 'wsm': snap(ridges(pw), rv, dr, orig), 'm7': snap(ridges(p7), rv, dr, orig),
           'wsm_shift': snap(ridges(shift(pw, rng.integers(-10, 11, len(pw)))), rv, dr, orig),
           'm7_shift': snap(ridges(shift(p7, rng.integers(-10, 11, len(p7)))), rv, dr, orig)}
    for k in allv: allv[k].append(res[k])
    ln = line_of[idx]
    for li in np.unique(ln):
        sel = ln == li
        rows.append({'line': int(li), 'slab': sd, 'z_median': float(np.median(z_of[line_of == li])), 'points': int(sel.sum()),
                     **{k: round(float(res[k][sel].mean()), 4) for k in res}})
pooled = {k: float(np.concatenate(v).mean()) for k, v in allv.items()}
rows.sort(key=lambda r: r['z_median'])
wins = sum(r['wsm'] > r['m7'] for r in rows); ties = sum(r['wsm'] == r['m7'] for r in rows)
gain_w = np.array([r['wsm'] - r['fit'] for r in rows]); gain_7 = np.array([r['m7'] - r['fit'] for r in rows])
summary = {'lines': len(rows), 'points': int(sum(r['points'] for r in rows)), 'pooled_f025': pooled,
           'lines_wsm_snap_gt_m7_snap': int(wins), 'lines_tied': int(ties),
           'lines_wsm_snap_gt_fit': int((gain_w > 0).sum()), 'lines_m7_snap_gt_fit': int((gain_7 > 0).sum()),
           'per_line_gain_over_fit_median': {'wsm': float(np.median(gain_w)), 'm7': float(np.median(gain_7))},
           'per_line_gain_over_fit_min_max': {'wsm': [float(gain_w.min()), float(gain_w.max())], 'm7': [float(gain_7.min()), float(gain_7.max())]},
           'per_line': rows}
# phase metrics from each slab's summary.json (wsm_lines_check.py), pooled by valid points / window counts
Ss = [json.load(open(f'{sd}/summary.json')) for sd in slabs]
wv = np.array([s['valid'] for s in Ss], float)
ph = {k: float((np.array([s['phase'][k] for s in Ss]) * wv).sum() / wv.sum())
      for k in ('f025_phi', 'f05_phi', 'fit_f025_on_phase_points', 'frac_le_025_at_line', 'frac_le_025_at_random')}
ph['abs_slope_times_dr_median_per_slab'] = [s['phase']['abs_slope_times_dr_median'] for s in Ss]
ph['drift_share'] = {}
for L in Ss[0]['phase']['drift_share']:
    n = np.array([s['phase']['drift_share'][L]['windows'] for s in Ss], float)
    ph['drift_share'][L] = {k: float((np.array([s['phase']['drift_share'][L][k] for s in Ss]) * n).sum() / n.sum())
                            for k in ('phase', 'fit')}
summary['phase_pooled'] = ph
summary['band_pooled'] = {f'{src}_{t}': {k: float((np.array([s['band'][f'{src}_{t}'][k] for s in Ss]) * wv).sum() / wv.sum())
                                         for k in ('ridges_per_profile', 'ridge_at_line', 'ridge_at_random', 'snap_f025')}
                          for src in ('wsm_band', 'm7') for t in ('thr32_prom8_w8', 'thr64_prom16_w8', 'thr128_prom16_w8')}
summary = {k: summary[k] for k in [k for k in summary if k != 'per_line'] + ['per_line']}
json.dump(summary, open(out_path, 'w'), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != 'per_line'}, indent=1))
for r in rows:
    print(f"{r['line']:3d} z {r['z_median']:7.1f} n {r['points']:5d} fit {r['fit']:.3f} wsm {r['wsm']:.3f} m7 {r['m7']:.3f} "
          f"wsm_shift {r['wsm_shift']:.3f}")
