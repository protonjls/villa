#!/usr/bin/env python3
"""Do the PHerc0332 hand-traced slice lines sit on the papyrus of the L2 CT they are scored in?
For every line point (scorer's own subsampling: step 8, L0 xyz / 4 -> L2) sample the level-2 CT (public bucket, read
in place chunk by chunk) along the umbilicus-radial direction at offsets -R..R voxels (trilinear). If the lines are on
the sheets, the mean intensity profile peaks at offset 0. Profiles are pooled per line x angular sector and compared
with the fit's smooth slice residual at the same points (points_<run>.npz from diag_slices.py).
    python gt_align.py DATA POINTS_NPZ OUT_DIR [--radius 16] [--threads 32]"""
import glob, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import map_coordinates, median_filter
DATA, PTS, OUT = sys.argv[1:4]
R = int(sys.argv[sys.argv.index('--radius') + 1]) if '--radius' in sys.argv else 16
TH = int(sys.argv[sys.argv.index('--threads') + 1]) if '--threads' in sys.argv else 32
os.makedirs(OUT, exist_ok=True)
URL = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2'
C = 128; SHAPE = (8398, 3941, 3941)
u = json.load(open(f'{DATA}/umbilicus/umbilicus.json'))['control_points']
uz = np.array([p['z'] for p in u]); o = np.argsort(uz); ux = np.array([p['x'] for p in u])[o]; uy = np.array([p['y'] for p in u])[o]; uz = uz[o]
# lines exactly as slice_eval.load_lines reads them (no exclusion needed: the scorer excluded none, 51/51 used)
lines = []
for f in sorted(glob.glob(f'{DATA}/slice_lines/PHerc0332_vcslices.volpkg.json/*.json')):
    j = json.load(open(f))
    L = np.array([p['position'] if isinstance(p, dict) else p for p in j['line_points']], float)[::8] / 4.0  # xyz L2
    lines.append((os.path.basename(f).rsplit('_', 1)[-1][:-5], L))
print(f'{len(lines)} lines, {sum(len(L) for _, L in lines)} points', flush=True)
# radial unit vectors (in the slice plane) and sample positions
offs = np.arange(-R, R + 1, dtype=float)
allpos = []
for seq, L in lines:
    cx = np.interp(L[:, 2], uz, ux); cy = np.interp(L[:, 2], uz, uy)
    d = np.stack([L[:, 0] - cx, L[:, 1] - cy], 1); d /= np.linalg.norm(d, axis=1, keepdims=True)
    pos = np.empty((len(L), len(offs), 3))
    pos[..., 0] = L[:, None, 0] + offs[None] * d[:, None, 0]
    pos[..., 1] = L[:, None, 1] + offs[None] * d[:, None, 1]
    pos[..., 2] = L[:, None, 2]
    allpos.append(pos)
P = np.concatenate([p.reshape(-1, 3) for p in allpos])
need = set(map(tuple, np.unique(np.stack([P[:, 2] // C, P[:, 1] // C, P[:, 0] // C], 1).astype(int), axis=0)))
need |= set(map(tuple, np.unique(np.stack([(P[:, 2] + 1) // C, (P[:, 1] + 1) // C, (P[:, 0] + 1) // C], 1).astype(int), axis=0)))
print(f'{len(need)} level-2 chunks to read', flush=True)
chunks = {}
def get(k):
    try:
        b = urllib.request.urlopen(f'{URL}/{k[0]}/{k[1]}/{k[2]}', timeout=120).read()
        a = np.frombuffer(b, np.uint8)
        return k, a.reshape(C, C, C) if a.size == C ** 3 else None
    except urllib.error.HTTPError as e:
        if e.code in (403, 404): return k, None  # masked-out (absent) chunk = fill 0
        raise
t0 = time.time()
with ThreadPoolExecutor(TH) as ex:
    for k, a in ex.map(get, sorted(need)): chunks[k] = a
print(f'read {sum(a is not None for a in chunks.values())} stored chunks in {time.time() - t0:.0f} s', flush=True)
def sample(xyz):
    """trilinear CT value at L2 xyz positions (N,3), chunk by chunk"""
    zf, yf, xf = xyz[:, 2], xyz[:, 1], xyz[:, 0]
    out = np.zeros(len(xyz)); z0 = np.floor(zf).astype(int); y0 = np.floor(yf).astype(int); x0 = np.floor(xf).astype(int)
    acc = np.zeros(len(xyz))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = (1 - abs(zf - (z0 + dz))) * (1 - abs(yf - (y0 + dy))) * (1 - abs(xf - (x0 + dx)))
                zi, yi, xi = z0 + dz, y0 + dy, x0 + dx
                key = np.stack([zi // C, yi // C, xi // C], 1)
                v = np.zeros(len(xyz))
                for k in map(tuple, np.unique(key, axis=0)):
                    m = (key == k).all(1); a = chunks.get(k)
                    if a is not None:
                        v[m] = a[zi[m] - k[0] * C, yi[m] - k[1] * C, xi[m] - k[2] * C]
                acc += w * v
    return acc
prof = sample(P).reshape(-1, len(offs))
# fit residuals at the same points (diag_slices kept only in-range scored points; match by coordinates)
d = np.load(PTS)
key_fit = {}
for li in np.unique(d['line']):
    m = (d['line'] == li) & d['scored']
    rv = d['rev'][m]; rs = d['res'][m]
    drev = np.median(np.abs(np.diff(rv))); w = max(3, int(round(0.04 / drev)) | 1)
    sm = median_filter(rs, size=w, mode='nearest')
    for zz, yy, xx, s in zip(d['z'][m], d['y'][m], d['x'][m], sm):
        key_fit[(round(float(xx), 3), round(float(yy), 3), round(float(zz), 3))] = s
rows = []; i0 = 0
recs = []
for (seq, L), pos in zip(lines, allpos):
    pr = prof[i0:i0 + len(L)]; i0 += len(L)
    cx = np.interp(L[:, 2], uz, ux); cy = np.interp(L[:, 2], uz, uy)
    ang = np.degrees(np.arctan2(L[:, 1] - cy, L[:, 0] - cx)) % 360
    sm = np.array([key_fit.get((round(x, 3), round(y, 3), round(z, 3)), np.nan) for x, y, z in L])
    for a0 in range(0, 360, 30):
        m = (ang >= a0) & (ang < a0 + 30)
        if m.sum() < 30: continue
        mp = pr[m].mean(0)
        pk = offs[np.argmax(mp)]
        recs.append((seq, a0, int(m.sum()), float(pk), float(mp[R]), float(mp.max()), float(np.nanmedian(sm[m])) if np.isfinite(sm[m]).any() else np.nan))
np.savez_compressed(f'{OUT}/gt_profiles.npz', offs=offs, prof=prof.astype(np.float32))
with open(f'{OUT}/gt_align_sectors.tsv', 'w') as f:
    f.write('line\tsector_deg\tpoints\tpeak_offset_vx\tI_at_0\tI_peak\tfit_smooth_res_median\n')
    for r in recs: f.write('\t'.join(str(v) if not isinstance(v, float) else f'{v:.3f}' for v in r) + '\n')
pk = np.array([r[3] for r in recs]); res = np.array([r[6] for r in recs]); ok = np.isfinite(res)
allmean = prof.mean(0)
print('pooled mean profile (offset: intensity):', ' '.join(f'{int(o)}:{v:.0f}' for o, v in zip(offs, allmean)))
print(f'sector peaks: n={len(pk)}, |peak|<=2: {np.mean(np.abs(pk) <= 2):.2f}, median |peak| {np.median(np.abs(pk)):.1f} vx')
print(f'corr(peak offset, fit smooth residual) over sectors: {np.corrcoef(pk[ok], res[ok])[0, 1]:.3f}; slope vx/winding {np.polyfit(res[ok], pk[ok], 1)[0]:.1f}')
for a0 in range(0, 360, 30):
    m = np.array([r[1] == a0 for r in recs])
    if m.any(): print(f'  sector {a0:3d}: median peak {np.median(pk[m]):+.1f} vx, median fit residual {np.nanmedian(res[m]):+.2f}')
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    axs[0].plot(offs, allmean, 'k-', lw=2, label='all points')
    for a0 in range(0, 360, 60):
        sel = []
        i0 = 0
        for (seq, L) in lines:
            cx = np.interp(L[:, 2], uz, ux); cy = np.interp(L[:, 2], uz, uy)
            ang = np.degrees(np.arctan2(L[:, 1] - cy, L[:, 0] - cx)) % 360
            sel.append((ang >= a0) & (ang < a0 + 60))
        sel = np.concatenate(sel)
        axs[0].plot(offs, prof[sel].mean(0), label=f'{a0}-{a0 + 60} deg')
    axs[0].axvline(0, c='gray', lw=0.5); axs[0].set_xlabel('radial offset from traced point (L2 vx)'); axs[0].set_ylabel('mean CT'); axs[0].legend(fontsize=7)
    axs[1].scatter(res[ok], pk[ok], s=8); axs[1].set_xlabel('fit smooth residual (windings), sector median'); axs[1].set_ylabel('CT peak offset (vx)')
    fig.tight_layout(); fig.savefig(f'{OUT}/gt_align.png', dpi=80)
except Exception as e:
    print('plot failed', e)
