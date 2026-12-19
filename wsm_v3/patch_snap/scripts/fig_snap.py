#!/usr/bin/env python3
"""Before/after figures for the patch snap (kit patches moved onto winding surface model v3 band ridges) on PHerc0332.

Inputs: diag points of two fits of the same traced slice lines (BASE = no snap, SNAP = patch snap; same traced points,
checked), the WSM v3 band tar of the region, the umbilicus. Fit position of a traced point's winding: offset
o = -res * dr along the point's outward in-slice normal (normal from the line tangent, flipped away from the umbilicus;
first order, as in surface_snap_check.py).

1. lines.png: per-line f025 (share |res| < 0.25) BASE vs SNAP for every scored line (all lines, no selection).
2. strips.png: three lines chosen by rule (per-line f025 gain closest to the 25th / 50th / 75th percentile of the
   gains, lines with >= 400 scored points), the middle SEG points of each, unrolled along the normal (-30..30 vx):
   CT and WSM v3 band; red dashed = traced sheet, cyan = BASE fit, yellow = SNAP fit.
3. xy_z<z>.png: XY crop (2*half px) at the median-gain line's median z, centred on its middle point at that z;
   CT / WSM band; traced points of all lines within 1 voxel of z red, BASE cyan, SNAP yellow.
usage: fig_snap.py --base NAME=points.npz --snap NAME=points.npz --tar band.tar --umb umbilicus.json --out DIR
"""
import argparse, json, os, tarfile, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numcodecs import Blosc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--snap', required=True); ap.add_argument('--tar', required=True)
ap.add_argument('--umb', required=True); ap.add_argument('--out', required=True); ap.add_argument('--half', type=int, default=96); ap.add_argument('--seg', type=int, default=300)
ap.add_argument('--title', default='')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
CT_URL = ('https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/volumes/'
          '20251211183505-2.399um-0.2m-78keV-masked.zarr/2/{z}/{y}/{x}')
dec = Blosc()


def get(url):
    for t in range(4):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            if t == 3: raise
        except Exception:
            if t == 3: raise
        time.sleep(2 * (t + 1))


class Remote:
    def __init__(self, url, C):
        self.url, self.C, self.cache = url, C, {}

    def fetch(self, k):
        b = get(self.url.format(z=k[0], y=k[1], x=k[2]))
        return k, (None if b is None else np.frombuffer(b, np.uint8).reshape(self.C, self.C, self.C))

    def load(self, keys):
        new = [k for k in set(keys) if k not in self.cache]
        with ThreadPoolExecutor(24) as ex:
            for k, arr in ex.map(self.fetch, new):
                self.cache[k] = arr

    def chunk(self, k):
        return self.cache.get(k)


class TarBand:
    """band chunks (128^3, blosc, '.' keys, global L2 zyx) read straight from the band tar."""
    def __init__(self, path):
        self.tf = tarfile.open(path); self.C = 128; self.cache = {}
        self.names = {m.name: m for m in self.tf.getmembers()}

    def load(self, keys):
        for k in set(keys):
            if k in self.cache:
                continue
            m = self.names.get(f'fields.zarr/band/{k[0]}.{k[1]}.{k[2]}')
            self.cache[k] = None if m is None else np.frombuffer(
                dec.decode(self.tf.extractfile(m).read()), np.uint8).reshape(128, 128, 128)

    def chunk(self, k):
        return self.cache.get(k)


def sample(src, P):
    """trilinear sample at L2 zyx points P (n, 3); missing chunks read as 0."""
    C = src.C
    f0 = np.floor(P).astype(np.int64)
    keys = set()
    for d in np.ndindex(2, 2, 2):
        keys |= set(map(tuple, np.unique((f0 + np.array(d)) // C, axis=0).tolist()))
    src.load(keys)
    acc = np.zeros(len(P))
    for d in np.ndindex(2, 2, 2):
        I = f0 + np.array(d); w = np.prod(1 - np.abs(P - I), axis=1)
        K = I // C; L = I - K * C
        lin = (K[:, 0] * 100000 + K[:, 1]) * 100000 + K[:, 2]
        order = np.argsort(lin, kind='stable'); ls = lin[order]
        st = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]]); en = np.r_[st[1:], len(ls)]
        v = np.zeros(len(P))
        for s0, s1 in zip(st, en):
            idx = order[s0:s1]; c = src.chunk(tuple(int(t) for t in K[idx[0]]))
            if c is not None:
                v[idx] = c[L[idx, 0], L[idx, 1], L[idx, 2]]
        acc += w * v
    return acc


def plane(src, z0, y0, x0, h):
    yy, xx = np.meshgrid(np.arange(y0 - h, y0 + h, dtype=float), np.arange(x0 - h, x0 + h, dtype=float), indexing='ij')
    zz = np.full_like(yy, float(z0))
    return sample(src, np.stack([zz.ravel(), yy.ravel(), xx.ravel()], 1)).reshape(2 * h, 2 * h)


def load(spec):
    name, path = spec.split('=', 1)
    return name, np.load(path)


nb, B = load(a.base); ns, S = load(a.snap)
for k in ('line', 'z', 'y', 'x'):
    assert np.array_equal(B[k], S[k]), f'traced points differ in {k}'
line, z, y, x = B['line'], B['z'], B['y'], B['x']
rb, rs = B['res'].astype(float), S['res'].astype(float); drb, drs = float(B['dr']), float(S['dr'])
sc = B['scored'] & S['scored']
u = json.load(open(a.umb))['control_points']
uz = np.array([p['z'] for p in u]); o = np.argsort(uz)
ux = np.array([p['x'] for p in u])[o]; uy = np.array([p['y'] for p in u])[o]; uz = uz[o]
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

f = lambda r: float((np.abs(r) < 0.25).mean())
per = []
for li in np.unique(line[use]):
    k = use & (line == li)
    per.append((int(li), int(k.sum()), f(rb[k]), f(rs[k])))
per = np.array(per, dtype=float)
info = {'base': a.base, 'snap': a.snap, 'lines': len(per), 'points': int(use.sum()),
        'f025_base': f(rb[use]), 'f025_snap': f(rs[use]), 'lines_snap_better': int((per[:, 3] > per[:, 2]).sum()),
        'lines_equal': int((per[:, 3] == per[:, 2]).sum())}

# 1. per-line scatter
fig, A = plt.subplots(figsize=(5.2, 5))
A.scatter(per[:, 2], per[:, 3], s=np.clip(per[:, 1] / 60, 6, 60), c='tab:blue', alpha=0.8)
lo, hi = per[:, 2:].min() - 0.03, per[:, 2:].max() + 0.03
A.plot([lo, hi], [lo, hi], 'k--', lw=0.8)
A.set_xlim(lo, hi); A.set_ylim(lo, hi); A.set_aspect('equal')
A.set_xlabel(f'{nb}: line f025', fontsize=9); A.set_ylabel(f'{ns}: line f025', fontsize=9)
A.set_title(f'{a.title}\nall {len(per)} traced slice lines: {info["lines_snap_better"]} above the diagonal\n'
            f'pooled f025 {info["f025_base"]:.4f} -> {info["f025_snap"]:.4f} (marker size ~ points)', fontsize=8)
fig.tight_layout(); fig.savefig(f'{a.out}/lines.png', dpi=120); plt.close(fig)

# 2. strips of three lines chosen by rule
gain = per[:, 3] - per[:, 2]
elig = per[:, 1] >= 400
chosen = []
for q in (25, 50, 75):
    t = np.percentile(gain[elig], q)
    cand = [(abs(gain[i] - t), per[i, 0]) for i in np.nonzero(elig)[0] if int(per[i, 0]) not in chosen]
    chosen.append(int(min(cand)[1]))
info['strip_lines'] = chosen
ct = Remote(CT_URL, 128); band = TarBand(a.tar)
offs = np.arange(-30, 31, dtype=float)
fig, ax = plt.subplots(2 * len(chosen), 1, figsize=(16, 2.2 * 2 * len(chosen)), squeeze=False)
for r, L in enumerate(chosen):
    sel = np.nonzero(use & (line == L))[0]
    m0 = max(0, len(sel) // 2 - a.seg // 2); sel = sel[m0:m0 + a.seg]
    P = np.empty((len(sel), len(offs), 3))
    P[..., 0] = z[sel, None]; P[..., 1] = y[sel, None] + offs[None] * my[sel, None]
    P[..., 2] = x[sel, None] + offs[None] * mx[sel, None]
    t0 = time.time()
    img_ct = sample(ct, P.reshape(-1, 3)).reshape(len(sel), len(offs))
    img_b = sample(band, P.reshape(-1, 3)).reshape(len(sel), len(offs))
    print(f'line {L}: {len(sel)} points, profiles in {time.time() - t0:.0f} s', flush=True)
    ob, osn = -rb[sel] * drb, -rs[sel] * drs
    k = (line == L) & use
    for j, (name, img, cm) in enumerate((('CT', img_ct, 'gray'), ('WSM v3 band', img_b, 'magma'))):
        A = ax[2 * r + j, 0]; n = len(sel)
        A.imshow(img.T, cmap=cm, aspect='auto', origin='lower', extent=(-0.5, n - 0.5, -30.5, 30.5), interpolation='nearest')
        A.axhline(0, color='red', lw=0.7, ls=(0, (4, 6)))
        A.plot(np.arange(n), ob, '.', color='cyan', ms=3)
        A.plot(np.arange(n), osn, '.', color='yellow', ms=3)
        A.set_xlim(-0.5, n - 0.5); A.set_ylim(-30.5, 30.5)
        A.set_ylabel(f'{name}\noffset (vx)', fontsize=7); A.tick_params(labelsize=6)
        if j == 0:
            A.set_title(f'line {L} (median z {np.median(z[sel]):.0f}), points {m0}-{m0 + n - 1} of {int(k.sum())}: '
                        f'line f025 {nb} {f(rb[k]):.2f} (cyan) -> {ns} {f(rs[k]):.2f} (yellow)', fontsize=8)
ax[-1, 0].set_xlabel('point along the traced line', fontsize=8)
fig.suptitle(f'{a.title} -- PHerc0332 slice lines unrolled along the line normal (L2, 9.6 um). Lines at the 25th/50th/75th '
             f'percentile of the per-line f025 gain. Red dashed = traced sheet.', fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(f'{a.out}/strips.png', dpi=110); plt.close(fig)

# 3. XY crop at the median-gain line
L = chosen[1]
sel = np.nonzero(use & (line == L))[0]
z0 = int(round(float(np.median(z[sel]))))
near = sel[np.abs(z[sel] - z0) <= 1.0]
c = near[len(near) // 2]
cy, cx = int(round(float(y[c]))), int(round(float(x[c]))); h = a.half
t0 = time.time()
img_ct = plane(ct, z0, cy, cx, h); img_b = plane(band, z0, cy, cx, h)
print(f'xy planes in {time.time() - t0:.0f} s', flush=True)
allv = np.nonzero(use & (np.abs(z - z0) <= 1.0))[0]
ty, tx = y[allv] - (cy - h), x[allv] - (cx - h)
by, bx = ty - rb[allv] * drb * my[allv], tx - rb[allv] * drb * mx[allv]
sy, sx = ty - rs[allv] * drs * my[allv], tx - rs[allv] * drs * mx[allv]
ins = (ty >= 0) & (ty < 2 * h) & (tx >= 0) & (tx < 2 * h)
fig, ax = plt.subplots(1, 2, figsize=(13, 6.6))
for A, (name, img, cm) in zip(ax, (('CT', img_ct, 'gray'), ('WSM v3 band', img_b, 'magma'))):
    A.imshow(img, cmap=cm, origin='upper', interpolation='nearest')
    A.plot(tx[ins], ty[ins], 'o', color='red', ms=4, mfc='none', mew=1.0, label='traced (|dz| <= 1)')
    A.plot(bx[ins], by[ins], '.', color='cyan', ms=5, label=f'{nb} fit')
    A.plot(sx[ins], sy[ins], '.', color='yellow', ms=5, label=f'{ns} fit')
    A.set_title(name, fontsize=10); A.set_xticks([]); A.set_yticks([])
ax[0].legend(loc='lower left', fontsize=8, markerscale=6)
fig.suptitle(f'{a.title} -- PHerc0332 L2 z={z0}, y {cy - h}-{cy + h}, x {cx - h}-{cx + h} (centred on line {L} by rule)',
             fontsize=10)
fig.tight_layout(); fig.savefig(f'{a.out}/xy_z{z0}.png', dpi=100); plt.close(fig)
info.update({'xy_z0': z0, 'xy_centre_yx': [cy, cx], 'xy_half': h, 'xy_traced_points': int(ins.sum()),
             'per_line': [[int(p[0]), int(p[1]), round(p[2], 4), round(p[3], 4)] for p in per]})
json.dump(info, open(f'{a.out}/fig_info.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in info.items() if k != 'per_line'}))
