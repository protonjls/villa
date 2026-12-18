#!/usr/bin/env python3
"""Figures for the WSM v3 vs m7 slice-line comparison on PHerc0332 (L2, 9.6 um).

1. strips.png: one whole kit slice line, unrolled. Columns = points along the traced line (in order), rows = offset
   along the line's in-slice normal (-30..30 voxels, outward up). Panels: CT, m7 TTA probability, WSM v3 band.
   The traced sheet is row 0 (red ticks at the margins); cyan dots = where the spacing-16 fit puts this line's winding
   (offset -res*dr). The line is chosen by rule: the line whose fit f025 is closest to the median over the slab's lines.
2. xy.png: XY slice z0 = the chosen line's median z, 512 x 512 voxels centred on the line point nearest z0 at the
   median arc position of the points within 1 voxel of z0; CT / m7 / WSM band, traced points within 1 voxel of z0 red,
   fit positions cyan.
usage: wsm_fig.py --tar fields.tar --check DIR --points points.npz --m7prof profiles.npz --out DIR [--line N]
"""
import argparse, io, json, os, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numcodecs import Blosc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--tar', required=True); ap.add_argument('--check', required=True); ap.add_argument('--points', required=True)
ap.add_argument('--m7prof', required=True); ap.add_argument('--out', required=True); ap.add_argument('--line', type=int, default=None)
ap.add_argument('--half', type=int, default=256)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
CT_URL = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2/{z}/{y}/{x}'
M7_URL = 'https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/predictions/m7_tta_prob_u8/prob_u8.zarr/0.{z}.{y}.{x}'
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
    def __init__(self, url, C, blosc):
        self.url, self.C, self.blosc, self.cache = url, C, blosc, {}

    def fetch(self, k):
        b = get(self.url.format(z=k[0], y=k[1], x=k[2]))
        if b is None:
            return k, None
        arr = np.frombuffer(dec.decode(b) if self.blosc else b, np.uint8)
        return k, arr.reshape(self.C, self.C, self.C)

    def load(self, keys):
        new = [k for k in set(keys) if k not in self.cache]
        with ThreadPoolExecutor(24) as ex:
            for k, arr in ex.map(self.fetch, new):
                self.cache[k] = arr

    def chunk(self, k):
        return self.cache.get(k)


class TarBand:
    """band chunks (128^3, blosc, '.' keys) read straight from the fields tar."""
    def __init__(self, path):
        self.tf = tarfile.open(path); self.C = 128; self.cache = {}
        self.names = {m.name: m for m in self.tf.getmembers()}

    def load(self, keys):
        for k in set(keys):
            if k in self.cache:
                continue
            m = self.names.get(f'fields.zarr/band/{k[0]}.{k[1]}.{k[2]}')
            self.cache[k] = None if m is None else np.frombuffer(dec.decode(self.tf.extractfile(m).read()), np.uint8).reshape(128, 128, 128)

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
    zz = np.full((2 * h, 2 * h), float(z0)); yy, xx = np.meshgrid(np.arange(y0 - h, y0 + h, dtype=float), np.arange(x0 - h, x0 + h, dtype=float), indexing='ij')
    return sample(src, np.stack([zz.ravel(), yy.ravel(), xx.ravel()], 1)).reshape(2 * h, 2 * h)


S = np.load(f'{a.check}/samples.npz'); M = np.load(a.m7prof); D = np.load(a.points)
line, z, y, x = D['line'], D['z'], D['y'], D['x']
dr = float(S['dr']); idx = S['idx']; res = S['res'].astype(float); valid = S['valid']
pos = {int(t): i for i, t in enumerate(M['idx'])}
mrow = np.array([pos[int(t)] for t in idx])
mx, my, p7 = M['mx'][mrow].astype(float), M['my'][mrow].astype(float), M['prof'][mrow].astype(float)
rows = [l.split('\t') for l in open(f'{a.check}/lines.tsv').read().strip().split('\n')[1:]]
f = {int(r[0]): float(r[3]) for r in rows}
med = float(np.median(list(f.values())))
L = a.line if a.line is not None else min(f, key=lambda k: (abs(f[k] - med), k))
sel = np.nonzero((line[idx] == L) & valid)[0]; sel = sel[np.argsort(idx[sel])]
print(f'line {L}: fit f025 {f[L]:.3f} (median over {len(f)} lines {med:.3f}); {len(sel)} points', flush=True)
offs = np.arange(-30, 31, dtype=float)
P = np.empty((len(sel), len(offs), 3))
P[..., 0] = z[idx[sel], None]; P[..., 1] = y[idx[sel], None] + offs[None] * my[sel, None]; P[..., 2] = x[idx[sel], None] + offs[None] * mx[sel, None]
ct = Remote(CT_URL, 128, False)
t0 = time.time(); pct = sample(ct, P.reshape(-1, 3)).reshape(len(sel), len(offs)); print(f'CT profiles in {time.time() - t0:.0f} s', flush=True)
band = S['band'][sel].astype(float); m7 = p7[sel]; ofit = -res[sel] * dr
passfit = np.abs(res[sel]) <= 0.25
info = {'line': int(L), 'fit_f025_line': f[L], 'median_fit_f025_lines': med, 'points': int(len(sel)), 'dr': dr,
        'fit_f025_points': float(passfit.mean())}

nrow = int(np.ceil(len(sel) / 800))
fig, ax = plt.subplots(3 * nrow, 1, figsize=(16, 2.1 * 3 * nrow), squeeze=False)
for r in range(nrow):
    s0, s1 = r * 800, min((r + 1) * 800, len(sel)); n = s1 - s0
    for j, (name, img, cm) in enumerate((('CT', pct, 'gray'), ('m7 TTA surface prob', m7, 'magma'), ('WSM v3 band', band, 'magma'))):
        A = ax[3 * r + j, 0]
        A.imshow(img[s0:s1].T, cmap=cm, aspect='auto', origin='lower', extent=(s0 - 0.5, s0 + n - 0.5, -30.5, 30.5), interpolation='nearest')
        A.axhline(0, color='red', lw=0.6, ls=(0, (4, 6)))
        A.plot(np.arange(s0, s1), ofit[s0:s1], '.', color='cyan', ms=1.2)
        A.set_xlim(s0 - 0.5, s0 + 799.5); A.set_ylim(-30.5, 30.5)
        A.set_ylabel(f'{name}\noffset (vx)', fontsize=7); A.tick_params(labelsize=6)
ax[-1, 0].set_xlabel('point along the traced line', fontsize=8)
fig.suptitle(f'PHerc0332 kit slice line {L} (median z {np.median(z[idx[sel]]):.0f}, L2 9.6 um), unrolled along the line normal. '
             f'Red dashed = traced sheet; cyan = spacing-16 fit (f025 on this line {passfit.mean():.2f})', fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(f'{a.out}/strips_line{L}.png', dpi=110); plt.close(fig)

# XY crop
z0 = int(round(float(np.median(z[idx[sel]]))))
near = sel[np.abs(z[idx[sel]] - z0) <= 1.0]
c = near[len(near) // 2]
cy, cx = int(round(float(y[idx[c]]))), int(round(float(x[idx[c]]))); h = a.half
t0 = time.time()
img_ct = plane(ct, z0, cy, cx, h); img_m7 = plane(Remote(M7_URL, 192, True), z0, cy, cx, h); img_b = plane(TarBand(a.tar), z0, cy, cx, h)
print(f'xy planes in {time.time() - t0:.0f} s', flush=True)
allv = np.nonzero(valid & (np.abs(z[idx] - z0) <= 1.0))[0]
ty, tx = y[idx[allv]] - (cy - h), x[idx[allv]] - (cx - h)
fy, fx = ty + (-res[allv] * dr) * my[allv], tx + (-res[allv] * dr) * mx[allv]
inside = (ty >= 0) & (ty < 2 * h) & (tx >= 0) & (tx < 2 * h)
fig, ax = plt.subplots(1, 3, figsize=(18, 6.3))
for A, (name, img, cm) in zip(ax, (('CT', img_ct, 'gray'), ('m7 TTA surface prob', img_m7, 'magma'), ('WSM v3 band', img_b, 'magma'))):
    A.imshow(img, cmap=cm, origin='upper', interpolation='nearest')
    A.plot(fx[inside], fy[inside], '.', color='cyan', ms=1.5, label='spacing-16 fit')
    A.plot(tx[inside], ty[inside], '.', color='red', ms=1.5, label='traced (|dz| <= 1)')
    A.set_title(name, fontsize=10); A.set_xticks([]); A.set_yticks([])
ax[0].legend(loc='lower left', fontsize=8, markerscale=6)
fig.suptitle(f'PHerc0332 L2 z={z0}, y {cy - h}-{cy + h}, x {cx - h}-{cx + h} (crop centred on line {L} by rule)', fontsize=10)
fig.tight_layout(); fig.savefig(f'{a.out}/xy_z{z0}.png', dpi=100); plt.close(fig)
info.update({'xy_z0': z0, 'xy_centre_yx': [cy, cx], 'xy_half': h, 'xy_traced_points': int(inside.sum())})
json.dump(info, open(f'{a.out}/fig_info.json', 'w'), indent=1); print(json.dumps(info))
