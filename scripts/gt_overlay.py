#!/usr/bin/env python3
"""CT crops (public 2.399 um masked zarr, level 1 = 2x downsampled) with a PHerc0332 slice line overlaid as published
(red) and moved by a translation (cyan), in windows centred on given L2 (x, y) points of the line.
    tools/b/py.sh tools/b/gt_overlay.py DATA LINE_SEQ TX TY OUT_PNG X1,Y1 [X2,Y2 ...]   (TX, TY, X, Y in L2 voxels)"""
import glob, json, sys, urllib.error, urllib.request
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
DATA, SEQ, TX, TY, OUT = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
CENT = [tuple(map(float, c.split(','))) for c in sys.argv[6:]]
URL = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/1'
C = 128; LV = 2.0                       # level-1 voxels per L2 voxel
f = [p for p in sorted(glob.glob(f'{DATA}/slice_lines/PHerc0332_vcslices.volpkg.json/*.json')) if p.endswith(f'_{SEQ}.json')][0]
L = np.array(json.load(open(f))['line_points'], float) / 4.0          # L2 xyz, every point
cache = {}
def chunk(k):
    if k not in cache:
        try:
            a = np.frombuffer(urllib.request.urlopen(f'{URL}/{k[0]}/{k[1]}/{k[2]}', timeout=120).read(), np.uint8)
            cache[k] = a.reshape(C, C, C) if a.size == C ** 3 else np.zeros((C, C, C), np.uint8)
        except urllib.error.HTTPError:
            cache[k] = np.zeros((C, C, C), np.uint8)
    return cache[k]
def slice_l1(z, y0, y1, x0, x1):
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for yc in range(y0 // C, (y1 - 1) // C + 1):
        for xc in range(x0 // C, (x1 - 1) // C + 1):
            a = chunk((z // C, yc, xc))[z % C]
            ya, yb = max(y0, yc * C), min(y1, (yc + 1) * C); xa, xb = max(x0, xc * C), min(x1, (xc + 1) * C)
            out[ya - y0:yb - y0, xa - x0:xb - x0] = a[ya - yc * C:yb - yc * C, xa - xc * C:xb - xc * C]
    return out
W = 40                                   # half window, L2 voxels
fig, axs = plt.subplots(1, len(CENT), figsize=(6.4 * len(CENT), 6.6), squeeze=False); axs = axs[0]
for ax, (cx, cy) in zip(axs, CENT):
    d = np.hypot(L[:, 0] - cx, L[:, 1] - cy); i = int(np.argmin(d)); z0 = L[i, 2]
    m = (np.abs(L[:, 0] - cx) < W) & (np.abs(L[:, 1] - cy) < W) & (np.abs(L[:, 2] - z0) < 1.0)
    zl = int(round(z0 * LV)); x0, y0 = int((cx - W) * LV), int((cy - W) * LV)
    img = slice_l1(zl, y0, y0 + int(2 * W * LV), x0, x0 + int(2 * W * LV))
    ext = [x0 / LV, (x0 + img.shape[1]) / LV, (y0 + img.shape[0]) / LV, y0 / LV]
    ax.imshow(img, cmap='gray', extent=ext, interpolation='nearest')
    ax.plot(L[m, 0], L[m, 1], '.', ms=2.5, color='red', label='line as published')
    ax.plot(L[m, 0] + TX, L[m, 1] + TY, '.', ms=2.5, color='cyan', label=f'moved by ({TX:+.2f}, {TY:+.2f})')
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_title(f'line {SEQ}, CT level 1 slice z={zl} (L2 z {z0:.1f}), centre L2 ({cx:.0f}, {cy:.0f})', fontsize=9)
    ax.set_xlabel('x (L2 voxels)'); ax.set_ylabel('y (L2 voxels)'); ax.legend(loc='lower right', fontsize=8)
fig.tight_layout(); fig.savefig(OUT, dpi=90)
print('chunks read', len(cache))
