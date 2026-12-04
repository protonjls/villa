#!/usr/bin/env python3
"""What do the extra one-winding jumps of a finer-lattice PHerc0332 fit look like on the CT?

    python jump_overlay.py --src SRC --data DATA --out OUT --a NAME=RUN_DIR --b NAME=RUN_DIR [--n 12] [--seed 0]

RUN_DIR holds checkpoint_fitted.ckpt; OUT already holds points_<NAME>.npz for both (diag_slices.py, same SRC/DATA).
A jump = neighbouring scored line points (step 8) whose fitted winding W differs by > 0.5 (as diag_slices counts it).
Jumps of B with no jump of A on the same line within MATCH L2 voxels are 'B-only' (and vice versa).
For a random sample of B-only jumps (at most one per line first), draws the public CT (level 1 of the 2.399 um
masked zarr) at the jump's slice, the published slice-line points (red), and each fit's sheets (contours where
W - median_line(W) is an integer: A yellow, B cyan), side by side. Writes OUT/jumps_<A>_vs_<B>.tsv,
OUT/jump_sites_<k>.png and appends counts to OUT/summary.txt."""
import argparse, json, os, sys, urllib.error, urllib.request
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--a', required=True); ap.add_argument('--b', required=True)
ap.add_argument('--n', type=int, default=12); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--match', type=float, default=6.0, help='L2 voxels')
ap.add_argument('--half', type=float, default=40.0, help='half window, L2 voxels')
a = ap.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, f'{a.src}/work'); sys.path.insert(0, f'{a.src}/spiral-fitting')
import torch
torch.set_num_threads(min(8, os.cpu_count() or 1))
import flatten_spiral_checkpoint as fsc, sample_spiral
from checkpoint_io import load_checkpoint_cpu
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

umb = f'{a.data}/umbilicus/umbilicus.json'
summary = open(f'{a.out}/summary.txt', 'a')
def log(*x):
    s = ' '.join(str(v) for v in x); print(s, flush=True); summary.write(s + '\n'); summary.flush()

def load(spec):
    name, run = spec.split('=', 1)
    ck = load_checkpoint_cpu(f'{run}/checkpoint_fitted.ckpt'); cfg = fsc._checkpoint_config(ck)
    m = fsc._build_model(ck, cfg, fsc.Path(umb), torch.device('cpu'))
    P = dict(np.load(f'{a.out}/points_{name}.npz'))
    return dict(name=name, t=m.get_slice_to_spiral_transform(), dr=float(m.get_dr_per_winding().detach()), P=P)

def jumps(M):
    P = M['P']; out = []; med = {}
    for li in np.unique(P['line']):
        allm = P['line'] == li
        med[int(li)] = float(np.median(P['W'][allm]))
        idx = np.flatnonzero(allm & P['scored'].astype(bool))
        W = P['W'][idx]
        for j in np.flatnonzero(np.abs(np.diff(W)) > 0.5):
            i0, i1 = idx[j], idx[j + 1]
            out.append(dict(line=int(li), z=(P['z'][i0] + P['z'][i1]) / 2, y=(P['y'][i0] + P['y'][i1]) / 2,
                            x=(P['x'][i0] + P['x'][i1]) / 2, dW=float(W[j + 1] - W[j]), r_umb=float(P['r_umb'][i0])))
    return out, med

A, B = load(a.a), load(a.b)
JA, medA = jumps(A); JB, medB = jumps(B)
def nearest(j, J):
    d = [np.hypot(j['y'] - k['y'], j['x'] - k['x']) for k in J if k['line'] == j['line']]
    return min(d) if d else np.inf
for j in JB: j['dA'] = nearest(j, JA)
for j in JA: j['dB'] = nearest(j, JB)
bonly = [j for j in JB if j['dA'] > a.match]; aonly = [j for j in JA if j['dB'] > a.match]
nA = int(A['P']['scored'].sum()); nB = int(B['P']['scored'].sum())
log(f'== jumps {A["name"]} vs {B["name"]} (match {a.match} L2 vx): {A["name"]} {len(JA)} ({1000 * len(JA) / nA:.2f}/1k), '
    f'{B["name"]} {len(JB)} ({1000 * len(JB) / nB:.2f}/1k); {B["name"]}-only {len(bonly)}, {A["name"]}-only {len(aonly)}, '
    f'{B["name"]} jumps near an {A["name"]} jump {len(JB) - len(bonly)}')
for lab, J in ((f'{B["name"]}-only', bonly), (f'{A["name"]}-only', aonly)):
    if J:
        r = np.array([j['r_umb'] for j in J])
        log(f'   {lab}: umbilicus radius median {np.median(r):.0f} L2 vx (p10 {np.percentile(r, 10):.0f}, p90 {np.percentile(r, 90):.0f}); '
            f'lines with any {len(set(j["line"] for j in J))}')
with open(f'{a.out}/jumps_{A["name"]}_vs_{B["name"]}.tsv', 'w') as f:
    f.write('fit\tline\tz\ty\tx\tdW\tr_umb\tnearest_other_jump_L2vx\n')
    for nm, J, key in ((A['name'], JA, 'dB'), (B['name'], JB, 'dA')):
        for j in J:
            f.write(f'{nm}\t{j["line"]}\t{j["z"]:.1f}\t{j["y"]:.1f}\t{j["x"]:.1f}\t{j["dW"]:+.2f}\t{j["r_umb"]:.0f}\t{j[key]:.1f}\n')

# sample: random order, at most one per line first, then fill
rng = np.random.default_rng(a.seed); order = rng.permutation(len(bonly)); seen = set(); pick = []
for i in order:
    if bonly[i]['line'] not in seen: pick.append(bonly[i]); seen.add(bonly[i]['line'])
for i in order:
    if len(pick) >= a.n: break
    if bonly[i] not in pick: pick.append(bonly[i])
pick = pick[:a.n]

URL = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/1'
C = 128; LV = 2.0
cache = {}
def chunk(k):
    if k not in cache:
        try:
            b = np.frombuffer(urllib.request.urlopen(f'{URL}/{k[0]}/{k[1]}/{k[2]}', timeout=120).read(), np.uint8)
            cache[k] = b.reshape(C, C, C) if b.size == C ** 3 else np.zeros((C, C, C), np.uint8)
        except urllib.error.HTTPError:
            cache[k] = np.zeros((C, C, C), np.uint8)
    return cache[k]
def slice_l1(z, y0, y1, x0, x1):
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for yc in range(y0 // C, (y1 - 1) // C + 1):
        for xc in range(x0 // C, (x1 - 1) // C + 1):
            s = chunk((z // C, yc, xc))[z % C]
            ya, yb = max(y0, yc * C), min(y1, (yc + 1) * C); xa, xb = max(x0, xc * C), min(x1, (xc + 1) * C)
            out[ya - y0:yb - y0, xa - x0:xb - x0] = s[ya - yc * C:yb - yc * C, xa - xc * C:xb - xc * C]
    return out

def phase(M, z, ys, xs, c):
    Y, X = np.meshgrid(ys, xs, indexing='ij')
    P = np.stack([np.full(Y.size, z), Y.ravel(), X.ravel()], 1).astype(np.float32)
    with torch.inference_mode():
        sp = M['t'](torch.from_numpy(P))
    th = sample_spiral.get_theta(sp[:, 1:])
    theta, radius = th[0].numpy(), torch.linalg.norm(th[1], dim=-1).numpy()
    W = (radius - theta / (2 * np.pi) * M['dr']) / M['dr']
    ph = 2 * np.pi * (W - c)
    s = np.sin(ph); s[np.cos(ph) < 0] = np.nan          # zero crossings of sin with cos > 0 = integer offsets = sheets
    return s.reshape(Y.shape)

PB = B['P']; H = a.half; per = 4
for page in range(0, len(pick), per):
    sites = pick[page:page + per]
    fig, axs = plt.subplots(len(sites), 2, figsize=(12.4, 6.2 * len(sites)), squeeze=False)
    for row, j in zip(axs, sites):
        zl = int(round(j['z'] * LV)); x0, y0 = int((j['x'] - H) * LV), int((j['y'] - H) * LV); n = int(2 * H * LV)
        img = slice_l1(zl, y0, y0 + n, x0, x0 + n)
        ext = [x0 / LV, (x0 + n) / LV, (y0 + n) / LV, y0 / LV]
        ys = np.arange(y0, y0 + n, 1.0) / LV; xs = np.arange(x0, x0 + n, 1.0) / LV
        lm = (PB['line'] == j['line']) & (np.abs(PB['y'] - j['y']) < H) & (np.abs(PB['x'] - j['x']) < H)
        for ax, M, med, col in ((row[0], A, medA, 'yellow'), (row[1], B, medB, 'cyan')):
            ax.imshow(img, cmap='gray', extent=ext, interpolation='nearest')
            ax.contour(xs, ys, phase(M, zl / LV, ys, xs, med[j['line']] % 1.0), levels=[0.0], colors=col, linewidths=0.9)
            ax.plot(PB['x'][lm], PB['y'][lm], '.', ms=2.5, color='red')
            ax.plot([j['x']], [j['y']], 'o', mfc='none', mec='magenta', ms=14, mew=1.5)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            ax.set_title(f'{M["name"]} sheets; line {B["P"]["seqs"][j["line"]]} z(L2) {j["z"]:.0f}, centre ({j["x"]:.0f}, {j["y"]:.0f}), '
                         f'r_umb {j["r_umb"]:.0f}', fontsize=8)
            ax.set_xlabel('x (L2 voxels)'); ax.set_ylabel('y (L2 voxels)')
    steps = ', '.join('%+.1f' % s['dW'] for s in sites)
    fig.suptitle(f'{B["name"]}-only jumps (magenta circle; {B["name"]} winding steps {steps}). '
                 f'Red: published slice line. Contours: sheets of the line\'s winding phase.', fontsize=9)
    fig.tight_layout(); fig.savefig(f'{a.out}/jump_sites_{page // per + 1}.png', dpi=80); plt.close(fig)
log(f'   drew {len(pick)} {B["name"]}-only sites in {(len(pick) + per - 1) // per} pages; CT chunks read {len(cache)}')
