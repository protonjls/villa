#!/usr/bin/env python3
"""Where a PHerc0332 fit still misses the (translation-corrected) slice lines: CT crop + line + fit sheet contours.

    python gt_fitcontour.py --src SRC --data DATA --ckpt CKPT --out OUT [--tx -0.50 --ty -1.86] [--n 8] [--seed 0]

Loads the fit like diag_slices.py (frozen tree SRC, slice_eval.load_lines step 2, L2 zyx), moves every line point by
(tx, ty) L2 voxels, computes the per-point winding residual res = W - median(W) per line, and splits it into a
long-scale part (running median over 0.04 revolution) and the short-scale rest. Picks N windows (80 x 80 L2 voxels)
centred on line points that still fail f025 (|res| >= 0.25), spread over lines, plus N/2 control windows where
|res| < 0.1. Each panel: level-1 CT slice at the point's z (public 2.399 um masked zarr, read over HTTP), the moved
line points within 1 L2 voxel of that z (coloured by res), and the fit's predicted positions of the same sheet
family: contour sin(2 pi (W_grid - W0)) = 0 where cos(...) > 0, W0 = the line's median W (one contour per winding).
Writes OUT/fitcontour_fail_<k>.png, OUT/fitcontour_ctrl_<k>.png, OUT/fitcontour_windows.txt and
OUT/fitcontour_scales.txt (std of the long/short residual parts, f025 with each part alone)."""
import argparse, json, os, sys, urllib.error, urllib.request
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True); ap.add_argument('--data', required=True); ap.add_argument('--ckpt', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--tx', type=float, default=-0.50); ap.add_argument('--ty', type=float, default=-1.86)
ap.add_argument('--n', type=int, default=8); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--step', type=int, default=2)
a = ap.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, f'{a.src}/work'); sys.path.insert(0, f'{a.src}/spiral-fitting')
import torch
torch.set_num_threads(min(8, os.cpu_count() or 1))
import slice_eval as S
import flatten_spiral_checkpoint as fsc, sample_spiral
from checkpoint_io import load_checkpoint_cpu
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

os.makedirs(a.out, exist_ok=True)
fake = os.path.join(a.out, '_D'); os.makedirs(f'{fake}/dataset', exist_ok=True)
umb = f'{a.data}/umbilicus/umbilicus.json'
if not os.path.exists(f'{fake}/dataset/umbilicus.json'):
    os.symlink(umb, f'{fake}/dataset/umbilicus.json')
S.D = fake
lines = S.load_lines(f'{a.data}/slice_lines/PHerc0332_vcslices.volpkg.json', a.step)
u = json.load(open(umb))['control_points']
uz = np.array([p['z'] for p in u]); o = np.argsort(uz); ux = np.array([p['x'] for p in u])[o]; uy = np.array([p['y'] for p in u])[o]; uz = uz[o]

ck = load_checkpoint_cpu(a.ckpt); cfg = fsc._checkpoint_config(ck)
z0f, z1f = ck['z_begin'], ck['z_end']
m = fsc._build_model(ck, cfg, fsc.Path(umb), torch.device('cpu'))
T = m.get_slice_to_spiral_transform(); dr = float(m.get_dr_per_winding().detach())


def spiral_rt(P):                                   # P: (n, 3) L2 zyx -> theta, radius
    with torch.inference_mode():
        sp = torch.cat([T(torch.tensor(P[i:i + 20000], dtype=torch.float32)) for i in range(0, len(P), 20000)])
    th = sample_spiral.get_theta(sp[:, 1:])
    return th[0].numpy().astype(np.float64), torch.linalg.norm(th[1], dim=-1).numpy().astype(np.float64)


def runmed(x, k):
    k = max(1, int(k)) | 1; h = k // 2; xp = np.pad(x, h, mode='edge')
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])


recs = []
for li, (seq, zyx) in enumerate(lines):
    s = (zyx[:, 0] >= z0f + 2) & (zyx[:, 0] < z1f - 2)
    P = zyx[s].copy()
    if len(P) < 200:
        continue
    P[:, 2] += a.tx; P[:, 1] += a.ty
    theta, radius = spiral_rt(P)
    W = (radius - np.unwrap(theta) / (2 * np.pi) * dr) / dr
    W0 = np.median(W); res = W - W0
    ok = np.abs(res) <= 3                            # the scorer's off-model exclusion
    dx = P[:, 2] - np.interp(P[:, 0], uz, ux); dy = P[:, 1] - np.interp(P[:, 0], uz, uy)
    rev = np.unwrap(np.arctan2(dy, dx)) / (2 * np.pi)
    drev = np.median(np.abs(np.diff(rev))) or 1e-4
    long_ = runmed(res, 0.04 / drev)
    recs.append(dict(seq=seq, P=P, res=res, ok=ok, long=long_, W0=W0, rev=rev))

res = np.concatenate([r['res'] for r in recs]); ok = np.concatenate([r['ok'] for r in recs])
lo = np.concatenate([r['long'] for r in recs]); sh = res - lo
with open(f'{a.out}/fitcontour_scales.txt', 'w') as f:
    f.write(f'ckpt {a.ckpt}\nlines moved by ({a.tx:+.2f}, {a.ty:+.2f}) L2 vx; dr {dr:.3f} L2 vx per winding; {len(recs)} lines, {int(ok.sum())} scored points (step {a.step})\n')
    f.write(f'f025 {np.mean(np.abs(res[ok]) < 0.25):.4f}  f05 {np.mean(np.abs(res[ok]) < 0.5):.4f}\n')
    f.write(f'long-scale part (running median over 0.04 rev): std {np.std(lo[ok]):.3f}  f025 alone {np.mean(np.abs(lo[ok]) < 0.25):.4f}\n')
    f.write(f'short-scale part: std {np.std(sh[ok]):.3f}  MAD-std {1.4826 * np.median(np.abs(sh[ok] - np.median(sh[ok]))):.3f}  f025 alone {np.mean(np.abs(sh[ok]) < 0.25):.4f}\n')
    for q in (50, 75, 90, 95, 99):
        f.write(f'  |short| p{q} {np.percentile(np.abs(sh[ok]), q):.3f} winding = {np.percentile(np.abs(sh[ok]), q) * dr:.2f} L2 vx\n')
print(open(f'{a.out}/fitcontour_scales.txt').read(), flush=True)

URL = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/1'
C = 128; LV = 2.0; HW = 40
cache = {}


def chunk(k):
    if k not in cache:
        for att in range(4):
            try:
                b = np.frombuffer(urllib.request.urlopen(f'{URL}/{k[0]}/{k[1]}/{k[2]}', timeout=120).read(), np.uint8)
                cache[k] = b.reshape(C, C, C) if b.size == C ** 3 else np.zeros((C, C, C), np.uint8); break
            except urllib.error.HTTPError:
                cache[k] = np.zeros((C, C, C), np.uint8); break
            except Exception:
                if att == 3: raise
    return cache[k]


def slice_l1(z, y0, y1, x0, x1):
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for yc in range(y0 // C, (y1 - 1) // C + 1):
        for xc in range(x0 // C, (x1 - 1) // C + 1):
            blk = chunk((z // C, yc, xc))[z % C]
            ya, yb = max(y0, yc * C), min(y1, (yc + 1) * C); xa, xb = max(x0, xc * C), min(x1, (xc + 1) * C)
            out[ya - y0:yb - y0, xa - x0:xb - x0] = blk[ya - yc * C:yb - yc * C, xa - xc * C:xb - xc * C]
    return out


rng = np.random.default_rng(a.seed)


def pick(cond, n):
    out = []; used = set()
    order = rng.permutation(len(recs))
    for rnd in range(4):
        for li in order:
            if len(out) >= n: return out
            r = recs[li]
            c = np.flatnonzero(cond(r) & r['ok'])
            if len(c) == 0 or (li in used and rnd == 0): continue
            i = int(rng.choice(c))
            if any(np.hypot(*(r['P'][i, 1:] - recs[l2]['P'][j2, 1:])) < 2 * HW for l2, j2 in out): continue
            out.append((li, i)); used.add(li)
    return out


fails = pick(lambda r: np.abs(r['res']) >= 0.25, a.n)
ctrls = pick(lambda r: np.abs(r['res']) < 0.1, max(1, a.n // 2))
wlog = open(f'{a.out}/fitcontour_windows.txt', 'w')
for tag, picks in (('fail', fails), ('ctrl', ctrls)):
    for k0 in range(0, len(picks), 4):
        grp = picks[k0:k0 + 4]
        fig, axs = plt.subplots(1, len(grp), figsize=(6.4 * len(grp), 6.8), squeeze=False); axs = axs[0]
        for ax, (li, i) in zip(axs, grp):
            r = recs[li]; zc, yc, xc = r['P'][i]
            zl = int(round(zc * LV)); x0, y0 = int((xc - HW) * LV), int((yc - HW) * LV); n1 = int(2 * HW * LV)
            img = slice_l1(zl, y0, y0 + n1, x0, x0 + n1)
            gy, gx = np.meshgrid((y0 + np.arange(n1) + 0.5) / LV, (x0 + np.arange(n1) + 0.5) / LV, indexing='ij')
            G = np.stack([np.full(gy.size, zl / LV), gy.ravel(), gx.ravel()], 1)
            th, rad = spiral_rt(G)
            ph = 2 * np.pi * (rad / dr - th / (2 * np.pi) - r['W0'])
            sgrid = np.ma.masked_where(np.cos(ph) < 0, np.sin(ph)).reshape(n1, n1)
            ext = [x0 / LV, (x0 + n1) / LV, (y0 + n1) / LV, y0 / LV]
            ax.imshow(img, cmap='gray', extent=ext, interpolation='nearest')
            ax.contour(gx, gy, sgrid, levels=[0], colors='yellow', linewidths=1.0)
            mk = (np.abs(r['P'][:, 1] - yc) < HW) & (np.abs(r['P'][:, 2] - xc) < HW) & (np.abs(r['P'][:, 0] - zc) < 1.0)
            sc = ax.scatter(r['P'][mk, 2], r['P'][mk, 1], c=np.clip(r['res'][mk], -0.75, 0.75), cmap='coolwarm', vmin=-0.75, vmax=0.75, s=5)
            ax.plot([xc], [yc], 'o', mfc='none', mec='lime', ms=12)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            ax.set_title(f'line {r["seq"]} z{zc:.1f} centre ({xc:.0f},{yc:.0f}) res {r["res"][i]:+.2f} (long {r["long"][i]:+.2f})', fontsize=8)
            ax.set_xlabel('x (L2 voxels)'); ax.set_ylabel('y (L2 voxels)')
            wlog.write(f'{tag} panel {k0 // 4} line {r["seq"]} zyx ({zc:.1f},{yc:.1f},{xc:.1f}) res {r["res"][i]:+.3f} long {r["long"][i]:+.3f} rev {r["rev"][i]:.3f}\n')
        fig.colorbar(sc, ax=list(axs), shrink=0.6, label='line point residual W - median W (windings)')
        fig.suptitle(f'yellow: fit sheet positions of the line\'s winding family (W = W0 mod 1); dots: slice line moved by ({a.tx:+.2f}, {a.ty:+.2f}); CT level 1', fontsize=9)
        fig.savefig(f'{a.out}/fitcontour_{tag}_{k0 // 4}.png', dpi=80); plt.close(fig)
        print(f'wrote fitcontour_{tag}_{k0 // 4}.png', flush=True)
wlog.close()
print('chunks read', len(cache), flush=True)
