#!/usr/bin/env python3
"""Before/after on the CT: where two PHerc0332 fits (A = before, B = after) put the sheets a slice line follows.

    python fitcontour_pair.py --src SRC --data DATA --ckpt-a CKPT_A --ckpt-b CKPT_B --out OUT [--label-a .. --label-b ..]
                              [--tx -0.50 --ty -1.86] [--n 4] [--seed 0] [--step 2]

Same loading, line correction and residual as gt_fitcontour.py (res = W - median W per line, scorer exclusion |res| > 3),
done for both fits on the same line points. Counts, over points scored by both: A fails f025 (|res_A| >= 0.25) and B
passes, the reverse, both fail, both pass. Then picks N windows at random among 'A fails, B passes' points and N among
'B fails, A passes' points (spread over lines, >= 80 L2 vx apart) and draws for each: level-1 CT slice at the point's z
(public 2.399 um masked zarr over HTTP), the corrected line points within 1 L2 voxel of that z, and each fit's sheet
positions for the line's winding family (A yellow, B cyan; contour sin(2 pi (W - W0)) = 0 where cos > 0, W0 = that
fit's median W on the line). Writes OUT/pair_counts.txt, OUT/pair_a_fail_b_pass.png, OUT/pair_b_fail_a_pass.png and
OUT/pair_windows.txt."""
import argparse, json, os, sys, urllib.error, urllib.request
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True); ap.add_argument('--data', required=True)
ap.add_argument('--ckpt-a', required=True); ap.add_argument('--ckpt-b', required=True)
ap.add_argument('--label-a', default='A'); ap.add_argument('--label-b', default='B')
ap.add_argument('--out', required=True); ap.add_argument('--tx', type=float, default=-0.50); ap.add_argument('--ty', type=float, default=-1.86)
ap.add_argument('--n', type=int, default=4); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--step', type=int, default=2)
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


def load(path):
    ck = load_checkpoint_cpu(path); cfg = fsc._checkpoint_config(ck)
    m = fsc._build_model(ck, cfg, fsc.Path(umb), torch.device('cpu'))
    return dict(T=m.get_slice_to_spiral_transform(), dr=float(m.get_dr_per_winding().detach()), z0=ck['z_begin'], z1=ck['z_end'])


def spiral_rt(F, P):
    with torch.inference_mode():
        sp = torch.cat([F['T'](torch.tensor(P[i:i + 20000], dtype=torch.float32)) for i in range(0, len(P), 20000)])
    th = sample_spiral.get_theta(sp[:, 1:])
    return th[0].numpy().astype(np.float64), torch.linalg.norm(th[1], dim=-1).numpy().astype(np.float64)


FA, FB = load(a.ckpt_a), load(a.ckpt_b)
z0f, z1f = max(FA['z0'], FB['z0']), min(FA['z1'], FB['z1'])
recs = []
for seq, zyx in lines:
    s = (zyx[:, 0] >= z0f + 2) & (zyx[:, 0] < z1f - 2)
    P = zyx[s].copy()
    if len(P) < 200:
        continue
    P[:, 2] += a.tx; P[:, 1] += a.ty
    r = dict(seq=seq, P=P)
    for k, F in (('a', FA), ('b', FB)):
        th, rad = spiral_rt(F, P)
        W = (rad - np.unwrap(th) / (2 * np.pi) * F['dr']) / F['dr']
        r['W0' + k] = np.median(W); r['res' + k] = W - r['W0' + k]
    r['ok'] = (np.abs(r['resa']) <= 3) & (np.abs(r['resb']) <= 3)
    recs.append(r)

ok = np.concatenate([r['ok'] for r in recs])
fa = np.concatenate([np.abs(r['resa']) >= 0.25 for r in recs])[ok]; fb = np.concatenate([np.abs(r['resb']) >= 0.25 for r in recs])[ok]
with open(f'{a.out}/pair_counts.txt', 'w') as f:
    f.write(f'A = {a.label_a}: {a.ckpt_a}\nB = {a.label_b}: {a.ckpt_b}\n')
    f.write(f'lines moved by ({a.tx:+.2f}, {a.ty:+.2f}) L2 vx; {len(recs)} lines; {int(ok.sum())} points scored by both (step {a.step})\n')
    f.write(f'f025 A {np.mean(~fa):.4f}  B {np.mean(~fb):.4f}\n')
    f.write(f'A fails, B passes: {int((fa & ~fb).sum())} ({np.mean(fa & ~fb):.4f})\n')
    f.write(f'B fails, A passes: {int((fb & ~fa).sum())} ({np.mean(fb & ~fa):.4f})\n')
    f.write(f'both fail: {int((fa & fb).sum())} ({np.mean(fa & fb):.4f});  both pass: {int((~fa & ~fb).sum())} ({np.mean(~fa & ~fb):.4f})\n')
print(open(f'{a.out}/pair_counts.txt').read(), flush=True)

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


def contour(ax, F, W0, zl, x0, y0, n1, colour):
    gy, gx = np.meshgrid((y0 + np.arange(n1) + 0.5) / LV, (x0 + np.arange(n1) + 0.5) / LV, indexing='ij')
    G = np.stack([np.full(gy.size, zl / LV), gy.ravel(), gx.ravel()], 1)
    th, rad = spiral_rt(F, G)
    ph = 2 * np.pi * (rad / F['dr'] - th / (2 * np.pi) - W0)
    ax.contour(gx, gy, np.ma.masked_where(np.cos(ph) < 0, np.sin(ph)).reshape(n1, n1), levels=[0], colors=colour, linewidths=1.1)


wlog = open(f'{a.out}/pair_windows.txt', 'w')
for tag, cond in (('a_fail_b_pass', lambda r: (np.abs(r['resa']) >= 0.25) & (np.abs(r['resb']) < 0.25)),
                  ('b_fail_a_pass', lambda r: (np.abs(r['resb']) >= 0.25) & (np.abs(r['resa']) < 0.25))):
    picks = pick(cond, a.n)
    if not picks:
        continue
    fig, axs = plt.subplots(1, len(picks), figsize=(6.4 * len(picks), 6.9), squeeze=False); axs = axs[0]
    for ax, (li, i) in zip(axs, picks):
        r = recs[li]; zc, yc, xc = r['P'][i]
        zl = int(round(zc * LV)); x0, y0 = int((xc - HW) * LV), int((yc - HW) * LV); n1 = int(2 * HW * LV)
        img = slice_l1(zl, y0, y0 + n1, x0, x0 + n1)
        ext = [x0 / LV, (x0 + n1) / LV, (y0 + n1) / LV, y0 / LV]
        ax.imshow(img, cmap='gray', extent=ext, interpolation='nearest')
        contour(ax, FA, r['W0a'], zl, x0, y0, n1, 'yellow')
        contour(ax, FB, r['W0b'], zl, x0, y0, n1, 'cyan')
        mk = (np.abs(r['P'][:, 1] - yc) < HW) & (np.abs(r['P'][:, 2] - xc) < HW) & (np.abs(r['P'][:, 0] - zc) < 1.0)
        ax.scatter(r['P'][mk, 2], r['P'][mk, 1], c='magenta', s=4)
        ax.plot([xc], [yc], 'o', mfc='none', mec='lime', ms=12)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_title(f'line {r["seq"]} z{zc:.1f} ({xc:.0f},{yc:.0f}) res {a.label_a} {r["resa"][i]:+.2f} / {a.label_b} {r["resb"][i]:+.2f}', fontsize=8)
        ax.set_xlabel('x (L2 voxels)'); ax.set_ylabel('y (L2 voxels)')
        wlog.write(f'{tag} line {r["seq"]} zyx ({zc:.1f},{yc:.1f},{xc:.1f}) res_a {r["resa"][i]:+.3f} res_b {r["resb"][i]:+.3f}\n')
    fig.suptitle(f'magenta: slice line moved by ({a.tx:+.2f}, {a.ty:+.2f}); sheets of its winding family: yellow {a.label_a}, cyan {a.label_b}; '
                 f'CT level 1; windows picked at random among points where {"A fails and B passes" if tag[0] == "a" else "B fails and A passes"} (f025)', fontsize=9)
    fig.savefig(f'{a.out}/pair_{tag}.png', dpi=80); plt.close(fig)
    print(f'wrote pair_{tag}.png', flush=True)
wlog.close()
print('chunks read', len(cache), flush=True)
