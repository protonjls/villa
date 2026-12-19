#!/usr/bin/env python3
"""B step 3: where does a PHerc0332 spiral fit put the hand-traced slice-line points on the wrong winding?

    python diag_slices.py --src SRC --data DATA --out OUT NAME=RUN_DIR [NAME=RUN_DIR ...]

SRC  = extracted frozen source tree (SRC/spiral-fitting, SRC/work); DATA = the PHerc0332 dataset dir (umbilicus,
slice_lines). Uses the frozen scorer's own line loader and transform (slice_eval.load_lines, step 8, same
exclusions) so the pooled numbers equal s1_score's slice f025 ('all' window, lines with >= 200 inside points).
Per point it records the line, L2 zyx, umbilicus radius/angle, the unwrapped revolution count along the line,
W and the residual res = W - median(W). Writes OUT/points_<NAME>.npz, OUT/lines_<NAME>.tsv, OUT/summary.txt and
plots of res along each line (OUT/res_along_lines_<NAME>.png) and of |res| by umbilicus radius and z."""
import argparse, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--step', type=int, default=8)
ap.add_argument('runs', nargs='+')
a = ap.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, f'{a.src}/work'); sys.path.insert(0, f'{a.src}/spiral-fitting')
import torch
torch.set_num_threads(min(8, os.cpu_count() or 1))
import slice_eval as S
import flatten_spiral_checkpoint as fsc, sample_spiral
from checkpoint_io import load_checkpoint_cpu

os.makedirs(a.out, exist_ok=True)
fake = os.path.join(a.out, '_D'); os.makedirs(f'{fake}/dataset', exist_ok=True)
umb = f'{a.data}/umbilicus/umbilicus.json'
if not os.path.exists(f'{fake}/dataset/umbilicus.json'):
    os.symlink(umb, f'{fake}/dataset/umbilicus.json')
S.D = fake
lines = S.load_lines(f'{a.data}/slice_lines/PHerc0332_vcslices.volpkg.json', a.step)
u = json.load(open(umb))['control_points']
uz = np.array([p['z'] for p in u]); o = np.argsort(uz); ux = np.array([p['x'] for p in u])[o]; uy = np.array([p['y'] for p in u])[o]; uz = uz[o]

summary = open(f'{a.out}/summary.txt', 'a')
def log(*x):
    s = ' '.join(str(v) for v in x); print(s, flush=True); summary.write(s + '\n'); summary.flush()

for spec in a.runs:
    name, run = spec.split('=', 1)
    ck = load_checkpoint_cpu(f'{run}/checkpoint_fitted.ckpt'); cfg = fsc._checkpoint_config(ck)
    z0, z1 = ck['z_begin'], ck['z_end']
    m = fsc._build_model(ck, cfg, fsc.Path(umb), torch.device('cpu'))
    t = m.get_slice_to_spiral_transform(); dr = float(m.get_dr_per_winding().detach())
    rec = {k: [] for k in ['line', 'z', 'y', 'x', 'r_umb', 'rev', 'W', 'res', 'scored']}
    rows = []
    for li, (seq, zyx) in enumerate(lines):
        s = (zyx[:, 0] >= z0 + 2) & (zyx[:, 0] < z1 - 2)
        P = zyx[s]
        if len(P) < 200:
            continue
        with torch.inference_mode():
            sp = torch.cat([t(torch.tensor(P[i:i + 20000], dtype=torch.float32)) for i in range(0, len(P), 20000)])
        th = sample_spiral.get_theta(sp[:, 1:])
        theta, radius = th[0].numpy(), torch.linalg.norm(th[1], dim=-1).numpy()
        W = (radius - np.unwrap(theta) / (2 * np.pi) * dr) / dr
        res = W - np.median(W)
        off = np.abs(res) > 3
        dx = P[:, 2] - np.interp(P[:, 0], uz, ux); dy = P[:, 1] - np.interp(P[:, 0], uz, uy)
        ang = np.unwrap(np.arctan2(dy, dx)); rev = (ang - ang[0]) / (2 * np.pi)
        for k, v in [('line', np.full(len(P), li)), ('z', P[:, 0]), ('y', P[:, 1]), ('x', P[:, 2]), ('r_umb', np.hypot(dx, dy)),
                     ('rev', rev), ('W', W), ('res', res), ('scored', ~off)]:
            rec[k].append(v)
        r = np.abs(res[~off])
        jumps = int(np.sum(np.abs(np.diff(W[~off])) > 0.5))
        rows.append(dict(seq=seq, z=float(P[:, 0].mean()), pts=int((~off).sum()), off=int(off.sum()), f025=float(np.mean(r < 0.25)),
                         f05=float(np.mean(r < 0.5)), jumps=jumps, revs=float(abs(rev[-1] - rev[0])), rmin=float(np.hypot(dx, dy).min()),
                         rmax=float(np.hypot(dx, dy).max()), Wmed=float(np.median(W)), resmin=float(res[~off].min()), resmax=float(res[~off].max())))
    R = {k: np.concatenate(v) for k, v in rec.items()}
    np.savez_compressed(f'{a.out}/points_{name}.npz', dr=dr, z0=z0, z1=z1, seqs=np.array([l[0] for l in lines]), **R)
    with open(f'{a.out}/lines_{name}.tsv', 'w') as f:
        f.write('\t'.join(rows[0]) + '\n')
        for row in rows:
            f.write('\t'.join(f'{v:.4f}' if isinstance(v, float) else str(v) for v in row.values()) + '\n')
    sc = R['scored']; ar = np.abs(R['res'][sc])
    log(f'== {name}: {run}  dr={dr:.3f} z=[{z0},{z1})  lines {len(rows)}  points {int(sc.sum())} (+{int((~sc).sum())} off-model)')
    log(f'   f025 {np.mean(ar < 0.25):.4f}  f05 {np.mean(ar < 0.5):.4f}  med {np.median(ar):.3f}  p90 {np.percentile(ar, 90):.3f}  '
        f'jumps/1k {1000 * sum(r["jumps"] for r in rows) / sc.sum():.2f}')
    rr = R['r_umb'][sc]
    edges = [0, 230, 400, 600, 800, 1000, 1200, 1400, 1600, 2000]
    log('   by umbilicus radius (L2 vx): ' + '  '.join(f'[{lo},{hi}) n={int(((rr >= lo) & (rr < hi)).sum())} f025={np.mean(ar[(rr >= lo) & (rr < hi)] < 0.25):.3f} f05={np.mean(ar[(rr >= lo) & (rr < hi)] < 0.5):.3f}'
                                             for lo, hi in zip(edges[:-1], edges[1:]) if ((rr >= lo) & (rr < hi)).sum() > 0))
    zz = R['z'][sc]
    zedges = np.linspace(z0, z1, 9).astype(int)
    log('   by z: ' + '  '.join(f'[{lo},{hi}) n={int(((zz >= lo) & (zz < hi)).sum())} f025={np.mean(ar[(zz >= lo) & (zz < hi)] < 0.25):.3f}'
                               for lo, hi in zip(zedges[:-1], zedges[1:]) if ((zz >= lo) & (zz < hi)).sum() > 0))
    # error shape: share of |res| >= 0.5 points whose residual is near an integer (whole-winding offsets: missing/doubled
    # winding between them and the line median) vs fractional (spacing drift)
    big = ar >= 0.5
    frac = np.abs(np.abs(R['res'][sc][big]) - np.round(np.abs(R['res'][sc][big])))
    log(f'   |res|>=0.5: {int(big.sum())} points; of these within 0.25 of an integer offset {np.mean(frac < 0.25):.3f}; '
        f'offset histogram (rounded res): ' + ' '.join(f'{int(k):+d}:{int(v)}' for k, v in zip(*np.unique(np.round(R['res'][sc][big]), return_counts=True))))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        n = len(rows); cols = 6; rws = (n + cols - 1) // cols
        fig, axs = plt.subplots(rws, cols, figsize=(cols * 3.2, rws * 2.2), squeeze=False)
        lids = sorted(set(R['line'].tolist()))
        for ax, li in zip(axs.flat, lids):
            mk = (R['line'] == li) & sc
            ax.plot(R['rev'][mk], R['res'][mk], '.', ms=1)
            ax.axhline(0.5, c='r', lw=0.5); ax.axhline(-0.5, c='r', lw=0.5); ax.set_ylim(-3, 3)
            ax.set_title(f'{lines[li][0]} z{np.mean(R["z"][mk]):.0f}', fontsize=7); ax.tick_params(labelsize=6)
        for ax in list(axs.flat)[len(lids):]:
            ax.axis('off')
        fig.suptitle(f'{name}: residual W - median(W) (windings) vs revolutions along the line', fontsize=9)
        fig.tight_layout(); fig.savefig(f'{a.out}/res_along_lines_{name}.png', dpi=90); plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        axs[0].scatter(rr, np.clip(R['res'][sc], -3, 3), s=0.3, alpha=0.3); axs[0].set_xlabel('umbilicus radius (L2 vx)'); axs[0].set_ylabel('res')
        axs[1].scatter(zz, np.clip(R['res'][sc], -3, 3), s=0.3, alpha=0.3); axs[1].set_xlabel('z (L2)'); axs[1].set_ylabel('res')
        fig.tight_layout(); fig.savefig(f'{a.out}/res_scatter_{name}.png', dpi=90); plt.close(fig)
    except Exception as e:
        log('   plot failed:', repr(e))
