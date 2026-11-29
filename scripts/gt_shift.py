#!/usr/bin/env python3
"""How much of a PHerc0332 fit's slice-line residual is the traced line sitting off the CT sheet?

    python gt_shift.py --src SRC --data DATA --profiles gt_profiles.npz --out OUT NAME=RUN_DIR [...]

Same line loading, fit evaluation and pooled f025/f05 as diag_slices.py (which reproduces s1_score's slice f025).
Each traced point is moved along the in-slice umbilicus-radial direction (the direction gt_align.py sampled the L2 CT
along, offsets -16..16 vx) and the fit is re-evaluated at the moved points. Variants:
  none       no shift (must equal diag_slices: M6 s1 Vb f025 0.5739)
  sector     shift by the (line, 30-degree sector) peak offset of the mean CT profile (sub-voxel parabola)
  sector_neg the negated sector shift (control: should get worse if 'sector' moves points onto the sheets)
  sector_perm sector shifts permuted among (line, sector) groups (control: same shift sizes, wrong places; 5 draws)
  point      per point: peak of the Gaussian-smoothed (sigma 1 vx) profile within +-4 vx (sub-voxel parabola)
  point_perm per-point shifts permuted within each line (control)
Writes OUT/gt_shift_<NAME>.txt and OUT/gt_shift_<NAME>.npz (per-point shifts and residuals)."""
import argparse, glob, json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--profiles', required=True); ap.add_argument('--step', type=int, default=8)
ap.add_argument('--window', type=int, default=4)
ap.add_argument('--smooth', type=int, nargs='*', default=[], help='running-median lengths (points) of the per-point shifts')
ap.add_argument('--only-smooth', action='store_true', help='skip the sector/point variants')
ap.add_argument('--translations', action='store_true', help='only none/sector + whole-line-set translations fitted to the sector CT peaks (and controls)')
ap.add_argument('--trans-scales', default='', help='with --translations: extra variants t_ct_x<s> = s * t_ct (comma list)')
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

# CT profiles in gt_align.py's point order (sorted json files, line_points[::8] / 4, xyz) -> index by L2 coordinate
G = np.load(a.profiles); offs = G['offs'].astype(float); prof = G['prof'].astype(float); R0 = int(np.argmin(np.abs(offs)))
idx = {}; i0 = 0
for f in sorted(glob.glob(f'{a.data}/slice_lines/PHerc0332_vcslices.volpkg.json/*.json')):
    L = np.array([p['position'] if isinstance(p, dict) else p for p in json.load(open(f))['line_points']], float)[::8] / 4.0
    for k, (x, y, z) in enumerate(L):
        idx[(round(z, 3), round(y, 3), round(x, 3))] = i0 + k
    i0 += len(L)
assert i0 == len(prof), (i0, len(prof))

def parabola_peak(p, j):
    """sub-voxel peak position around integer index j of profile p"""
    if j <= 0 or j >= len(p) - 1:
        return float(offs[j])
    y0, y1, y2 = p[j - 1], p[j], p[j + 1]; d = y0 - 2 * y1 + y2
    return float(offs[j] + (0.5 * (y0 - y2) / d if d < 0 else 0.0))

rng = np.random.default_rng(0)
# per-line geometry and shifts (independent of the fit)
L_info = []
for li, (seq, zyx) in enumerate(lines):
    P = zyx.astype(float)
    k = np.array([idx.get((round(z, 3), round(y, 3), round(x, 3)), -1) for z, y, x in P])
    if (k < 0).any():
        sys.exit(f'line {seq}: {int((k < 0).sum())} points not found in the profile file')
    cx = np.interp(P[:, 0], uz, ux); cy = np.interp(P[:, 0], uz, uy)
    d = np.stack([P[:, 2] - cx, P[:, 1] - cy], 1); d /= np.linalg.norm(d, axis=1, keepdims=True)   # (dx, dy)
    ang = np.degrees(np.arctan2(P[:, 1] - cy, P[:, 2] - cx)) % 360
    pr = prof[k]
    sec = np.full(len(P), np.nan); sec_id = np.full(len(P), -1)
    for a0 in range(0, 360, 30):
        m = (ang >= a0) & (ang < a0 + 30)
        if m.sum() < 30:
            continue
        mp = pr[m].mean(0); sec[m] = parabola_peak(mp, int(np.argmax(mp))); sec_id[m] = a0
    sec = np.where(np.isfinite(sec), sec, 0.0)           # sparse sectors: no shift
    sm = gaussian_filter1d(pr, 1.0, axis=1)
    W_ = a.window; lo, hi = R0 - W_, R0 + W_ + 1
    j = lo + np.argmax(sm[:, lo:hi], axis=1)
    pt = np.array([parabola_peak(sm[i], j[i]) for i in range(len(P))])
    L_info.append(dict(seq=seq, P=P, d=d, sec=sec, sec_id=sec_id, pt=pt))
# controls: permute sector shifts among (line, sector) groups; permute point shifts within each line
groups = [(li, s) for li, inf in enumerate(L_info) for s in sorted(set(inf['sec_id'].tolist())) if s >= 0]
gval = np.array([L_info[li]['sec'][L_info[li]['sec_id'] == s][0] for li, s in groups])
perms = []
for draw in range(5):
    pv = rng.permutation(gval); sh = [np.zeros(len(inf['P'])) for inf in L_info]
    for (li, s), v in zip(groups, pv):
        sh[li][L_info[li]['sec_id'] == s] = v
    perms.append(sh)
variants = {'none': [np.zeros(len(i['P'])) for i in L_info], 'sector': [i['sec'] for i in L_info],
            'sector_neg': [-i['sec'] for i in L_info], 'point': [i['pt'] for i in L_info],
            'point_perm': [rng.permutation(i['pt']) for i in L_info]}
for draw, sh in enumerate(perms):
    variants[f'sector_perm{draw}'] = sh
# along-line running median of the per-point peak offsets (scale k points ~ 2k L2 vx); control: the same smoothed
# series rolled circularly along its line by a random offset (keeps smoothness and sizes, misplaces)
from scipy.ndimage import median_filter
if a.only_smooth:
    variants = {'none': variants['none'], 'sector': variants['sector']}
for k in a.smooth:
    sm_sh = [median_filter(i['pt'], size=k, mode='nearest') for i in L_info]
    variants[f'point_med{k}'] = sm_sh
    for draw in range(3):
        variants[f'point_med{k}_roll{draw}'] = [np.roll(x, int(rng.integers(len(x) // 4, 3 * len(x) // 4))) for x in sm_sh]

# whole-set translations: sector CT peak offset (outward +) modelled as t . d; t fitted by least squares over every point
# (CT only, no fit involved); 'ctz' lets t vary linearly with z. Controls: negated and rotated +-90 degrees.
trans = {}
if a.translations:
    variants = {'none': variants['none'], 'sector': variants['sector']}
    Dall = np.concatenate([i['d'] for i in L_info]); Sall = np.concatenate([i['sec'] for i in L_info])
    Zall = np.concatenate([i['P'][:, 0] for i in L_info]); ok = Sall != 0
    tg, *_ = np.linalg.lstsq(Dall[ok], Sall[ok], rcond=None)
    zz = ((Zall - 3000.0) / 1000.0)[:, None]
    tz, *_ = np.linalg.lstsq(np.concatenate([Dall, Dall * zz], 1)[ok], Sall[ok], rcond=None)
    rot = lambda v, s: np.array([-s * v[1], s * v[0]])
    trans = {'t_ct': (tg, np.zeros(2)), 't_ct_neg': (-tg, np.zeros(2)), 't_ct_rot+90': (rot(tg, 1), np.zeros(2)),
             't_ct_rot-90': (rot(tg, -1), np.zeros(2)), 't_ct_z': (tz[:2], tz[2:])}
    for sc_ in [float(v) for v in a.trans_scales.split(',') if v]:
        trans[f't_ct_x{sc_:g}'] = (sc_ * tg, np.zeros(2))
    print(f'translation fitted to sector CT peaks: t = ({tg[0]:+.3f}, {tg[1]:+.3f}) L2 vx (x, y); z-linear: '
          f't(z) = ({tz[0]:+.3f}, {tz[1]:+.3f}) + ({tz[2]:+.3f}, {tz[3]:+.3f}) * (z - 3000) / 1000', flush=True)
    for vn, (t0_, t1_) in trans.items():
        variants[vn] = None

for spec in a.runs:
    name, run = spec.split('=', 1)
    out = open(f'{a.out}/gt_shift_{name}.txt', 'w')
    def log(*x):
        s = ' '.join(str(v) for v in x); print(s, flush=True); out.write(s + '\n'); out.flush()
    ck = load_checkpoint_cpu(f'{run}/checkpoint_fitted.ckpt'); cfg = fsc._checkpoint_config(ck)
    z0, z1 = ck['z_begin'], ck['z_end']
    m = fsc._build_model(ck, cfg, fsc.Path(umb), torch.device('cpu'))
    t = m.get_slice_to_spiral_transform(); dr = float(m.get_dr_per_winding().detach())
    def winding(P):
        with torch.inference_mode():
            sp = torch.cat([t(torch.tensor(P[i:i + 20000], dtype=torch.float32)) for i in range(0, len(P), 20000)])
        th = sample_spiral.get_theta(sp[:, 1:])
        theta, radius = th[0].numpy(), torch.linalg.norm(th[1], dim=-1).numpy()
        return (radius - np.unwrap(theta) / (2 * np.pi) * dr) / dr
    log(f'== {name}: {run} dr={dr:.3f} z=[{z0},{z1}) window +-{a.window} vx smooth {a.smooth}')
    keep = {}
    for vname, shifts in variants.items():
        allres = []; per_line = []; allsh = []; allok = []
        for inf, sh in zip(L_info, shifts if shifts is not None else [None] * len(L_info)):
            P = inf['P']; s = (P[:, 0] >= z0 + 2) & (P[:, 0] < z1 - 2)
            if s.sum() < 200:
                continue
            Q = P[s].copy()
            if shifts is None:                                   # whole-set translation (x, y), optionally z-linear
                t0_, t1_ = trans[vname]; zq = (Q[:, 0] - 3000.0) / 1000.0
                tx = t0_[0] + t1_[0] * zq; ty = t0_[1] + t1_[1] * zq
                Q[:, 2] += tx; Q[:, 1] += ty
                shs_ = tx * inf['d'][s, 0] + ty * inf['d'][s, 1]
            else:
                Q[:, 2] += sh[s] * inf['d'][s, 0]; Q[:, 1] += sh[s] * inf['d'][s, 1]
                shs_ = sh[s]
            W = winding(Q); res = W - np.median(W); ok = np.abs(res) <= 3
            allres.append(res[ok]); allsh.append(shs_); allok.append(ok); per_line.append(np.mean(np.abs(res[ok]) < 0.25))
        r = np.abs(np.concatenate(allres)); shs = np.concatenate(allsh)
        log(f'   {vname:18s} f025 {np.mean(r < 0.25):.4f}  f05 {np.mean(r < 0.5):.4f}  med|res| {np.median(r):.3f}  '
            f'shift mean {shs.mean():+.2f} |shift| mean {np.abs(shs).mean():.2f} vx  points {len(r)}  lines {len(per_line)}')
        if vname in ('none', 'sector', 'point', 't_ct', 't_ct_z'):
            keep[f'res_{vname}'] = np.concatenate(allres); keep[f'shift_{vname}'] = shs; keep[f'ok_{vname}'] = np.concatenate(allok)
    np.savez_compressed(f'{a.out}/gt_shift_{name}.npz', **keep)
