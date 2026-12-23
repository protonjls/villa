#!/usr/bin/env python3
"""CT profile across the fitted windings of finished spiral-fit checkpoints (PHerc0332, or PHercParis4 with --scroll p4);
plans and rules in doc/research/ct_profile/PLAN.md and doc/research/paris4/PLAN.md. Run inside villa's spiral-fitting env (cwd = spiral-fitting).
usage: ct_profile.py --umb umbilicus.json --out DIR [--smoke] NAME=ckpt ..."""
import argparse, json, os, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.getcwd())
import flatten_spiral_checkpoint as fsc
from checkpoint_io import load_checkpoint_cpu
from sample_spiral import get_theta

ap = argparse.ArgumentParser()
ap.add_argument('--umb', required=True); ap.add_argument('--out', required=True); ap.add_argument('--smoke', action='store_true')
ap.add_argument('--inv-max', type=float, default=0., help='drop points whose forward(inverse) error exceeds this (voxels); 0 = keep all')
ap.add_argument('--pictures', help='pictures.json of an earlier run: redraw those places')
ap.add_argument('--scroll', default='0332', choices=('0332', 'p4')); ap.add_argument('--labels', default='without the patch snap|with the patch snap'); ap.add_argument('--base', default='N16'); ap.add_argument('--snap', default='S16A'); ap.add_argument('arms', nargs='+')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
torch.set_grad_enabled(False)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
URL = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/' + {'0332': 'PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/', 'p4': 'PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/'}[a.scroll]
SHAPE = {'0332': {2: (8398, 3941, 3941), 1: (16796, 7881, 7881)}, 'p4': {2: (18946, 8174, 8174), 1: (37892, 16347, 16347)}}[a.scroll]
SP, H, KW = 8.0, 12, 10
W0, W1, GW = 5, 60, 5
SLABS = list(range(6, 67, 5)); WS = list(range(W0, W1 + 1)); TR = (1653, 4542); D0 = 19.6; WTOP = 62
if a.scroll == 'p4': SLABS = list(range(110, 125, 2)); WS = list(range(10, 120, 2)); GW = 10; TR = (0, 10**9); D0 = 20.; WTOP = 126  # all of it above WSM's training cut
if a.smoke: SLABS = [SLABS[len(SLABS) // 4]]; WS = list(range(30, 35))
logf = open(f'{a.out}/log.txt', 'a')
def log(*x):
    s = ' '.join(str(v) for v in x); print(s, flush=True); logf.write(s + '\n'); logf.flush()

def get(url):
    for t in range(5):
        try: return urllib.request.urlopen(url, timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None   # chunk not stored: masked, reads 0
            if t == 4: raise
        except Exception:
            if t == 4: raise
        time.sleep(2 * (t + 1))
nget = [0, 0]
def chunk(l, k):
    b = get(f'{URL}{l}/{k[0]}/{k[1]}/{k[2]}'); nget[0] += 1
    if b is None: nget[1] += 1; return k, None
    return k, np.frombuffer(b, np.uint8).reshape(128, 128, 128)

def slab(c):
    n = -(-SHAPE[2][1] // 128); v = np.zeros((128, n * 128, n * 128), np.uint8)
    with ThreadPoolExecutor(32) as ex:
        for k, arr in ex.map(lambda yx: chunk(2, (c, *yx)), [(y, x) for y in range(n) for x in range(n)]):
            if arr is not None: v[:, k[1] * 128:k[1] * 128 + 128, k[2] * 128:k[2] * 128 + 128] = arr
    return torch.from_numpy(v).to(dev)

def tri(vol, P):
    """trilinear samples of a uint8 volume at zyx points inside it (points outside: 0 and flagged)."""
    s = torch.tensor(vol.shape, device=P.device); f0 = torch.floor(P).long()
    ok = ((f0 >= 0) & (f0 + 1 < s)).all(-1); f = torch.where(ok[..., None], f0, torch.zeros_like(f0)); d = P - f0
    acc = torch.zeros(P.shape[:-1], device=P.device); mn = torch.full_like(acc, 255.)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                v = vol[f[..., 0] + i, f[..., 1] + j, f[..., 2] + k].float()
                w = (d[..., 0] if i else 1 - d[..., 0]) * (d[..., 1] if j else 1 - d[..., 1]) * (d[..., 2] if k else 1 - d[..., 2])
                acc += w * v; mn = torch.minimum(mn, v)
    return acc, ok & (mn > 0)

class Fit:
    def __init__(self, name, path):
        self.name = name; ck = load_checkpoint_cpu(path); cfg = fsc._checkpoint_config(ck)
        self.z0, self.z1 = int(ck['z_begin']), int(ck['z_end'])
        self.m = fsc._build_model(ck, cfg, Path(a.umb), dev); self.t = self.m.get_slice_to_spiral_transform()
        self.dr = float(self.m.get_dr_per_winding().detach())
    @torch.inference_mode()
    def surf(self, w, zs, th):
        """scan zyx of winding w at spiral z (rows) and angle (cols)."""
        r = (w + th / (2 * np.pi)) * self.dr
        yx = torch.stack([torch.sin(th) * r, torch.cos(th) * r], -1).float()
        q = torch.cat([zs[:, None, None].expand(-1, len(th), 1).float(), yx[None].expand(len(zs), -1, 2)], -1)
        f = q.reshape(-1, 3); p = torch.cat([self.t.inv(f[i:i + 200000]) for i in range(0, len(f), 200000)])
        return p.reshape(q.shape), q

def normals(P):
    dz = torch.gradient(P, dim=0)[0]; dt = torch.gradient(P, dim=1)[0]
    n = torch.linalg.cross(dz, dt); return n / torch.linalg.norm(n, dim=-1, keepdim=True).clamp(min=1e-6)

def orient(n, P, uy, ux):
    out = n[..., 1] * (P[..., 1] - uy) + n[..., 2] * (P[..., 2] - ux); return torch.where(out[..., None] < 0, -n, n)

cps = json.load(open(a.umb))['control_points']; cps.sort(key=lambda p: p['z'])
umb = lambda z: (float(np.interp(z, [p['z'] for p in cps], [p['y'] for p in cps])), float(np.interp(z, [p['z'] for p in cps], [p['x'] for p in cps])))
fits = [Fit(*s.split('=', 1)) for s in a.arms]; names = [f.name for f in fits]
for f in fits: log(f'{f.name}: dr {f.dr:.3f} z [{f.z0},{f.z1})')
by = {f.name: f for f in fits}
offs = torch.arange(-H, H + 1, device=dev).float()
VAR = names + ['shift3', 'jitter2']
S = {v: np.zeros((len(SLABS), len(WS), len(offs))) for v in VAR}; N = {v: np.zeros((len(SLABS), len(WS)), int) for v in VAR}
gen = torch.Generator(device='cpu').manual_seed(0)
def smooth_field(shape):
    lo = torch.randn(1, 1, max(4, shape[0] // 4 + 2), max(4, shape[1] // 4 + 2), generator=gen)
    f = torch.nn.functional.interpolate(lo, size=shape, mode='bicubic', align_corners=True)[0, 0]
    return (f / f.std() * 2.0).to(dev)

worst = 0.; ED = [0, .01, .02, .05, .1, .2, .5, 1, 2, 1e9]; EH = {f.name: np.zeros(len(ED) - 1, int) for f in fits}; ER = {f.name: [] for f in fits}; EO = {f.name: [] for f in fits}
for si, c in enumerate(SLABS):
    t0 = time.time(); vol = slab(c); zl = c * 128; uy, ux = umb(zl + 64); g = time.time() - t0
    for wi, w in enumerate(WS):
        n = int(round(2 * np.pi * (w + 0.5) * D0 / SP)); th = torch.arange(n, device=dev, dtype=torch.float64) * (2 * np.pi / n)
        zs = torch.arange(zl - 64, zl + 192, SP, device=dev)  # spiral z; scan z may drift, points are kept by scan z
        for f in fits:
            P, q = f.surf(w, zs, th)
            fp, fq = P.reshape(-1, 3), q.reshape(-1, 3)
            err = torch.cat([(f.t(fp[i:i + 200000]) - fq[i:i + 200000]).norm(dim=-1) for i in range(0, len(fp), 200000)]).reshape(P.shape[:2])
            iz = (P[..., 0] >= f.z0) & (P[..., 0] < f.z1)
            if (~iz).any(): EO[f.name].append(float(err[~iz].max()))
            nrm = orient(normals(P), P, uy, ux)
            todo = [(f.name, 0.)] + ([('shift3', 3.), ('jitter2', smooth_field(P.shape[:2])[..., None])] if f.name == a.snap else [])
            for v, sh in todo:
                Q = P + sh * nrm
                pr, ok = tri(vol, (Q[:, :, None] + offs[None, None, :, None] * nrm[:, :, None]) - torch.tensor([zl, 0, 0], device=dev))
                k = ok.all(-1) & iz
                if v == f.name:
                    EH[v] += np.histogram(err[k].cpu().numpy(), ED)[0]
                    if k.any(): ER[v].append(float(err[k].max())); worst = max(worst, ER[v][-1])
                if a.inv_max: k = k & (err <= a.inv_max)
                S[v][si, wi] = pr[k].double().sum(0).cpu().numpy(); N[v][si, wi] = int(k.sum())
    log(f'slab {c} z {zl}-{zl + 128}: chunks fetched {nget[0]} (absent {nget[1]}), fetch {g:.0f} s, total {time.time() - t0:.0f} s, points ' + ' '.join(f'{v} {N[v][si].sum()}' for v in VAR))
    del vol
log(f'forward(inverse) worst error over the points used before any drop {worst:.4f} voxels; dropped above {a.inv_max or "nothing"}')
for v, h in EH.items(): log(f'forward(inverse) {v}: counts per bin {ED[:-1]}+ = {h.tolist()}; share above 0.1: {h[4:].sum() / max(h.sum(), 1):.2e}; worst {max(ER[v], default=0):.4f}; worst outside the fit z range {max(EO[v], default=0):.4f}')
np.savez_compressed(f'{a.out}/profiles.npz', slabs=np.array(SLABS), windings=np.array(WS), offs=offs.cpu().numpy(), **{f'S_{v}': S[v] for v in VAR}, **{f'N_{v}': N[v] for v in VAR})

win = np.abs(offs.cpu().numpy()) <= KW
def A(s, n): p = s[win] / max(n, 1); return float(p.max() - p.min())
zc = np.array(SLABS) * 128 + 64; inside = (zc >= TR[0]) & (zc < TR[1]); res = {}
for lab, m in (('all', np.ones_like(inside)), ('traced z range', inside), ('outside it', ~inside)):
    if not m.any(): continue
    row = {v: (A(S[v][m].sum((0, 1)), N[v][m].sum()), int(N[v][m].sum()), int(offs[int(np.argmax(np.where(win, S[v][m].sum((0, 1)), -1)))])) for v in VAR}
    res[lab] = row; log(f'pooled A, {lab}: ' + '  '.join(f'{v} {x[0]:.2f} (n {x[1]}, peak at {x[2]:+d})' for v, x in row.items()))
groups = [np.nonzero((np.array(WS) - WS[0]) // GW == g)[0] for g in range((len(WS) + GW - 1) // GW)]
blocks = []
for si in range(len(SLABS)):
    for g in groups:
        if min(N[f.name][si, g].sum() for f in fits) < 500: continue
        blocks.append(dict(si=si, w=[WS[i] for i in g], inside=bool(inside[si]), **{v: A(S[v][si, g].sum(0), N[v][si, g].sum()) for v in VAR}))
for x, y in [(a.snap, a.base)] + [(n, a.base) for n in names if n not in (a.snap, a.base)] + [('shift3', a.snap), ('jitter2', a.snap)]:
    for lab, m in (('all', None), ('traced z range', True), ('outside it', False)):
        b = [k for k in blocks if m is None or k['inside'] == m]
        if b:
            d = np.array([k[x] - k[y] for k in b])
            log(f'blocks {x} > {y}, {lab}: {int((d > 0).sum())} of {len(d)}; median difference {np.median(d):+.2f}, relative {np.median([k[x] / k[y] - 1 for k in b]):+.1%}')
json.dump(dict(pooled=res, blocks=blocks, worst=worst), open(f'{a.out}/blocks.json', 'w'), indent=1)

# ---- pictures, by the rule in PLAN.md
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
o = offs.cpu().numpy(); fig, ax = plt.subplots(1, len(res), figsize=(5 * len(res), 3.6), squeeze=False)
for A_, (lab, m) in zip(ax[0], [(l, {'all': np.ones_like(inside), 'traced z range': inside, 'outside it': ~inside}[l]) for l in res]):
    for v, col in zip(VAR, ('tab:blue', 'tab:orange', 'tab:green', '0.6', '0.8')):
        A_.plot(o, S[v][m].sum((0, 1)) / max(N[v][m].sum(), 1), color=col, label=v, ls='-' if v in names else ':')
    A_.set_title(f'windings {WS[0]}-{WS[-1]}, {lab}', fontsize=9); A_.set_xlabel('offset along the surface normal (voxels of 9.6 um, outward +)', fontsize=8); A_.legend(fontsize=7)
ax[0, 0].set_ylabel('mean CT', fontsize=8); fig.tight_layout(); fig.savefig(f'{a.out}/profiles.png', dpi=130); plt.close(fig)

class Sparse:
    def __init__(self, l): self.l, self.c = l, {}
    def __call__(self, P):  # P numpy zyx in level-l voxels
        f0 = np.floor(P).astype(np.int64); need = set()
        for d in np.ndindex(2, 2, 2):
            k = (f0 + d) // 128; code = np.unique((k[..., 0] * 1000 + k[..., 1]) * 1000 + k[..., 2])
            need |= {(int(q // 10**6), int(q // 1000 % 1000), int(q % 1000)) for q in code}
        with ThreadPoolExecutor(32) as ex:
            for k, arr in ex.map(lambda k: chunk(self.l, k), [k for k in need if k not in self.c]): self.c[k] = arr
        lo = f0.reshape(-1, 3).min(0) // 128; hi = (f0.reshape(-1, 3).max(0) + 1) // 128 + 1; acc = np.zeros(P.shape[:-1], np.float32)
        lut = {k: i + 1 for i, k in enumerate(self.c)}; st = np.zeros((len(lut) + 1, 128, 128, 128), np.uint8); idx = np.zeros(hi - lo, np.int32)
        for k, i in lut.items():
            if self.c[k] is not None: st[i] = self.c[k]
            if all(lo[j] <= k[j] < hi[j] for j in range(3)): idx[tuple(np.array(k) - lo)] = i
        for d in np.ndindex(2, 2, 2):
            I = f0 + np.array(d); K = I // 128; L = I - K * 128; K = K - lo; w = np.prod(1 - np.abs(P - I), -1)
            acc += (w * st[idx[K[..., 0], K[..., 1], K[..., 2]], L[..., 0], L[..., 1], L[..., 2]]).astype(np.float32)
        return acc

info = {}; prev = json.load(open(a.pictures)) if a.pictures and not a.smoke else {}; LAB = dict(zip((a.base, a.snap), a.labels.replace('_', ' ').split('|')))
for tag, m in (('traced', True), ('outside', False)):
    b = [k for k in blocks if k['inside'] == m]
    if not b: continue
    d = np.array([k[a.snap] - k[a.base] for k in b]); k = b[int(np.argsort(d)[len(d) // 2])]
    if tag in prev: k = next(x for x in b if x['si'] == prev[tag]['block']['si'] and x['w'] == prev[tag]['block']['w'])
    w = k['w'][len(k['w']) // 2]; zm = SLABS[k['si']] * 128 + 64; R = (w + 0.5) * D0; side = 600 if not a.smoke else 200
    # centre angle: middle of the winding's longest unmasked run at the slab's mid z (base fit)
    n = int(2 * np.pi * R / SP); th = torch.arange(n, device=dev, dtype=torch.float64) * (2 * np.pi / n)
    P, _ = by[a.base].surf(w, torch.tensor([float(zm)], device=dev), th); lv2 = Sparse(2); ct = lv2(P[0].cpu().numpy()) > 0
    best = (0, 0); run = 0
    for i, v in enumerate(np.r_[ct, False]):
        if v: run += 1
        else: best = max(best, (run, i - run)); run = 0
    th0 = (best[1] + best[0] / 2) * 2 * np.pi / n
    if tag in prev: assert (prev[tag]['winding'], prev[tag]['z']) == (w, zm); th0 = prev[tag]['theta']
    zs = torch.arange(-side / 2, side / 2, 0.5, device=dev) + zm; tt = th0 + torch.arange(-side / 2, side / 2, 0.5, device=dev, dtype=torch.float64) / R
    tt = tt.clamp(0, 2 * np.pi - 1e-6); lv1 = Sparse(1); ims = {}; uy, ux = umb(zm)
    for nme in (a.base, a.snap):
        P, _ = by[nme].surf(w, zs, tt); nr = orient(normals(P), P, uy, ux); im = 0
        for of in (-1., 0., 1.): im = im + lv1(((P + of * nr) * 2 + 0.5).cpu().numpy().astype(np.float64)) / 3  # L2 index i covers L1 2i, 2i+1
        ims[nme] = im
    al = np.concatenate([i[i > 0] for i in ims.values()]); vmin, vmax = np.percentile(al, [1, 99])
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.9))
    for A_, nme in zip(ax, ims):
        A_.imshow(ims[nme], cmap='gray', vmin=vmin, vmax=vmax, interpolation='nearest'); A_.set_axis_off()
        A_.set_title(f'{LAB[nme]}: winding {w}, z {zm - side // 2}-{zm + side // 2}', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{a.out}/surface_{tag}.png', dpi=130); plt.close(fig)
    # XY crop through the picture centre, every winding of both fits
    P, _ = by[a.base].surf(w, torch.tensor([float(zm)], device=dev), torch.tensor([th0], device=dev, dtype=torch.float64)); cy, cx = float(P[0, 0, 1]), float(P[0, 0, 2]); h = 200 if not a.smoke else 100
    yy, xx = np.meshgrid(np.arange(cy - h, cy + h, 0.5), np.arange(cx - h, cx + h, 0.5), indexing='ij')
    bg = lv1(np.stack([np.full_like(yy, zm * 2 + 0.5), yy * 2 + 0.5, xx * 2 + 0.5], -1)); fig, ax = plt.subplots(1, 2, figsize=(15, 7.9))
    for A_, nme, col in zip(ax, (a.base, a.snap), ('cyan', 'yellow')):
        A_.imshow(bg, cmap='gray', extent=(cx - h, cx + h, cy + h, cy - h), vmin=np.percentile(bg[bg > 0], 1), vmax=np.percentile(bg, 99.5))
        for q in range(max(1, w - 25), min(WTOP, w + 25)):
            r = (q + 0.5) * D0; t2 = torch.arange(0, 2 * np.pi, 2 / r, device=dev, dtype=torch.float64)
            zz = torch.arange(zm - 96, zm + 97, 4, device=dev).float(); Pq, _ = by[nme].surf(q, zz, t2); Pq = Pq.cpu().numpy()
            Z = Pq[..., 0]; cr = (Z[:-1] <= zm) & (Z[1:] > zm); i = cr.argmax(0); j = np.arange(len(t2)); fr = ((zm - Z[i, j]) / np.where(cr[i, j], Z[i + 1, j] - Z[i, j], 1))[:, None]
            L = Pq[i, j] * (1 - fr) + Pq[i + 1, j] * fr; y, x = L[:, 1].copy(), L[:, 2].copy(); y[~cr.any(0)] = np.nan; A_.plot(x, y, '-', color=col, lw=0.7)
        A_.set_xlim(cx - h, cx + h); A_.set_ylim(cy + h, cy - h); A_.set_axis_off(); A_.set_title(f'{LAB[nme]}: XY section z {zm}, {2 * h} x {2 * h} voxels', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{a.out}/xy_{tag}.png', dpi=130); plt.close(fig)
    info[tag] = dict(block=k, winding=w, z=zm, theta=th0, centre_yx=[cy, cx]); log(f'picture {tag}: winding {w} z {zm} theta {th0:.3f} centre {cy:.0f},{cx:.0f}')
json.dump(info, open(f'{a.out}/pictures.json', 'w'), indent=1); log('done')
