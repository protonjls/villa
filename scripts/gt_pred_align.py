#!/usr/bin/env python3
"""Where do the PHerc0332 hand-traced slice lines, the CT and the fit inputs sit relative to each other?
At every slice-line point (gt_align.py's points: line_points[::8] / 4, L2 xyz) sample each SOURCE volume along the
in-slice umbilicus-radial direction at -16..16 L2 voxels (trilinear, chunks read in place over HTTP), pool the
profiles per line x 30-degree sector, take the sub-voxel peak, and fit "peak offset = const + t . d" (d = radial unit
vector; const = radial bias, t = in-slice translation, L2 voxels) by least squares over points, plus a z-linear t.
Sources: ct (masked 2.399 um zarr level 2), ct_kx2 (same, points moved +2 L2 vx in x: known answer tx - 2),
m7tta (published m7 TTA probability, spiral dataset predictions/), m7th02 (open-data m7 L2 th0.2 surface zarr),
lascos (Lasagna cos field, level 3 = L2 / 2).
    python gt_pred_align.py DATA OUT_DIR [--sources ct,ct_kx2,m7tta,m7th02,lascos] [--threads 32] [--lines N] [--lines-dir DIR] [--points line|control]"""
import glob, json, os, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numcodecs import Blosc

DATA, OUT = sys.argv[1:3]
SRC = (sys.argv[sys.argv.index('--sources') + 1] if '--sources' in sys.argv else 'ct,ct_kx2,m7tta,m7th02,lascos').split(',')
TH = int(sys.argv[sys.argv.index('--threads') + 1]) if '--threads' in sys.argv else 32
NL = int(sys.argv[sys.argv.index('--lines') + 1]) if '--lines' in sys.argv else 0   # smoke test: first N lines only
PTS = sys.argv[sys.argv.index('--points') + 1] if '--points' in sys.argv else 'line'   # line (line_points[::8]) | control
LDIR = sys.argv[sys.argv.index('--lines-dir') + 1] if '--lines-dir' in sys.argv else f'{DATA}/slice_lines/PHerc0332_vcslices.volpkg.json'  # any folder of VC3D fiber JSONs
os.makedirs(OUT, exist_ok=True)
S3 = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332'
DL = 'https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505'
LAS = f'{S3}/representations/predictions/lasagna/20251211183505-lasagna-20260419180421-L2/PHerc0332-20251211183505-lasagna-20260724'
SOURCES = {  # name: (chunk url fmt, chunk edge, voxels per L2 voxel, codec, point shift xyz in L2)
    'ct': (S3 + '/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2/{z}/{y}/{x}', 128, 1.0, None, (0, 0, 0)),
    'ct_kx2': (S3 + '/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2/{z}/{y}/{x}', 128, 1.0, None, (2, 0, 0)),
    'm7tta': (DL + '/predictions/m7_tta_prob_u8/prob_u8.zarr/0.{z}.{y}.{x}', 192, 1.0, 'blosc', (0, 0, 0)),
    'm7th02': (S3 + '/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/0/{z}/{y}/{x}', 192, 1.0, 'blosc', (0, 0, 0)),
    'lascos': (LAS + '_cos.ome.zarr/3/{z}/{y}/{x}', 32, 0.5, 'blosc', (0, 0, 0)),
}
R = 16; offs = np.arange(-R, R + 1, dtype=float)
u = json.load(open(f'{DATA}/umbilicus/umbilicus.json'))['control_points']
uz = np.array([p['z'] for p in u]); o = np.argsort(uz); ux = np.array([p['x'] for p in u])[o]; uy = np.array([p['y'] for p in u])[o]; uz = uz[o]
lines = []
for f in sorted(glob.glob(f'{LDIR}/*.json')):
    j = json.load(open(f))
    if PTS == 'control':                                          # control points only (all of them, no interpolated points)
        L = np.array([p['position'] for p in j.get('control_points', [])], float) / 4.0
    else:
        L = np.array([p['position'] if isinstance(p, dict) else p for p in j.get('line_points', [])], float)[::8] / 4.0  # xyz L2
    if len(L) < 30: continue
    lines.append(L)
if NL: lines = lines[:NL]
Lall = np.concatenate(lines); lid = np.concatenate([np.full(len(L), i) for i, L in enumerate(lines)])
cx = np.interp(Lall[:, 2], uz, ux); cy = np.interp(Lall[:, 2], uz, uy)
D = np.stack([Lall[:, 0] - cx, Lall[:, 1] - cy], 1); D /= np.linalg.norm(D, axis=1, keepdims=True)
ang = np.degrees(np.arctan2(Lall[:, 1] - cy, Lall[:, 0] - cx)) % 360; sec = (ang // 30).astype(int)
print(f'{len(lines)} lines, {len(Lall)} points, sources {SRC}', flush=True)


def run_source(name):
    fmt, C, sc, codec, sh = SOURCES[name]
    base = Lall + np.array(sh, float)
    pos = np.empty((len(base), len(offs), 3))
    for k in range(2):
        pos[..., k] = base[:, None, k] + offs[None] * D[:, None, k]
    pos[..., 2] = base[:, None, 2]
    P = pos.reshape(-1, 3) * sc                                   # source voxel xyz
    f0 = np.floor(P).astype(np.int64)
    keys = set()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                kk = np.unique(np.stack([(f0[:, 2] + dz) // C, (f0[:, 1] + dy) // C, (f0[:, 0] + dx) // C], 1), axis=0)
                keys |= set(map(tuple, kk.tolist()))
    dec = Blosc() if codec == 'blosc' else None

    def get(k):
        url = fmt.format(z=k[0], y=k[1], x=k[2])
        for attempt in range(4):
            try:
                b = urllib.request.urlopen(url, timeout=120).read()
                a = np.frombuffer(dec.decode(b) if dec else b, np.uint8)
                return k, a.reshape(C, C, C) if a.size == C ** 3 else None
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return k, None                                # absent chunk = fill 0
                if attempt == 3: raise
            except Exception:
                if attempt == 3: raise
            time.sleep(2 * (attempt + 1))
    t0 = time.time(); chunks = {}
    with ThreadPoolExecutor(TH) as ex:
        for k, a in ex.map(get, sorted(keys)):
            chunks[k] = a
    nst = sum(a is not None for a in chunks.values())
    print(f'[{name}] {len(keys)} chunks needed, {nst} stored, read in {time.time() - t0:.0f} s', flush=True)
    acc = np.zeros(len(P))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                zi, yi, xi = f0[:, 2] + dz, f0[:, 1] + dy, f0[:, 0] + dx
                w = (1 - np.abs(P[:, 2] - zi)) * (1 - np.abs(P[:, 1] - yi)) * (1 - np.abs(P[:, 0] - xi))
                kz, ky, kx = zi // C, yi // C, xi // C
                lin = (kz * 100000 + ky) * 100000 + kx
                order = np.argsort(lin, kind='stable'); ls = lin[order]
                starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]]); ends = np.r_[starts[1:], len(ls)]
                v = np.zeros(len(P))
                for s0, s1 in zip(starts, ends):
                    idx = order[s0:s1]; k = (int(kz[idx[0]]), int(ky[idx[0]]), int(kx[idx[0]])); a = chunks.get(k)
                    if a is not None:
                        v[idx] = a[zi[idx] - k[0] * C, yi[idx] - k[1] * C, xi[idx] - k[2] * C]
                acc += w * v
    del chunks
    prof = acc.reshape(len(base), len(offs))
    # pooled per line x sector -> parabola peak -> per-point sector offset
    shift = np.full(len(base), np.nan)
    for li in range(len(lines)):
        for s in range(12):
            m = (lid == li) & (sec == s)
            if m.sum() < 30: continue
            mp = prof[m].mean(0); j = int(np.argmax(mp))
            pk = offs[j]
            if 0 < j < len(mp) - 1:
                y0, y1, y2 = mp[j - 1], mp[j], mp[j + 1]; dd = y0 - 2 * y1 + y2
                if dd < 0: pk += 0.5 * (y0 - y2) / dd
            shift[m] = pk
    ok = np.isfinite(shift)
    A = np.stack([np.ones(ok.sum()), D[ok, 0], D[ok, 1]], 1)
    c, *_ = np.linalg.lstsq(A, shift[ok], rcond=None); rms = np.sqrt(np.mean((shift[ok] - A @ c) ** 2))
    zz = (Lall[ok, 2] - 3000.0) / 1000.0
    Az = np.concatenate([A, D[ok] * zz[:, None]], 1); cz, *_ = np.linalg.lstsq(Az, shift[ok], rcond=None)
    tyl = []
    for li in range(len(lines)):
        m = ok & (lid == li)
        if m.sum() < 100: continue
        cl, *_ = np.linalg.lstsq(np.stack([np.ones(m.sum()), D[m, 0], D[m, 1]], 1), shift[m], rcond=None); tyl.append(cl)
    tyl = np.array(tyl)
    mean_prof = prof.mean(0)
    lines_out = [
        f'[{name}] pooled mean profile: ' + ' '.join(f'{int(a)}:{b:.1f}' for a, b in zip(offs, mean_prof)),
        f'[{name}] sector peaks: points with a peak {ok.sum()}, median |peak| {np.median(np.abs(shift[ok])):.2f}',
        f'[{name}] const+t fit: const {c[0]:+.3f}  t = ({c[1]:+.3f}, {c[2]:+.3f}) L2 vx  rms {rms:.3f}  (rms0 {np.sqrt(np.mean(shift[ok] ** 2)):.3f})',
        f'[{name}] z-linear: t(z) = ({cz[1]:+.3f}, {cz[2]:+.3f}) + ({cz[3]:+.3f}, {cz[4]:+.3f}) * (z - 3000) / 1000',
        f'[{name}] per line ({len(tyl)}): median t ({np.median(tyl[:, 1]):+.2f}, {np.median(tyl[:, 2]):+.2f}); lines with ty < 0: {int((tyl[:, 2] < 0).sum())}',
    ]
    for s in lines_out: print(s, flush=True)
    return dict(prof=prof.astype(np.float32), shift=shift, fit=c, fitz=cz, per_line=tyl), lines_out


res = {}; txt = []
for nm in SRC:
    try:
        r, lo = run_source(nm); res[nm] = r; txt += lo
    except Exception as e:                                       # keep the other sources' results
        msg = f'[{nm}] FAILED: {type(e).__name__}: {e}'; print(msg, flush=True); txt.append(msg)
    np.savez_compressed(f'{OUT}/pred_align.npz', offs=offs, line=lid, sector=sec, **{f'{k}_{q}': v[q] for k, v in res.items() for q in ('prof', 'shift', 'fit', 'fitz', 'per_line')})
    open(f'{OUT}/pred_align.txt', 'w').write('\n'.join(txt) + '\n')
if 'ct' in res and 'ct_kx2' in res:
    d = res['ct_kx2']['fit'][1:] - res['ct']['fit'][1:]
    s = f'known-answer check: ct_kx2 - ct translation = ({d[0]:+.3f}, {d[1]:+.3f}); expected (-2, 0)'
    print(s); txt.append(s)
for nm in res:
    if nm != 'ct' and 'ct' in res:
        d = res[nm]['fit'][1:] - res['ct']['fit'][1:]
        s = f'{nm} - ct translation = ({d[0]:+.3f}, {d[1]:+.3f}) L2 vx (positive: the source sits further along +x/+y than the CT)'
        print(s); txt.append(s)
open(f'{OUT}/pred_align.txt', 'w').write('\n'.join(txt) + '\n')
print('done', flush=True)
