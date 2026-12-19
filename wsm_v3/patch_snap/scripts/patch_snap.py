"""Run-only patch-vertex snap for the PHerc0332 kit fit (wt_fit_snap.sh inserts a call into the job's copy of
spiral-fitting/object_store_inputs.materialize_patches; nothing else in the fitter changes).

Each patch the fitter loads (fit frame = L2 zyx) gets its valid vertices moved along the patch's grid normal:
  SNAP_MODE=wsm    to the nearest winding surface model v3 band ridge (local maximum >= SNAP_THR on the profile
                   -SNAP_R..+SNAP_R voxels, parabolic sub-voxel peak), the shift smoothed over the patch grid with a
                   Gaussian of SNAP_SIGMA_VX voxels: the weighted mean of the neighbours' shifts, tapered to 0 where
                   few neighbours found a ridge (no steps at the band's edge); |shift| <= SNAP_R. Grids coarser than
                   2 x SNAP_SIGMA_VX per cell are not smoothed (no ridge: no move). Profiles are sampled at the
                   nearest voxel (shift error <= 0.5 voxel).
  SNAP_MODE=shift  a constant SNAP_SHIFT voxels along each patch's own normal (control: wrong positions).
Vertices next to holes (no finite grid normal) and outside the band window stay where they are. In the kit runner's
held pass (FIT_SPIRAL_RUN_TAG Hx_*), patches not already in the cache (the held-back evaluation patches) keep their
stored positions unless SNAP_HELD=1. Results are cached
per patch UUID in SNAP_CACHE (pickle) so the later stages (held pass, Vb resume) load the same positions; a JSON
summary goes to SNAP_CACHE + '.json'.
Env: SNAP_MODE, SNAP_CACHE, SNAP_BAND (dense uint8 .npy of the band window, memory-mapped), SNAP_ORIGIN (z,y,x of
its first voxel), SNAP_R (5), SNAP_THR (64), SNAP_SIGMA_VX (4), SNAP_SHIFT (3)."""
import json, os, pickle, time
import numpy as np

_state = {}


def _cfg():
    if 'cfg' not in _state:
        e = os.environ
        _state['cfg'] = dict(mode=e.get('SNAP_MODE', 'wsm'), cache=e['SNAP_CACHE'], band=e.get('SNAP_BAND', ''),
                             origin=[int(v) for v in e.get('SNAP_ORIGIN', '0,0,0').split(',')],
                             R=int(e.get('SNAP_R', '5')), thr=int(e.get('SNAP_THR', '64')),
                             sigma_vx=float(e.get('SNAP_SIGMA_VX', '4')), shift=float(e.get('SNAP_SHIFT', '3')))
        c = _state['cfg']
        _state['cache'] = {}
        if os.path.exists(c['cache']):
            with open(c['cache'], 'rb') as f:
                _state['cache'] = pickle.load(f)
        _state['new'] = 0
        _state['stats'] = dict(patches=0, vertices=0, normal_ok=0, ridge=0, moved=0, abs_shift_sum=0.0,
                               hist=[0] * 12, seconds=0.0)
        if c['mode'] == 'wsm':
            _state['band'] = np.load(c['band'], mmap_mode='r')
    return _state['cfg']


def _blur(a, s):
    """Separable Gaussian (sigma s cells, radius ceil(2s)) of a 2D array, zero padding."""
    r = int(np.ceil(2 * s)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    out = np.zeros_like(a)
    p = np.pad(a, ((r, r), (0, 0)))
    for i, w in enumerate(k):
        out += w * p[i:i + a.shape[0]]
    p = np.pad(out, ((0, 0), (r, r))); out = np.zeros_like(a)
    for i, w in enumerate(k):
        out += w * p[:, i:i + a.shape[1]]
    return out


def _snap_one(zyx, invalid, cell_vx, c):
    st = _state['stats']
    P = np.array(zyx, dtype=np.float64)
    P[invalid] = np.nan
    gr = np.gradient(P, axis=0); gc = np.gradient(P, axis=1)
    n = np.cross(gr, gc)
    nn = np.linalg.norm(n, axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        n = n / nn[..., None]
    ok = np.isfinite(n).all(-1) & ~invalid & (nn > 1e-9)
    st['vertices'] += int((~invalid).sum()); st['normal_ok'] += int(ok.sum())
    D = np.full(invalid.shape, np.nan)
    if c['mode'] == 'shift':
        D[ok] = c['shift']
        Ds = D
    else:
        R = c['R']; ts = np.arange(-R, R + 1)
        pts = P[ok]; nv = n[ok]
        q = np.rint(pts[:, None, :] + ts[None, :, None] * nv[:, None, :]).astype(np.int64) - np.array(c['origin'])
        band = _state['band']; shp = np.array(band.shape)
        inside = ((q >= 0) & (q < shp)).all(-1)
        qc = np.clip(q, 0, shp - 1)
        prof = np.asarray(band[qc[..., 0], qc[..., 1], qc[..., 2]]).astype(np.int16)
        prof[~inside] = 0
        mid = prof[:, 1:-1]
        lm = (mid >= prof[:, :-2]) & (mid > prof[:, 2:]) & (mid >= c['thr'])
        dist = np.where(lm, np.abs(ts[1:-1])[None, :] - 1e-3 * mid, 99.0)  # nearer first, then higher
        j = dist.argmin(1); rows = np.arange(len(j))
        has = dist[rows, j] < 99
        k = j + 1
        bm, b0, bp = prof[rows, k - 1].astype(float), prof[rows, k].astype(float), prof[rows, k + 1].astype(float)
        den = bm - 2 * b0 + bp
        with np.errstate(invalid='ignore', divide='ignore'):
            delta = np.where(den < 0, 0.5 * (bm - bp) / den, 0.0)
        d = np.where(has, ts[1:-1][j] + np.clip(delta, -0.5, 0.5), np.nan)
        D[ok] = d
        st['ridge'] += int(has.sum())
        s = c['sigma_vx'] / cell_vx
        if s >= 0.5:
            w = np.isfinite(D).astype(float)
            num = _blur(np.nan_to_num(D), s); wd = _blur(w, s)
            # weighted mean of the neighbours' shifts, tapered to 0 where few neighbours found a ridge
            # (divide by max(weight, 0.5)), so a patch has no step where the band's ridge stops
            Ds = np.where(wd > 0.05, num / np.maximum(wd, 0.5), 0.0)
        else:
            Ds = np.nan_to_num(D)
        Ds = np.clip(Ds, -R, R)
    move = ok & np.isfinite(Ds)
    out = np.array(zyx, copy=True)
    out[move] = (P[move] + Ds[move][:, None] * n[move]).astype(out.dtype)
    st['moved'] += int(move.sum()); st['abs_shift_sum'] += float(np.abs(Ds[move]).sum())
    h = np.minimum(np.abs(Ds[move]).astype(int), 11)
    for v, cnt in zip(*np.unique(h, return_counts=True)):
        st['hist'][int(v)] += int(cnt)
    return out


def snap(uuid, zyxs, invalid, scale):
    """Snapped copy of a patch's fit-frame zyxs (same shape/dtype; invalid vertices untouched)."""
    c = _cfg()
    key = str(uuid)
    hit = _state['cache'].get(key)
    if hit is not None and hit.shape == zyxs.shape:
        return hit.astype(zyxs.dtype, copy=True)  # the fitter may edit its arrays in place (erosion)
    if os.environ.get('FIT_SPIRAL_RUN_TAG', '').startswith('Hx_') and os.environ.get('SNAP_HELD', '0') != '1':
        # held pass (kit runner run_main.sh held()): the fit's own patches are cache hits above; a patch new here is a
        # held-back evaluation patch -> keep its stored position so the kit's held-patch measure is unchanged
        _state['stats']['held_passthrough'] = _state['stats'].get('held_passthrough', 0) + 1
        return zyxs
    t0 = time.time()
    sc = np.asarray(scale, dtype=float).reshape(-1)
    cell_vx = float(1.0 / sc.mean()) if sc.size and sc.mean() > 0 else 1.0
    out = _snap_one(zyxs, np.asarray(invalid, dtype=bool), cell_vx, c)
    _state['cache'][key] = out.astype(np.float32)
    _state['new'] += 1
    st = _state['stats']; st['patches'] += 1; st['seconds'] += time.time() - t0
    return out


def save():
    if 'cfg' not in _state or not (_state['new'] or _state['stats'].get('held_passthrough')):
        return
    c = _state['cfg']
    tmp = c['cache'] + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(_state['cache'], f, protocol=4)
    os.replace(tmp, c['cache'])
    st = dict(_state['stats']); st['cfg'] = {k: v for k, v in c.items()}
    st['mean_abs_shift_moved'] = st['abs_shift_sum'] / max(1, st['moved'])
    with open(c['cache'] + '.json', 'w') as f:
        json.dump(st, f, indent=1)
    print('PATCH_SNAP', json.dumps({k: st.get(k, 0) for k in ('patches', 'vertices', 'normal_ok', 'ridge', 'moved',
                                                       'mean_abs_shift_moved', 'hist', 'seconds', 'held_passthrough')}),
          flush=True)
    _state['new'] = 0
