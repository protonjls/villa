"""Snap every patch grid of patches.pkl onto the nearest WSM band ridge, with the published settings (tools/b/patch_snap.py:
+-5 voxels, peak >= 64, shift smoothed with sigma 4 voxels). Paris4's patches store one vertex per 20 voxels, so each grid is
first interpolated bilinearly to 4-voxel cells (the PHerc0332 patches' spacing), snapped there, and the stored vertices kept.
usage: snap_all.py patches.pkl band.npy Z0,Y0,X0 OUT_CACHE.pkl HELD_DIR UMBILICUS"""
import json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
pk, band, org, out, held, umbf = sys.argv[1:7]
os.environ.update(SNAP_MODE='wsm', SNAP_CACHE=out + '.none', SNAP_BAND=band, SNAP_ORIGIN=org, SNAP_R='5', SNAP_THR='64', SNAP_SIGMA_VX='4')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/../b')
import patch_snap as ps
def up(P, f):
    """bilinear f-fold refinement of a grid with NaN holes; stored vertices are kept exactly."""
    for ax in (0, 1):
        P = np.moveaxis(P, ax, 0); n = P.shape[0]; i = np.arange((n - 1) * f + 1); a = i // f; t = (i % f / f)[:, None, None]
        b = np.minimum(a + 1, n - 1); Q = np.where(t == 0, P[a], P[a] * (1 - t) + P[b] * t); P = np.moveaxis(Q, 0, ax)
    return P
def one(kv):
    u, (z, inv, sc, name) = kv; c = ps._cfg(); cell = float(1 / sc.mean()); f = max(1, int(round(cell / 4)))
    P = z.astype(float); P[inv] = np.nan; Q = up(P, f); bad = ~np.isfinite(Q).all(-1)
    R = ps._snap_one(np.where(bad[..., None], -1., Q), bad, cell / f, c)[::f, ::f]
    o = z.copy(); o[~inv] = R[~inv].astype(np.float32); return u, o, np.linalg.norm(o - z, axis=-1)[~inv], dict(ps._state['stats'])
if __name__ == '__main__':
    # known answer: refinement keeps stored vertices and is linear between them
    g = np.random.default_rng(0).normal(size=(4, 5, 3)); g[1, 1] = np.nan; h = up(g, 5); assert np.array_equal(h[::5, ::5], g, equal_nan=True) and np.allclose(h[15, 12], g[3, 2] * .6 + g[3, 3] * .4) and np.isnan(h[6, 5]).all()
    D = pickle.load(open(pk, 'rb')); D = dict(list(D.items())[::int(os.environ.get('SNAP_EVERY', 1))]); t = time.time(); C = {}; mv = []; z0 = [float(v) for v in org.split(',')]
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK', 4))) as ex:
        for u, o, m, _ in ex.map(one, D.items(), chunksize=8): C[u] = o; mv.append(m)
    mv = np.concatenate(mv); pickle.dump(C, open(out, 'wb'), protocol=4)
    B = np.load(band, mmap_mode='r'); inz = [((z[~i][:, 0] >= z0[0] + 40) & (z[~i][:, 0] < z0[0] + B.shape[0] - 40)) for z, i, _, _ in D.values()]; iz = np.concatenate(inz)
    q = mv[iz]; print(f'patches {len(C)} vertices {len(mv)}, in the window {iz.sum()}: mean move {q.mean():.2f} voxels, unmoved {(q == 0).mean():.3f}, histogram of moves 0-6 by 1: {np.histogram(q, np.arange(7))[0].tolist()}, {time.time() - t:.0f} s')
    U = json.load(open(umbf))['control_points']; U.sort(key=lambda p: p['z']); uz = [p['z'] for p in U]; org3 = np.array(z0)
    def peak(P, r=2):
        i = np.rint(P - org3).astype(int); ok = ((i >= r) & (i < np.array(B.shape) - r)).all(-1); return np.array([B[a - r:a + r + 1, b - r:b + r + 1, c - r:c + r + 1].max() for a, b, c in i[ok]])
    for f in ('relative_windings.json', 'abs_winding.json', 'same_windings.json'):
        P = np.array([p['p'][::-1] for c in json.load(open(f'{held}/{f}'))['collections'].values() for p in c['points'].values()]); P = P[(P[:, 0] >= 14000) & (P[:, 0] < 16000)]
        if len(P) == 0: continue
        rad = P[:, 1:] - np.stack([np.interp(P[:, 0], uz, [p['y'] for p in U]), np.interp(P[:, 0], uz, [p['x'] for p in U])], -1); rad /= np.linalg.norm(rad, axis=1, keepdims=True)
        s = {d: (peak(P + np.c_[np.zeros(len(P)), d * rad]) >= 64).mean() for d in (-8, -4, 0, 4, 8)}; print(f, len(P), 'points; share with band >= 64 within 2 voxels, displaced radially by', {k: round(float(v), 3) for k, v in s.items()})
