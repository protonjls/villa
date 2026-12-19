"""Known-answer test of patch_snap.py: plane patch at z=47.3 next to a band ridge at z=50 (and a hole)."""
import importlib.util, os, sys
import numpy as np
d = sys.argv[1]; mod = sys.argv[2]
zz = np.arange(100)[:, None, None]
band = np.broadcast_to((200 * np.exp(-0.5 * ((zz - 50.0) / 1.5) ** 2)).astype(np.uint8), (100, 120, 120)).copy()
band[:, :, 100:] = 0                      # no ridge for x >= 100 + origin
np.save(f'{d}/band.npy', band)
H, W = 20, 25
yy, xx = np.meshgrid(np.arange(H) * 4.0 + 20, np.arange(W) * 4.0 + 20, indexing='ij')
zyx = np.stack([np.full_like(yy, 47.3), yy, xx], -1).astype(np.float32)
inv = np.zeros((H, W), bool); inv[5, 5] = True; zyx[inv] = -1
def run(mode, cache):
    os.environ.update(SNAP_MODE=mode, SNAP_CACHE=f'{d}/{cache}', SNAP_BAND=f'{d}/band.npy', SNAP_ORIGIN='0,0,0')
    spec = importlib.util.spec_from_file_location('ps_' + cache, mod); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out = m.snap('u1', zyx.copy(), inv, (0.25, 0.25)); m.save()
    again = m.snap('u1', zyx.copy(), inv, (0.25, 0.25))
    return out, again, m
out, again, m = run('wsm', 'c1.pkl')
ok = ~inv; ok[4:7, 4:7] = False          # hole neighbours have no finite normal
far = xx >= 100
print('wsm: z near ridge (x<100):', np.round(out[ok & ~far, 0].min(), 3), np.round(out[ok & ~far, 0].max(), 3))
print('wsm: z by x column (row 10):', [(int(x), round(float(z),2)) for x, z in zip(xx[10, 18:], out[10, 18:, 0])])
print('wsm: hole kept -1:', out[5, 5].tolist(), ' hole neighbour z:', out[4, 4, 0])
print('wsm: y/x unchanged:', float(np.abs(out[ok][:, 1:] - zyx[ok][:, 1:]).max()))
print('wsm: cache hit equal:', bool(np.array_equal(out, again)))
out2, _, _ = run('shift', 'c2.pkl')
print('shift: dz unique:', np.unique(np.round(np.abs(out2[ok, 0] - 47.3), 3)))
# held pass: a cached patch keeps its snapped position, a new (held-back evaluation) patch passes through unchanged
os.environ['FIT_SPIRAL_RUN_TAG'] = 'Hx_Va_T_s1_10k'
os.environ.update(SNAP_MODE='wsm', SNAP_CACHE=f'{d}/c1.pkl', SNAP_BAND=f'{d}/band.npy', SNAP_ORIGIN='0,0,0')
spec = importlib.util.spec_from_file_location('ps_held', mod); mh = importlib.util.module_from_spec(spec); spec.loader.exec_module(mh)
hit = mh.snap('u1', zyx.copy(), inv, (0.25, 0.25)); new = mh.snap('u_held', zyx.copy(), inv, (0.25, 0.25)); mh.save()
print('held: cached patch equal to fit-stage snap:', bool(np.array_equal(hit, out)), ' new patch unchanged:', bool(np.array_equal(new, zyx)),
      ' held_passthrough:', mh._state['stats'].get('held_passthrough'))
