"""Fit-frame patch grids exactly as the fitter loads them (object_store_inputs._surface_zyxs), for the snap job.
usage: dump_patches.py STORE OUT.pkl Z0 Z1; cwd = spiral-fitting"""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import object_store_inputs as osi
from vc_object_store import ObjectStore
st, out = sys.argv[1:3]
D = {}; orig = osi._surface_zyxs
def spy(store, obj, what):
    z, inv, sc = orig(store, obj, what)
    if what == 'patch': D[obj.uuid] = (z.astype(np.float32), inv.copy(), np.asarray(sc, float).reshape(-1), obj.name)
    return z, inv, sc
osi._surface_zyxs = spy
sys.argv = ['object_store_inputs.py', st, '--z-begin', sys.argv[3], '--z-end', sys.argv[4], '--config', sys.argv[5]]
rc = osi.main(); assert rc == 0, "the fitter refuses the store"
pickle.dump(D, open(out, 'wb'), protocol=4); print('patch grids', len(D), 'vertices', sum(int((~i).sum()) for _, i, _, _ in D.values()), 'cell vx', set(round(float(1 / s.mean()), 2) for _, _, s, _ in D.values()))
