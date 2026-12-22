"""Ingest the window's inputs into one object store; the human relative/absolute windings are NOT ingested (held out).
usage: build_store.py DIR (as written by fetch.py) OUT; cwd = spiral-fitting of the env"""
import glob, json, os, pickle, shutil, sys, time, uuid
import numpy as np
from vc_object_store import ObjectStore
sys.path.insert(0, os.getcwd())
d, o = sys.argv[1], sys.argv[2]; os.makedirs(o, exist_ok=True)
NS = 'b0b8e8a4-6f2e-4c6b-9a0a-5d3c1c0a4e11'; VOL = 'PHercParis4-20260411134726-L2'; CC = {'volume_uuid': VOL, 'scale_factor': 1}
db = f'{o}/store.vcobj'
# the outer shell is the store surface tagged spiral-outer-shell; this version's Python ingest takes tags only from the source
os.makedirs(f'{d}/shell/outer_shell', exist_ok=True)
for f in 'xyz': shutil.copy(f'{d}/raw/outer_shell/{f}.tif', f'{d}/shell/outer_shell/')
m = json.load(open(f'{d}/raw/outer_shell/meta.json')); m['tags'] = {'spiral-outer-shell': {}}; json.dump(m, open(f'{d}/shell/outer_shell/meta.json', 'w'))
s = json.load(open(f'{d}/raw/same_windings.json')); n0 = len(s['collections'])
s['collections'] = {k: c for k, c in s['collections'].items() if c['points']}; json.dump(s, open(f'{d}/same_windings.json', 'w'))
print('same_windings collections', n0, 'non-empty', len(s['collections']))
def ing(store, kind, src, **k):
    t = time.time(); r = dict(store.ingest_geometry_source(kind, src, coordinate_context=CC, uuid_namespace=NS, **k)); p = r.get('problems') or []
    n = r.get('ingested'); print(kind, os.path.basename(src), 'ingested', n if not isinstance(n, (list, dict)) else len(n), 'problems', len(p), [str(x)[:300] for x in p[:4]], 'fatal', r.get('fatal_error'), f'{time.time() - t:.0f} s', flush=True)
    assert not r.get('fatal_error'); return r
with ObjectStore.create(db, author='protonjls') as st:
    ing(st, 'surface', f'{d}/patches'); ing(st, 'surface', f'{d}/shell'); ing(st, 'point_collection', f'{d}/same_windings.json', renumber_point_ids=True)
    import object_store_inputs as osi
    recs = list(st.select_objects(object_kind='surface', fields=['uuid'])); shell = list(st.select_objects(object_kind='surface', tag=osi.OUTER_SHELL_TAG, fields=['uuid']))
    print('surfaces', len(recs), 'shell', len(shell)); assert len(shell) == 1 and len(recs) == len(glob.glob(f'{d}/patches/*')) + 1
print('store', os.path.getsize(db) / 1e6, 'MB')
json.dump({'schema_version': 1, 'volume_uuid': VOL, 'scroll': {'name': 'PHercParis4', 'voxel_size_um': 9.6, 'base_shape_zyx': [18946, 8174, 8174], 'spiral_outward_sense': 'CW'},
           'umbilicus': {'path': 'umbilicus.json', 'coordinate_scale': 1}, 'lasagna': {'manifest': 'las/p4.lasagna.json'}, 'winding_inference': 'winding_inference'}, open(f'{o}/spiral-inputs.json', 'w'), indent=1)
os.makedirs(f'{o}/las', exist_ok=True)
for f in ('p4.lasagna.json', 'inference.json'): shutil.copy(f'{d}/las/{f}', f'{o}/las/{f}')
shutil.copy(f'{d}/raw/umbilicus.json', f'{o}/umbilicus.json'); shutil.copytree(f'{d}/raw/winding_inference', f'{o}/winding_inference', dirs_exist_ok=True)
os.makedirs(f'{o}/held', exist_ok=True); [shutil.copy(f'{d}/raw/{f}', f'{o}/held/{f}') for f in ('relative_windings.json', 'abs_winding.json', 'same_windings.json')]
# eval fibres: L0 coordinates of the 2.4 um volume -> fit frame (/4), zyx
F = {}
for f in sorted(glob.glob(f'{d}/raw/eval_fibers/*.json')):
    j = json.load(open(f))
    # 99 files name the L0 space, 387 only its shape, 159 neither (same 8-voxel step and range as the others: read as L0 too)
    assert j.get('vc_open_data_coordinate_space', 'PHercParis4/20260411134726@L0') == 'PHercParis4/20260411134726@L0' and j.get('coordinate_base_shape_zyx', [75784, 32694, 32694]) == [75784, 32694, 32694], f
    p = np.asarray(j['line_points'], float)
    if len(p) > 1: F[os.path.basename(f)[:-5]] = ((p / 4)[:, ::-1].astype(np.float32), (lambda h: h.get('manual_tag') or h.get('automatic_tag') or '?')(j.get('hv_classification') or {}))
pickle.dump(F, open(f'{o}/held/eval_fibers.pkl', 'wb')); print('eval fibres', len(F))
