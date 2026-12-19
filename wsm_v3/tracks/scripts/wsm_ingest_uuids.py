"""Ingest a packed track store into a run's copy of the PHerc0332 kit store WITHOUT tags (the env's vc_object_store,
villa a833ac554, has no tags argument on ingest_geometry_source) and write the UUIDs of the newly ingested tracks, so a
fit can select exactly them with object_store_track_uuids.

usage: wsm_ingest_uuids.py <run_store.vcobj> <src.vctracks> <uuids_out.json> <report_out.json> <bbox z0 y0 x0 z1 y1 x1>
       [--resolve <spiral-fitting dir>]

Checks (exit 1 on failure): ingest reports tracks and no fatal error; new = tracks after - tracks before is non-empty;
new-track bounds (object_bounds, read-only sqlite) lie inside the bbox in the frame of the store's existing tracks
(frame factor from their max z against the L2 volume depth 8398), with 2% slack; with --resolve, the fitter's own
resolve_selector accepts the UUID selector and returns every new UUID.
"""
import hashlib
import json
import sqlite3
import sys
import time

from vc_object_store import ObjectStore

run, src, uout, rout = sys.argv[1:5]
bbox = [float(v) for v in sys.argv[5:11]]
resolve_dir = sys.argv[sys.argv.index('--resolve') + 1] if '--resolve' in sys.argv else None
rep = {'bbox_zyx': bbox}


def uuid_of(r):
    return r['uuid'] if isinstance(r, dict) else r.uuid


def track_uuids(store):
    return {uuid_of(r) for r in store.select_objects(object_kind='track', fields=['uuid'])}


ok = True
t = time.time()
with ObjectStore.open(run, author='protonjls') as store:
    before = track_uuids(store)
    rep['tracks_before'] = len(before)
    r = store.ingest_geometry_source('track', src, coordinate_context={'volume_uuid': '20251211183505', 'scale_factor': 0.25})
    r = dict(r) if not isinstance(r, dict) else r
    probs = r.get('problems') or []
    rep['ingest'] = {'ingested': r.get('ingested') if not isinstance(r.get('ingested'), (list, dict)) else len(r.get('ingested')),
                     'problems': len(probs), 'first_problems': [str(p)[:300] for p in probs[:5]],
                     'fatal_error': r.get('fatal_error'), 'keys': sorted(r)}
    after = track_uuids(store)
rep['ingest_seconds'] = round(time.time() - t, 1)
new = sorted(after - before)
rep['tracks_after'] = len(after)
rep['new_tracks'] = len(new)
rep['lost_tracks'] = len(before - after)
if r.get('fatal_error') or not new or before - after:
    ok = False
    rep['fail'] = 'ingest: fatal error, no new tracks or lost tracks'

# bounds of new vs existing tracks (object_bounds is x, y, z)
db = sqlite3.connect(f'file:{run}?mode=ro', uri=True)
q = ("select count(*), min(b.min_x), min(b.min_y), min(b.min_z), max(b.max_x), max(b.max_y), max(b.max_z) "
     "from objects o join object_bounds b on b.object_id = o.id where o.kind = 'track' and o.created_by {} 'protonjls'")
rep['bounds_new_xyz'] = list(db.execute(q.format('=')).fetchone())
rep['bounds_old_xyz'] = list(db.execute(q.format('!=')).fetchone())
z0, y0, x0, z1, y1, x1 = bbox
old_maxz = rep['bounds_old_xyz'][6]
f = 1.0 if old_maxz < 8398 * 1.1 else 4.0
rep['frame_factor_vs_L2'] = f
rep['old_in_window'] = db.execute(
    "select count(*) from objects o join object_bounds b on b.object_id = o.id where o.kind = 'track' "
    "and o.created_by != 'protonjls' and b.min_z >= ? and b.max_z < ?", (z0 * f, z1 * f)).fetchone()[0]
db.close()
n, mnx, mny, mnz, mxx, mxy, mxz = rep['bounds_new_xyz']
sl = 0.02
inside = (mnz >= z0 * f - sl * (z1 - z0) * f and mxz <= z1 * f + sl * (z1 - z0) * f and
          mny >= y0 * f - sl * (y1 - y0) * f and mxy <= y1 * f + sl * (y1 - y0) * f and
          mnx >= x0 * f - sl * (x1 - x0) * f and mxx <= x1 * f + sl * (x1 - x0) * f)
span = (mxz - mnz) / ((z1 - z0) * f)
rep['new_inside_bbox'] = bool(inside)
rep['new_z_span_share'] = round(span, 3)
if n != len(new):
    rep['note_count'] = f'object_bounds rows for created_by protonjls {n} != new uuids {len(new)}'
if not inside or span < 0.8:
    ok = False
    rep['fail'] = rep.get('fail', '') + ' | new-track bounds not inside the bbox in the existing tracks frame'

if resolve_dir and ok:
    sys.path.insert(0, resolve_dir)
    import object_store_inputs as osi
    t = time.time()
    with ObjectStore.open(run, author='protonjls') as store:
        sel = osi.resolve_selector(store, 'track', osi.Selector(uuids=tuple(new), tags=None))
    rep['resolve_seconds'] = round(time.time() - t, 1)
    rep['resolved'] = len(sel)
    if set(sel) != set(new):
        ok = False
        rep['fail'] = rep.get('fail', '') + ' | resolve_selector did not return exactly the new UUIDs'

blob = json.dumps(new).encode()
rep['uuids_sha256'] = hashlib.sha256(blob).hexdigest()
open(uout, 'wb').write(blob)
rep['ok'] = ok
json.dump(rep, open(rout, 'w'), indent=1)
print(json.dumps(rep))
sys.exit(0 if ok else 1)
