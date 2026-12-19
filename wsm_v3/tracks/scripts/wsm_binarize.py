#!/usr/bin/env python3
"""Binarize a winding surface model band array (zarr v2, uint8, blosc, '.'-separated chunk keys) into the layout
extract_surface_tracks.py's direct GPU reader takes: zarr v2 uint8, blosc zstd, '/'-separated keys, fill 0, same shape
and chunks; voxel = 1 where band >= THR. Chunks absent in the input stay absent (fill 0).
usage: wsm_binarize.py BAND_ARRAY_DIR OUT_ARRAY_DIR THR [--zrange Z0 Z1]  (prints a JSON summary)"""
import argparse, json, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import numcodecs

ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('thr', type=int)
ap.add_argument('--workers', type=int, default=8)
a = ap.parse_args()
meta = json.load(open(os.path.join(a.src, '.zarray')))
assert meta['zarr_format'] == 2 and meta['dtype'] == '|u1' and meta.get('filters') is None, meta
sep = meta.get('dimension_separator', '.')
cs = meta['chunks']
dec = numcodecs.get_codec(meta['compressor'])
enc = numcodecs.Blosc(cname='zstd', clevel=1, shuffle=numcodecs.Blosc.SHUFFLE)
out_meta = dict(meta, compressor=enc.get_config(), dimension_separator='/', fill_value=0)
os.makedirs(a.dst, exist_ok=True)
json.dump(out_meta, open(os.path.join(a.dst, '.zarray'), 'w'), indent=1)
keys = []
for root, dirs, files in os.walk(a.src):
    for f in files:
        if f.startswith('.'):
            continue
        rel = os.path.relpath(os.path.join(root, f), a.src)
        keys.append(rel)


def one(rel):
    idx = rel.replace(os.sep, '.').split('.') if sep == '/' else rel.split('.')
    raw = open(os.path.join(a.src, rel), 'rb').read()
    arr = np.frombuffer(dec.decode(raw), dtype=np.uint8)
    assert arr.size == cs[0] * cs[1] * cs[2], (rel, arr.size)
    b = (arr >= a.thr).astype(np.uint8)
    n_fg, n_nz = int(b.sum()), int((arr > 0).sum())
    if n_fg:
        d = os.path.join(a.dst, idx[0], idx[1]); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, idx[2]), 'wb') as fh:
            fh.write(enc.encode(b))
    return n_fg, n_nz


with ThreadPoolExecutor(a.workers) as ex:
    res = list(ex.map(one, keys))
fg = sum(r[0] for r in res); nz = sum(r[1] for r in res)
print(json.dumps({'chunks_in': len(keys), 'chunks_out': sum(1 for r in res if r[0]), 'thr': a.thr,
                  'foreground_voxels': fg, 'nonzero_band_voxels': nz,
                  'foreground_share_of_nonzero': fg / max(nz, 1)}))
