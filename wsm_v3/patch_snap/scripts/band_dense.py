#!/usr/bin/env python3
"""Dense uint8 copy of a winding surface model band window, for memory-mapped sampling (patch_snap.py).
Reads BAND_TAR (seekable; members fields.zarr/band/.zarray and '.'-separated chunk keys, zarr v2 uint8, global L2 zyx)
once and writes OUT_NPY of shape z1-z0, y1-y0, x1-x0 (absent chunks stay 0); prints a JSON summary.
usage: band_dense.py BAND_TAR OUT_NPY Z0 Y0 X0 Z1 Y1 X1"""
import json, sys, tarfile
import numpy as np
import numcodecs

tarp, outp = sys.argv[1], sys.argv[2]
z0, y0, x0, z1, y1, x1 = (int(v) for v in sys.argv[3:9])
o = np.array([z0, y0, x0]); e = np.array([z1, y1, x1])
out = np.lib.format.open_memmap(outp, mode='w+', dtype=np.uint8, shape=tuple(int(v) for v in e - o))
meta = dec = cs = None
n = used = 0
with tarfile.open(tarp, 'r:') as tf:  # seekable: the tar may store .zarray after the chunks
    pre = 'fields.zarr/band/'
    ms = [m for m in tf.getmembers() if m.isfile() and m.name.startswith(pre)]
    zm = [m for m in ms if m.name[len(pre):] == '.zarray']
    assert len(zm) == 1, 'no .zarray'
    meta = json.load(tf.extractfile(zm[0]))
    assert meta['zarr_format'] == 2 and meta['dtype'] == '|u1' and meta.get('filters') is None, meta
    assert meta.get('order', 'C') == 'C' and meta.get('dimension_separator', '.') == '.', meta
    dec = numcodecs.get_codec(meta['compressor']); cs = np.array(meta['chunks'])
    for m in sorted(ms, key=lambda m: m.offset_data):
        leaf = m.name[len(pre):]
        if leaf.startswith('.'):
            continue
        idx = np.array([int(v) for v in leaf.split('.')])
        lo = idx * cs; hi = lo + cs
        a = np.maximum(lo, o); b = np.minimum(hi, e)
        n += 1
        if (b <= a).any():
            continue
        arr = np.frombuffer(dec.decode(tf.extractfile(m).read()), dtype=np.uint8).reshape(tuple(cs))
        out[a[0] - o[0]:b[0] - o[0], a[1] - o[1]:b[1] - o[1], a[2] - o[2]:b[2] - o[2]] = \
            arr[a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1], a[2] - lo[2]:b[2] - lo[2]]
        used += 1
out.flush()
print(json.dumps({'chunks_seen': n, 'chunks_used': used, 'shape': list(map(int, e - o)), 'origin': list(map(int, o)),
                  'zarr_shape': meta['shape'], 'chunks': meta['chunks'],
                  'sample_nonzero_share_z_mid': float((out[(z1 - z0) // 2] > 0).mean())}))
