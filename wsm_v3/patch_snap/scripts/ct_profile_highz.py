#!/usr/bin/env python3
"""Split finished ct_profile.py blocks at the z cut of winding surface model v3's training data.
usage: ct_profile_highz.py full/profiles.npz full/blocks.json
Cut: villa 4aedfb258 atlas_surface/certify_wrap_ids.py compute_z_cut = (2 * z_max) // 3; L2 z_max 8398 -> 5598.
Added after the run's own split had been seen; the cut comes from the training code."""
import json, sys
import numpy as np
d = np.load(sys.argv[1]); B = json.load(open(sys.argv[2]))['blocks']
off = d['offs']; win = np.abs(off) <= 10; z0 = d['slabs'] * 128; CUT = 2 * 8398 // 3
arms = [k[2:] for k in d.files if k.startswith('S_')]
A = lambda s, n: float(np.ptp(s[win] / max(n, 1)))
for lab, m in ((f'above z {CUT} (not in WSM v3 training)', z0 >= CUT), (f'below z {CUT}', z0 + 128 <= CUT)):
    print(f'{lab}: slabs z ' + ', '.join(f'{z}-{z + 128}' for z in z0[m] if d['N_N16'][z0 == z].sum()))
    p = {a: A(d[f'S_{a}'][m].sum((0, 1)), d[f'N_{a}'][m].sum()) for a in arms}
    print('  pooled A: ' + '  '.join(f'{a} {v:.2f}' for a, v in p.items()))
    b = [x for x in B if m[x['si']]]
    for x, y in (('S16A', 'N16'), ('N16R32s2', 'N16'), ('shift3', 'S16A'), ('jitter2', 'S16A')):
        print(f'  blocks {x} > {y}: {sum(k[x] > k[y] for k in b)} of {len(b)}; median relative {np.median([k[x] / k[y] - 1 for k in b]):+.1%}')
