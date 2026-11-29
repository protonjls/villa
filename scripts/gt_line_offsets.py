#!/usr/bin/env python3
"""Per-line CT translation of the PHerc0332 slice lines (from gt_pred_align.py's ct_per_line) against line z and
tracing order (file sequence number).   tools/b/py.sh tools/b/gt_line_offsets.py DATA PRED_ALIGN_NPZ"""
import glob, json, sys
import numpy as np
fs = sorted(glob.glob(f'{sys.argv[1]}/slice_lines/PHerc0332_vcslices.volpkg.json/*.json'))
z = np.array([np.median(np.array(json.load(open(f))['line_points'], float)[:, 2]) / 4 for f in fs]); seq = np.array([int(f[-9:-5]) for f in fs])
pl = np.load(sys.argv[2])['ct_per_line']; tx, ty = pl[:, 1], pl[:, 2]
print(f'{len(pl)} lines; corr(ty, z) {np.corrcoef(ty, z)[0, 1]:.2f}  corr(ty, seq) {np.corrcoef(ty, seq)[0, 1]:.2f}  corr(tx, z) {np.corrcoef(tx, z)[0, 1]:.2f}  corr(z, seq) {np.corrcoef(z, seq)[0, 1]:.2f}')
r = ty - np.polyval(np.polyfit(z, ty, 1), z); print(f'corr(ty after removing a linear z trend, seq) {np.corrcoef(r, seq)[0, 1]:.2f}; ty slope {np.polyfit(z, ty, 1)[0] * 1000:+.2f} per 1000 L2 z')
print('seq  z(L2)  tx  ty  (L2 voxels)')
for i in np.argsort(seq): print(f'{seq[i]}  {z[i]:.0f}  {tx[i]:+.2f}  {ty[i]:+.2f}')
