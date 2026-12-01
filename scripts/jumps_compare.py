#!/usr/bin/env python3
"""Where do the slice-scorer 'jumps' (|dW| > 0.5 between consecutive scored line points, diag_slices step 8) sit,
and are they new in an arm compared with a control fit?

    tools/b/py.sh tools/b/jumps_compare.py DIAG_DIR CONTROL_NAME ARM_NAME [ARM_NAME ...] [--fig OUT.png]

Reads DIAG_DIR/points_<NAME>.npz (diag_slices.py). Per arm: jump count, jumps/1k, size histogram (|dW| rounded),
radius / z distribution, how many coincide (same line, within +-2 point indices) with a control jump, per-line
counts for the lines that gain most, and whether a jump is a step that persists (residual stays shifted after it)
or a spike (comes back within 3 points)."""
import sys
import numpy as np

args = [x for x in sys.argv[1:] if not x.startswith('--')]
fig = sys.argv[sys.argv.index('--fig') + 1] if '--fig' in sys.argv else None
if fig in args:
    args.remove(fig)
D, ctrl, arms = args[0], args[1], args[2:]


def jumps(name):
    p = np.load(f'{D}/points_{name}.npz')
    out = []                                         # (line, idx_in_scored, z, r_umb, rev, dW, kind)
    per_line = {}
    npts = 0
    for li in np.unique(p['line']):
        m = (p['line'] == li) & p['scored']
        W = p['W'][m]; z = p['z'][m]; r = p['r_umb'][m]; rev = p['rev'][m]
        npts += len(W)
        d = np.diff(W)
        idx = np.nonzero(np.abs(d) > 0.5)[0]
        per_line[int(li)] = len(idx)
        for i in idx:
            back = np.abs(W[min(len(W) - 1, i + 4)] - W[max(0, i - 2)]) < 0.5   # spike: returns within 3 points
            out.append((int(li), int(i), float(z[i]), float(r[i]), float(rev[i]), float(d[i]), 'spike' if back else 'step'))
    return out, per_line, npts


C, Cpl, Cn = jumps(ctrl)
cset = {(l, i) for l, i, *_ in C}
print(f'control {ctrl}: {len(C)} jumps over {Cn} points = {1000 * len(C) / Cn:.2f}/1k; '
      f'spikes {sum(k == "spike" for *_, k in C)}, steps {sum(k == "step" for *_, k in C)}')
redges = [0, 230, 400, 600, 800, 1000, 1200, 1600, 2000]
for a in arms:
    J, pl, n = jumps(a)
    shared = sum(any((l, i + o) in cset for o in range(-2, 3)) for l, i, *_ in J)
    print(f'\n== {a}: {len(J)} jumps over {n} points = {1000 * len(J) / n:.2f}/1k; shared with control (+-2 pts) {shared}; new {len(J) - shared}')
    print('   kind: ' + ' '.join(f'{k}:{sum(x[-1] == k for x in J)}' for k in ('spike', 'step')) +
          f'   (control spikes {sum(x[-1] == "spike" for x in C)} steps {sum(x[-1] == "step" for x in C)})')
    h = np.round(np.abs([x[5] for x in J])).astype(int); hc = np.round(np.abs([x[5] for x in C])).astype(int)
    print('   |dW| rounded: arm ' + ' '.join(f'{k}:{int((h == k).sum())}' for k in sorted(set(h) | set(hc))) +
          '   control ' + ' '.join(f'{k}:{int((hc == k).sum())}' for k in sorted(set(h) | set(hc))))
    ra = np.array([x[3] for x in J]); rc = np.array([x[3] for x in C])
    print('   by umbilicus radius: ' + '  '.join(f'[{lo},{hi}) {int(((ra >= lo) & (ra < hi)).sum())}/{int(((rc >= lo) & (rc < hi)).sum())}'
                                            for lo, hi in zip(redges[:-1], redges[1:])) + '  (arm/control)')
    za = np.array([x[2] for x in J]); zc = np.array([x[2] for x in C])
    ze = np.linspace(min(za.min(), zc.min()), max(za.max(), zc.max()) + 1, 7).astype(int)
    print('   by z: ' + '  '.join(f'[{lo},{hi}) {int(((za >= lo) & (za < hi)).sum())}/{int(((zc >= lo) & (zc < hi)).sum())}'
                               for lo, hi in zip(ze[:-1], ze[1:])))
    gain = sorted(((pl[l] - Cpl.get(l, 0), l) for l in pl), reverse=True)[:8]
    print('   lines gaining most (line: arm/control): ' + ' '.join(f'{l}:{pl[l]}/{Cpl.get(l, 0)}' for g, l in gain))
    lines_with = sum(v > 0 for v in pl.values()); clines = sum(v > 0 for v in Cpl.values())
    print(f'   lines with any jump: arm {lines_with} / control {clines} of {len(pl)}')

if fig:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f, axs = plt.subplots(1, len(arms) + 1, figsize=(5 * (len(arms) + 1), 4.5), squeeze=False)
    for ax, (nm, J) in zip(axs[0], [(ctrl, C)] + [(a, jumps(a)[0]) for a in arms]):
        p = np.load(f'{D}/points_{nm}.npz')
        ax.scatter(p['x'][::20], p['y'][::20], s=0.2, c='0.8')
        if J:
            l = np.array([x[0] for x in J]); i = np.array([x[1] for x in J])
            xs = []; ys = []
            for li, ii in zip(l, i):
                m = (p['line'] == li) & p['scored']
                xs.append(p['x'][m][ii]); ys.append(p['y'][m][ii])
            ax.scatter(xs, ys, s=4, c=['r' if x[-1] == 'step' else 'b' for x in J])
        ax.set_title(f'{nm}: {len(J)} jumps (red step, blue spike)'); ax.set_aspect('equal'); ax.invert_yaxis()
    f.tight_layout(); f.savefig(fig, dpi=110)
    print('wrote', fig)
