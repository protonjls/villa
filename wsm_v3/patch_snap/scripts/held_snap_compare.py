#!/usr/bin/env python3
"""Per-patch compare of the four held passes of runs/held-snap-b (N16P, N16H, S16H, S16P; seed 1).
P = held patches at stored positions, H = held patches moved onto WSM v3 band ridges by patch_snap.py."""
import glob, json, sys
run = sys.argv[1] if len(sys.argv) > 1 else 'runs/held-snap-b'
sc = {}
for a in ('N16P', 'N16H', 'S16H', 'S16P'):
    sc[a] = json.load(open(glob.glob(f'{run}/runs/*Hx_Vb_{a}_s1_25k/scores_trim.json')[0]))['held_patches']
ids = sorted(sc['N16P']['patches'])
assert all(sorted(sc[a]['patches']) == ids for a in sc), 'held patch sets differ'
for a in sc:
    P = sc[a]['patches']; fa = sum(P[k]['frozen_area'] for k in ids); sa = sum(P[k]['satisfied_area'] for k in ids)
    print(f"{a}: fraction {sc[a]['fraction']:.4f}  frozen_area {fa:.1f}  satisfied_area {sa:.1f}  recomputed {sa / fa:.4f}")
fr = lambda a, k: sc[a]['patches'][k]['satisfied_area'] / sc[a]['patches'][k]['frozen_area'] if sc[a]['patches'][k]['frozen_area'] else 0.0
area = {k: sc['N16P']['patches'][k]['frozen_area'] for k in ids}; tot = sum(area.values())
same_area = sum(abs(sc['N16H']['patches'][k]['frozen_area'] - area[k]) < 1e-6 * max(area[k], 1) for k in ids)
print(f'frozen_area equal P vs H for {same_area} of {len(ids)} patches')
for lab, a, b in (('S - N, stored held (S16P - N16P)', 'S16P', 'N16P'), ('S - N, snapped held (S16H - N16H)', 'S16H', 'N16H'),
                  ('N: snapped - stored held (N16H - N16P)', 'N16H', 'N16P'), ('S: snapped - stored held (S16H - S16P)', 'S16H', 'S16P')):
    d = {k: fr(a, k) - fr(b, k) for k in ids}
    print(lab)
    for lo, hi in [(-1.01, -0.5), (-0.5, -0.1), (-0.1, -0.01), (-0.01, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 1.01)]:
        ks = [k for k in ids if lo <= d[k] < hi]
        print(f'  [{lo:+.2f},{hi:+.2f}) patches {len(ks):4d} contribution {sum(d[k] * area[k] for k in ks) / tot:+.4f}')
# patches fully satisfied / zero in each pass
for a in sc:
    z = sum(fr(a, k) < 0.01 for k in ids); f = sum(fr(a, k) > 0.99 for k in ids)
    print(f'{a}: patches < 1% satisfied {z}, > 99% satisfied {f}')
