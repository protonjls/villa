"""Collect E2 (flow resolution) arm scores into one text table.

usage: python3 e2_table.py RUNS_DIR NAME=RUN[:SEED] ... > table.txt
Reads RUNS_DIR/<run>/score_Vb_M6_s<seed>_25k.log (kit scorer output), RUNS_DIR/<run>/info.txt
("Vb overrides changed", "run_reference fit ... rc=0 in N s") and the job's peak host RSS is not read.
"""
import re
import sys
from pathlib import Path


def grab(text, pat, cast=float):
    m = re.search(pat, text)
    return cast(m.group(1)) if m else None


def main():
    runs = Path(sys.argv[1])
    rows = []
    for spec in sys.argv[2:]:
        name, rest = spec.split('=', 1)
        run, _, seed = rest.partition(':')
        seed = seed or '1'
        log = (runs / run / f'score_Vb_M6_s{seed}_25k.log').read_text()
        info_p = runs / run / 'info.txt'
        info = info_p.read_text() if info_p.exists() else ''
        r = dict(
            name=name, run=run, seed=seed,
            f025=grab(log, r'SLICE all\s+f025 ([0-9.]+)'),
            f05=grab(log, r'SLICE all\s+f025 [0-9.]+ f025_cens [0-9.]+ f05 ([0-9.]+)'),
            jumps=grab(log, r'SLICE all\s+.*?jumps/1k ([0-9.]+)'),
            held_patches=grab(log, r'HELD_PATCHES ([0-9.]+)'),
            held_off=grab(log, r'ANCHORS_HELD equal_fiber_off ([0-9.]+)'),
            train_off=grab(log, r'ANCHORS_TRAIN equal_fiber_off ([0-9.]+)'),
            fit_s=grab(info, r'run_reference fit M6 s\d both rc=0 in (\d+) s', int),
            vb=(re.search(r'Vb overrides changed: (.*)', info).group(1)
                if 'Vb overrides changed' in info else '(recipe as published)'),
        )
        rows.append(r)
    cols = ['name', 'seed', 'f025', 'f05', 'jumps', 'held_patches', 'held_off', 'train_off', 'fit_s']
    print('Vb stage (Va 10k + Vb 15k steps), kit scorer, published slice lines (not moved)')
    print('f025/f05 = fraction of line points within 0.25/0.5 winding; jumps = one-winding jumps per 1000 line points;')
    print('held_patches = held-out patch score; held_off / train_off = anchors equal_fiber_off (lower is better);')
    print('fit_s = wall time of Va + Vb on one H100 MIG 2g.20gb slice (node-dependent)')
    print('\t'.join(cols))
    for r in rows:
        print('\t'.join('-' if r[c] is None else (f'{r[c]:.4f}' if isinstance(r[c], float) else str(r[c]))
                        for c in cols))
    print()
    for r in rows:
        print(f"{r['name']}: run {r['run']}; Vb overrides vs M6 recipe: {r['vb']}")


if __name__ == '__main__':
    main()
