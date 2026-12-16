#!/usr/bin/env python3
"""Vb (25k) score table for e3_fit.sh runs: TSCORE line of info.txt + Hx_Vb scores_trim.json + diag jumps/1k.
usage: n16_table.py LABEL=RUNDIR[,DIAGDIR] ...   (DIAGDIR defaults to RUNDIR; jumps = last 'jumps/1k' in DIAGDIR/diag/summary.txt)"""
import glob, json, re, sys
cols = ['arm', 'seed', 'f025', 'f05', 'held_patches', 'held_anchors_equal_fiber_off', 'held_anchors_pooled_off',
        'train_anchors_equal_fiber_off', 'steps', 'model_state_sha256[:12]', 'jumps_per_1k', 'run']
print('\t'.join(cols))
for a in sys.argv[1:]:
    label, rest = a.split('=', 1)
    run, diag = (rest.split(',') + [None])[:2]
    diag = diag or run
    info = open(f'{run}/info.txt').read()
    m = re.findall(r'TSCORE Vb_(\w+?)_s(\d)_25k f025 ([\d.]+) f05 ([\d.]+) held_patches ([\d.]+) .*? held_off ([\d.]+)', info)
    assert len(m) == 1, (run, m)
    arm, seed, f025, f05, hp, ho = m[0]
    js = glob.glob(f'{run}/runs/*_Hx_Vb_*_25k/scores_trim.json'); assert len(js) == 1, js
    d = json.load(open(js[0]))
    assert abs(d['held_patches']['fraction'] - float(hp)) < 5e-5 and abs(d['anchors_held']['equal_fiber_off_rate'] - float(ho)) < 5e-5
    try:
        jl = [l for l in open(f'{diag}/diag/summary.txt') if 'jumps/1k' in l and 'f025 ' + f025 in l]
        jumps = jl[-1].split('jumps/1k')[1].split()[0] if jl else 'n/a'
    except FileNotFoundError:
        jumps = 'n/a'
    print('\t'.join([label, seed, f025, f05, hp, ho, '%.4f' % d['anchors_held']['pooled_off_rate'],
                     '%.4f' % d['anchors_train']['equal_fiber_off_rate'], str(d['completed_steps']),
                     d['model_state_sha256'][:12], jumps, run]))
