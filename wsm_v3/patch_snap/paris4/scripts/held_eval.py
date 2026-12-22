"""Score fitted spiral checkpoints on PHercParis4 truth the fit never read: human relative/absolute windings and the team's
eval fibres. Rules in doc/research/paris4/PLAN.md. cwd = villa spiral-fitting.
usage: held_eval.py HELD_DIR UMBILICUS OUT.json [Z0 Z1] NAME=ckpt ..."""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.getcwd())
import flatten_spiral_checkpoint as fsc
from checkpoint_io import load_checkpoint_cpu
held, umb, out = sys.argv[1:4]; Z0, Z1 = 14000, 16000; arms = [a.split('=', 1) for a in sys.argv[4:]]
torch.set_grad_enabled(False); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
C = []
for f in ('relative_windings.json', 'abs_winding.json'):
    for k, c in json.load(open(f'{held}/{f}'))['collections'].items():
        P = sorted((p['wind_a'], *p['p'][::-1]) for p in c['points'].values() if Z0 <= p['p'][2] < Z1 and p.get('wind_a') is not None)
        if len(P) >= 3: C.append((f'{f[:3]}:{k}', np.array(P)))
F = []
for n, (p, hv) in sorted(pickle.load(open(f'{held}/eval_fibers.pkl', 'rb')).items()):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = np.arange(0, s[-1], 20.); p = np.stack([np.interp(q, s, p[:, i]) for i in range(3)], -1)
    m = (p[:, 0] >= Z0) & (p[:, 0] < Z1)
    if m.sum() >= 10:   # longest run inside the window
        e = np.flatnonzero(np.diff(np.r_[0, m, 0])); a, b = max(zip(e[::2], e[1::2]), key=lambda t: t[1] - t[0])
        if b - a >= 10: F.append((n, p[a:b], hv))
print('collections', len(C), 'points', sum(len(c) for _, c in C), '| fibres', len(F), 'points', sum(len(p) for _, p, _ in F), flush=True)
def w_of(t, dr, p):
    s = t(torch.from_numpy(np.asarray(p, np.float32)).to(dev)).double().cpu().numpy(); th = np.arctan2(s[:, 1], s[:, 2])
    return np.hypot(s[:, 1], s[:, 2]) / dr - np.unwrap(th) / (2 * np.pi)
R = {}
for name, path in arms:
    ck = load_checkpoint_cpu(path); m = fsc._build_model(ck, fsc._checkpoint_config(ck), Path(umb), dev); t = m.get_slice_to_spiral_transform(); dr = float(m.get_dr_per_winding())
    E, G, A, per = [], [], [], {}
    for k, c in C:
        w = w_of(t, dr, c[:, 1:]); e = w - c[:, 0]; med = np.median(e); r = e - np.round(med); E.append(r); G.append(e - med)
        one = np.abs(np.diff(c[:, 0]) - 1) < 1e-6; A.append(np.abs(np.diff(w)[one] - 1)); per[k] = [round(float(v), 4) for v in r]
    off, pf = [], {}
    for n, p, hv in F: w = w_of(t, dr, p); d = np.abs(w - np.median(w)); off.append(d); pf[n] = [int((d > .5).sum()), len(d), hv]
    E, G, A, O = map(np.concatenate, (E, G, A, off))
    R[name] = dict(dr=dr, f025=float((np.abs(E) < .25).mean()), f05=float((np.abs(E) < .5).mean()), f025_median=float((np.abs(G) < .25).mean()), f05_median=float((np.abs(G) < .5).mean()),
                   med_abs=float(np.median(np.abs(E))), step025=float((A < .25).mean()), steps=len(A), points=len(E), fibre_off=float((O > .5).mean()), fibre_off_n=int((O > .5).sum()), fibre_f025=float((O < .25).mean()), fibre_points=len(O), per=per, fibres=pf)
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in R[name].items() if k not in ('per', 'fibres')}, flush=True)
json.dump(R, open(out, 'w'))
