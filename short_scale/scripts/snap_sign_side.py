import sys, numpy as np
offs = np.arange(-30, 31, dtype=float)
def ridges(prof, thr, prom, W):
    s = prof.copy(); s[:, 1:-1] = 0.25 * prof[:, :-2] + 0.5 * prof[:, 1:-1] + 0.25 * prof[:, 2:]
    n, m = s.shape
    pad = np.pad(s, ((0, 0), (W, W)), mode='edge')
    win = np.lib.stride_tricks.sliding_window_view(pad, W + 1, axis=1)
    lm = win[:, :m].min(-1); rm = win[:, W:W + m].min(-1)
    pk = np.zeros_like(s, bool); pk[:, 1:-1] = (s[:, 1:-1] >= s[:, :-2]) & (s[:, 1:-1] > s[:, 2:])
    return pk & (s >= thr) & (s - np.maximum(lm, rm) >= prom)
def nearest(mask, t):
    d = np.where(mask, np.abs(offs[None] - t[:, None]), np.inf); j = d.argmin(1)
    return offs[j], np.isfinite(d[np.arange(len(j)), j])
for p in sys.argv[1:]:
    d = np.load(p); prof = d['prof'].astype(float); r = d['res'].astype(float); dr = float(d['dr'])
    orig = np.abs(r) <= 0.25; tol = 0.25 * dr
    mk = ridges(prof, 64, 16, 8)
    out = [p.split('/')[-1], f'orig {orig.mean():.4f}']
    for sgn in (-1, 1):
        o_s, hs = nearest(mk, sgn * r * dr)
        sn = np.where(hs, np.abs(o_s) <= tol, orig)
        out.append(f'snap(o={sgn:+d}*res*dr) {sn.mean():.4f} rec {sn[~orig].mean():.3f} brk {(~sn[orig]).mean():.3f}')
    o0, h0 = nearest(mk, np.zeros(len(r)))
    out.append(f'oracle(ridge within tol of line) {(h0 & (np.abs(o0) <= tol)).mean():.4f}')
    # mean profile by res sign in band
    for lo, hi in ((0.25, 0.75), (-0.75, -0.25)):
        b = (r > lo) & (r < hi)
        mp = prof[b].mean(0)
        out.append(f'res in ({lo},{hi}) n={b.sum()} prof@-10..+10 step5: ' + ' '.join(f'{mp[30+k]:.0f}' for k in (-10, -5, 0, 5, 10)))
    print('\n  '.join(out))
print('--- tolerance sensitivity and ridge side')
for p in sys.argv[1:]:
    d = np.load(p); prof = d['prof'].astype(float); r = d['res'].astype(float); dr = float(d['dr'])
    mk = ridges(prof, 64, 16, 8)
    o_s, hs = nearest(mk, -r * dr)
    o0, h0 = nearest(mk, np.zeros(len(r)))
    for tw in (0.15, 0.2, 0.25, 0.3, 0.35):
        orig = np.abs(r) <= tw; tol = tw * dr
        sn = np.where(hs, np.abs(o_s) <= tol, orig)
        print(f'{p.split("/")[-1]} tol {tw} ({tol:.1f} vx): orig {orig.mean():.4f} snap {sn.mean():.4f} gain {sn.mean()-orig.mean():+.4f}')
    for lo, hi in ((0.25, 0.5), (0.5, 0.75), (0.75, 1.25)):
        b = (np.abs(r) > lo) & (np.abs(r) <= hi) & h0 & (np.abs(o0) <= 12)
        same = np.sign(o0[b]) == np.sign(-r[b])
        print(f'  |res| in ({lo},{hi}] n={b.sum()}: nearest ridge to line (within 12 vx) on fit side {same.mean():.3f}; median |o0| {np.median(np.abs(o0[b])):.1f} vx')
    b = (np.abs(r) <= 0.1) & h0 & (np.abs(o0) <= 12)
    print(f'  |res|<=0.1 n={b.sum()}: median |o0| {np.median(np.abs(o0[b])):.1f} vx, share |o0|<=2 {(np.abs(o0[b])<=2).mean():.3f}')
