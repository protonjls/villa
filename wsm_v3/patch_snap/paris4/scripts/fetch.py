"""PHercParis4 second-scroll test: download the inputs of one z window. stdlib only.
usage: fetch.py OUT PATCH_META.json.gz Z0 Z1"""
import gzip, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
out, pm, z0, z1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
B = 'https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/'
S3 = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
LP = 'PHercParis4/representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/'
def get(u, path=None, n=6):
    for t in range(n):
        try:
            b = urllib.request.urlopen(u, timeout=120).read()
            if path: os.makedirs(os.path.dirname(path), exist_ok=True); open(path, 'wb').write(b)
            return b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except Exception: pass
        time.sleep(1.5 * (t + 1))
    raise RuntimeError(u)
def ls(p): return [n for n in re.findall(r'<a href="([^"?]+)" title', get(B + p).decode()) if not n.startswith('.')]
def tree(p):
    r = []
    for n in ls(p): r += tree(p + n) if n.endswith('/') else [p + n]
    return r
def many(jobs, what):
    t = time.time()
    with ThreadPoolExecutor(64) as ex: r = list(ex.map(lambda j: get(*j), jobs))
    miss = [j[0] for j, b in zip(jobs, r) if b is None]
    print(f'{what}: {len(jobs)} files, {sum(len(b) for b in r if b) / 1e6:.0f} MB, missing {len(miss)} {miss[:3]}, {time.time() - t:.0f} s', flush=True)
    return miss
M = json.load(gzip.open(pm, 'rt'))
sel = sorted(k for k, m in M.items() if m['bbox'][1][2] >= z0 and m['bbox'][0][2] < z1)
print('patches selected', len(sel), flush=True)
miss = many([(f'{B}verified_patches_100226/{urllib.parse.quote(k)}/{f}', f'{out}/patches/{k}/{f}') for k in sel for f in ('x.tif', 'y.tif', 'z.tif', 'meta.json')], 'patches')
assert not miss
assert not many([(B + f, f'{out}/raw/{f}') for f in ('same_windings.json', 'relative_windings.json', 'abs_winding.json', 'umbilicus.json', 'outer_shell/meta.json', 'outer_shell/x.tif', 'outer_shell/y.tif', 'outer_shell/z.tif')], 'documents')
many([(B + f, f'{out}/raw/{f}') for f in tree('winding_inference/')], 'winding_inference')
many([(B + 'eval_fibers/' + f, f'{out}/raw/eval_fibers/{f}') for f in ls('eval_fibers/') if f.endswith('.json')], 'eval_fibers')
# Lasagna arrays, only the chunk rows the fit window needs (fit margin 160 voxels; arrays are 4 fit voxels per voxel, chunks 64)
r0, r1 = max(0, (z0 - 256) // 256), (z1 + 256) // 256
keys = []
def listing(prefix):
    ks, tok = [], None
    while True:
        q = {'list-type': '2', 'prefix': prefix}
        if tok: q['continuation-token'] = tok
        x = get(S3 + '?' + urllib.parse.urlencode(q)).decode(); ks += re.findall(r'<Key>([^<]+)</Key>', x)
        m = re.search(r'<NextContinuationToken>([^<]+)</NextContinuationToken>', x)
        if not m: return ks
        tok = m.group(1)
base = get(S3 + LP + 'PHercParis4-20260411134726-las-sd2-5b17ff6c.lasagna.json', f'{out}/las/p4.lasagna.json'); man = json.loads(base)
get(S3 + LP + 'inference.json', f'{out}/las/inference.json')
for ch in ('nx', 'ny', 'grad_mag'):
    g = man['groups'][ch]['zarr']; root = g.rsplit('/', 1)[0]
    keys += [LP + root + '/.zattrs', LP + root + '/.zgroup', LP + g + '/.zarray', LP + g + '/.zattrs']
    with ThreadPoolExecutor(16) as ex: keys += sum(ex.map(lambda r: listing(f'{LP}{g}/{r}/'), range(r0, r1 + 1)), [])
print('lasagna chunk rows', r0, r1, 'keys', len(keys), flush=True)
assert not many([(S3 + k, f'{out}/las/{k[len(LP):]}') for k in keys], 'lasagna')
print('fetch done')
