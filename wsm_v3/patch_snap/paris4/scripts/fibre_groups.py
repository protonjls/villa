"""Which eval fibres of PHercParis4 name their coordinate frame: tag / shape / neither. Writes doc/research/paris4/fibre_groups.json"""
import json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
B = 'https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/eval_fibers/'
def get(u):
    for t in range(6):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except Exception: time.sleep(1.5 * (t + 1))
    raise RuntimeError(u)
def one(n):
    j = json.loads(get(B + n)); return n[:-5], 'tag' if 'vc_open_data_coordinate_space' in j else 'shape' if 'coordinate_base_shape_zyx' in j else 'neither'
N = [n for n in re.findall(r'<a href="([^"?]+)" title', get(B).decode()) if n.endswith('.json')]
with ThreadPoolExecutor(12) as ex: G = dict(ex.map(one, N))
json.dump(G, open(sys.argv[1], 'w'), indent=0); print(len(G), {g: list(G.values()).count(g) for g in ('tag', 'shape', 'neither')})
