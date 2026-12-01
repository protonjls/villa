#!/usr/bin/env python3
"""B step 2 sizing: which published PHerc0332 files does one dataset arm need?
Downloads repro/members.sha256, repro/delta/*.members.sha256 and the arm's dataset_manifest.json (+ mtimes)
into WORK, resolves every content entry by sha256 like assemble_arm.py, and reports the loose files and
archives the assembly reads (count, bytes). Writes needed_loose.txt and needed_archives.txt to OUT."""
import json, os, sys, urllib.request, collections, gzip
B = 'https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/'
arm, work, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(work, exist_ok=True); os.makedirs(out, exist_ok=True)
def get(rel):
    dst = os.path.join(work, rel)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        urllib.request.urlretrieve(B + rel, dst + '.part'); os.rename(dst + '.part', dst)
    return dst
for rel in ['repro/members.sha256', 'repro/delta/lasagna_inputs.members.sha256', 'repro/delta/other.members.sha256',
            f'repro/arms/{arm}/dataset_manifest.json', f'repro/arms/{arm}/mtimes.json.gz', 'INVENTORY.json']:
    get(rel)
idx = {}
sizes = {}
for fn, prefix in [('repro/members.sha256', ''), ('repro/delta/lasagna_inputs.members.sha256', 'repro/'),
                   ('repro/delta/other.members.sha256', 'repro/')]:
    for line in open(os.path.join(work, fn)):
        h, size, p = line.rstrip('\n').split('  ', 2)
        if h.startswith('symlink:'): continue
        src = tuple((prefix + p).split('::', 1)) if '::' in p else prefix + p
        idx.setdefault(h, []).append((int(size), src))
inv = json.load(open(os.path.join(work, 'INVENTORY.json')))
for e in inv['entries']:
    sizes[e['path']] = e.get('bytes', 0)
man = json.load(open(os.path.join(work, f'repro/arms/{arm}/dataset_manifest.json')))
ents = man['entries']
print('arm', arm, 'entries', len(ents), 'arm_dir', man['arm_dir'])
types = collections.Counter('file' if e[1] == 'file' else ('dirlink' if e[2] is None else 'filelink') for e in ents)
print('types', dict(types))
need = {}
unres = 0; total = 0
for path, typ, h, size in ents:
    if h is None: continue
    total += size
    c = [x for x in idx.get(h, []) if x[0] == size]
    if not c: unres += 1; continue
    need.setdefault(h, c)
print('content entries bytes', total / 1e9, 'GB; unique hashes', len(need), 'unresolvable', unres)
loose = {}; arch = collections.defaultdict(lambda: [0, 0])
for h, c in need.items():
    l = [x for x in c if isinstance(x[1], str)]
    if l:
        loose[l[0][1]] = l[0][0]
    else:
        a, m = c[0][1]; arch[a][0] += 1; arch[a][1] += c[0][0]
print('loose files', len(loose), 'bytes', sum(loose.values()) / 1e9, 'GB')
top = collections.Counter(); topb = collections.Counter()
for p, s in loose.items():
    k = '/'.join(p.split('/')[:2]); top[k] += 1; topb[k] += s
for k, v in topb.most_common(40): print(f'  loose {v/1e9:8.3f} GB {top[k]:7d} {k}')
print('archives', len(arch))
for a, (n, b) in sorted(arch.items(), key=lambda t: -t[1][1]):
    print(f'  arch {sizes.get(a, -1)/1e9:8.3f} GB on server, members used {n} ({b/1e9:.3f} GB) {a}')
with open(os.path.join(out, 'needed_loose.txt'), 'w') as f:
    for p, s in sorted(loose.items()): f.write(f'{s}\t{p}\n')
with open(os.path.join(out, 'needed_archives.txt'), 'w') as f:
    for a, (n, b) in sorted(arch.items()): f.write(f'{sizes.get(a, -1)}\t{n}\t{b}\t{a}\n')
print('inventory files', inv.get('files'), 'total GB', inv.get('total_bytes', 0) / 1e9)
