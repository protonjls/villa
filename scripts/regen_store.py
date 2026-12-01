#!/usr/bin/env python3
"""regen_store.py FROZEN_SRC DBM MTIMES_JSON_GZ MEMBERS_SHA256 REL_DBM
Rebuild the packed track store (<dbm>.vctracks/) beside DBM with the frozen loader's own writer
(tracks.write_packed_track_store), after setting the DBM's mtime to the published one (the store's
metadata.json records name/size/mtime_ns of the DBM). Then sha256 every store file against the
published members list. Exit 0 only if every file matches byte for byte.
Used when the data server refuses (HTTP 403) the published store files."""
import gzip, hashlib, json, os, sys
src, dbm_path, mtimes, members, rel = sys.argv[1:6]
sys.path.insert(0, os.path.join(src, 'spiral-fitting'))
import tracks  # frozen source

mt = json.load(gzip.open(mtimes, 'rt'))
ns = int(mt[rel])
os.utime(dbm_path, ns=(ns, ns))
store = tracks.track_store_path(dbm_path)
if store.exists():
    sys.exit(f'{store} exists; refusing to overwrite')
tracks.write_packed_track_store(dbm_path, show_progress=False)
want = {}
prefix = rel + tracks.TRACK_STORE_SUFFIX + '/'
for line in open(members):
    h, s, p = line.rstrip('\n').split('  ', 2)
    if p.startswith(prefix):
        want[p[len(prefix):]] = (h, int(s))
bad = 0
have = sorted(os.listdir(store))
for name in sorted(set(want) | set(have)):
    path = store / name
    if name not in want or not path.is_file():
        print(f'BAD {name}: {"not published" if name not in want else "not written"}'); bad += 1; continue
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    ok = h.hexdigest() == want[name][0] and path.stat().st_size == want[name][1]
    bad += not ok
    print(f'{"OK " if ok else "BAD"} {name} {path.stat().st_size} {h.hexdigest()[:16]}')
    if ok:  # same mtime as published, like every other assembled file
        rn = int(mt.get(prefix + name, ns)); os.utime(path, ns=(rn, rn))
print(f'regen store {rel}: {len(want)} published files, {bad} bad')
sys.exit(1 if bad else 0)
