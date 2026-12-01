#!/usr/bin/env python3
"""Merge compact winding-inference stores (one per z shard, same fit checkpoint and model) into one store the frozen
s1_f327 fit loads (winding_supervision.WindingInferenceStore): shards renamed <k>_<name>, shard list concatenated,
ray/crossing counts summed, source_attributes merged (z_range = union, per-shard values kept under 'merged_from'),
fingerprint recomputed with the loader's identity rule (drop fingerprint, elapsed_seconds, export_workers,
rays_per_task, shard elapsed_seconds; canonical sorted-key compact JSON, sha256). Array files are copied unchanged and
re-hashed against their shard manifests.
    python merge_wind_stores.py OUT_DIR STORE_DIR [STORE_DIR ...]"""
import copy, hashlib, json, os, shutil, sys

out, srcs = sys.argv[1], sys.argv[2:]
assert srcs and not os.path.exists(out), 'usage: OUT_DIR (new) STORE_DIR...'

def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

mans = [json.load(open(f'{s}/manifest.json')) for s in srcs]
SAME = ('artifact_type', 'format_version', 'coordinate_order', 'coordinate_space', 'anchor_sample', 'center_native_column',
        'center_transverse_sample', 'edge_margin', 'edge_trim', 'export_mode')
SAME_SRC = ('fit_checkpoint', 'model_ckpt', 'dr_per_winding', 'ray_length', 'native_columns', 'transverse_size', 'spacing',
            'sampling', 'volume_scale', 'umbilicus', 'crossing_sigma_wv', 'column_stride', 'phase_dtype', 'seed_windings')
for k in SAME:
    vals = {json.dumps(m.get(k), sort_keys=True) for m in mans}
    assert len(vals) == 1, f'{k} differs between stores: {vals}'
for k in SAME_SRC:
    vals = {json.dumps(m['source_attributes'].get(k), sort_keys=True) for m in mans}
    assert len(vals) == 1, f'source_attributes.{k} differs between stores: {vals}'
os.makedirs(out)
merged = copy.deepcopy(mans[0])
merged['shards'] = []
merged['num_rays'] = 0
merged['num_crossings'] = 0
merged['elapsed_seconds'] = float(sum(m.get('elapsed_seconds', 0) for m in mans))
sa = merged['source_attributes']
zr = [m['source_attributes']['z_range'] for m in mans]
sa['z_range'] = [min(z[0] for z in zr), max(z[1] for z in zr)]
for k in ('num_available_slabs', 'num_slabs'):
    sa[k] = int(sum(m['source_attributes'][k] for m in mans))
sa['merged_from'] = [{'store': os.path.basename(os.path.normpath(s)), 'fingerprint': m['fingerprint'],
                      'source_identity': m.get('source_identity'), 'z_range': m['source_attributes']['z_range'],
                      'seed_rays_sha256': m['source_attributes'].get('seed_rays_sha256'),
                      'reference_zarr': m['source_attributes'].get('reference_zarr'),
                      'num_rays': m['num_rays'], 'num_crossings': m['num_crossings']} for s, m in zip(srcs, mans)]
for k in ('seed_rays_sha256', 'reference_zarr'):
    sa.pop(k, None)
merged['source_identity'] = digest([m.get('source_identity') for m in mans])
for k, (s, m) in enumerate(zip(srcs, mans)):
    for sh in m['shards']:
        sh = copy.deepcopy(sh)
        name = f'{k}_{sh["name"]}'
        os.makedirs(f'{out}/{name}')
        for desc in sh['arrays'].values():
            src = f'{s}/{sh["name"]}/{desc["file"]}'
            assert sha(src) == desc['sha256'], f'checksum mismatch {src}'
            shutil.copy2(src, f'{out}/{name}/{desc["file"]}')
        if os.path.exists(f'{s}/{sh["name"]}/manifest.json'):
            shutil.copy2(f'{s}/{sh["name"]}/manifest.json', f'{out}/{name}/manifest.json')
        sh['name'] = name
        merged['shards'].append(sh)
        merged['num_rays'] += int(sh['num_retained_rays'])
        merged['num_crossings'] += int(sh['num_crossings'])
assert merged['num_rays'] == sum(int(m['num_rays']) for m in mans)
assert merged['num_crossings'] == sum(int(m['num_crossings']) for m in mans)
ident = copy.deepcopy(merged)
for k in ('fingerprint', 'elapsed_seconds', 'export_workers', 'rays_per_task'):
    ident.pop(k, None)
for sh in ident['shards']:
    sh.pop('elapsed_seconds', None)
merged['fingerprint'] = digest(ident)
json.dump(merged, open(f'{out}/manifest.json', 'w'), indent=1, sort_keys=True)
print(f'merged {len(srcs)} stores -> {out}: {len(merged["shards"])} shards, {merged["num_rays"]} rays, '
      f'{merged["num_crossings"]} crossings, z {sa["z_range"]}, fingerprint {merged["fingerprint"]}')
