#!/bin/bash
# Tracks from the winding surface model v3 band for the tracks route of the WSM build test on the PHerc0332 kit:
# band tar (wsm_band_job.sh) -> binarize band >= THR (wsm_binarize.py) -> villa extract_surface_tracks.py (GPU, Brook)
# with the kit's m7 slab geometry (downsample 2, horizontal ribbons 2 deep every 8 z, vertical slabs 4 thick every 16;
# DATA tracks/*extract.json) over z 1600-4700 -> DBM + .vctracks packed into one tar on scratch.
# Then a test ingest into a node-local copy of the kit's wc21 store (tag $TTAG, frame of the store's m7 tracks:
# volume 20251211183505, scale_factor 0.25) to check that the fit jobs can use them; the store copy is discarded.
# Run-only local changes (in the node-local env copy): the extractor's slab constants set to the kit's values, and the
# GPU worker keeps a MIG device in CUDA_VISIBLE_DEVICES instead of replacing it by the nvidia-smi index.
set -uo pipefail
PROJ=/path/to/project
SCR=/path/to/scratch
DATA=/path/to/pherc0332-kit
ENVTAR=${ENVTAR:-$SCR/envs/spiral-main-e3-a833ac554.tar}
BSIF=/path/to/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
PSIF=/path/to/sif/villa-py-d63d3e968.sif
BANDTAR=${BANDTAR:-$SCR/b/wsm/wsm-band-win-band.tar}; THR=${THR:-128}; TTAG=${TTAG:-wsm-v3-th$THR}
Z0=${Z0:-1600}; Z1=${Z1:-4700}
OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}
umask 022
NV=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && NV="--nv"
in_b() { apptainer exec $NV -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd "${PWD_IN:-$T}" $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 MPLCONFIGDIR=$T/mpl CUPY_CACHE_DIR=$T/cupy LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs \
  OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} "$@" 2>&1 | grep -v "bind mounting"; return ${PIPESTATUS[0]}; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python
{ echo "band $BANDTAR thr $THR tag $TTAG z $Z0-$Z1"; hostname; nproc; free -g | head -2; df -h $T | tail -1; nvidia-smi -L; echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"; } | tee $OUT/info.txt
t0=$(date +%s)
mkdir -p $T/w $T/wsm $T/trk
tar -C $T/w -xf $ENVTAR || { echo "env extract failed: method failure"; exit 2; }
tar -C $T/wsm -xf $BANDTAR || { echo "band extract failed: method failure"; exit 2; }
echo "staged env + band in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt

t0=$(date +%s)
apptainer exec -C -B /project -B $T --pwd $T $PSIF /opt/venv/spiral/bin/python -I $PROJ/tools/b/wsm_binarize.py \
  $T/wsm/fields.zarr/band $T/bin.zarr $THR --workers ${SLURM_CPUS_PER_TASK:-8} 2>&1 | grep -v "bind mounting" | tee $OUT/binarize.json
[ "${PIPESTATUS[0]}" = 0 ] || { echo "binarize failed: method failure"; exit 3; }
echo "binarized in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
rm -rf $T/wsm

E=$T/w/src/spiral-fitting/extract_surface_tracks.py; G=$T/w/src/spiral-fitting/surface_tracks_gpu.py
python3 - $E $G <<'PYEOF' | tee -a $OUT/info.txt
import sys
e, g = sys.argv[1:3]
s = open(e).read()
for old, new in (('z_chunk_depth_h = 4 ', 'z_chunk_depth_h = 2 '), ('z_chunk_stride_h = 16 ', 'z_chunk_stride_h = 8 '),
                 ('yx_stride_v = 64 ', 'yx_stride_v = 16 ')):
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open(e, 'w').write(s)
s = open(g).read()
old = "    os.environ['CUDA_VISIBLE_DEVICES'] = str(device)\n"
new = ("    if not os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('MIG-'):  # run-only: keep a MIG slice\n"
       "        os.environ['CUDA_VISIBLE_DEVICES'] = str(device)\n")
assert s.count(old) == 1
open(g, 'w').write(s.replace(old, new))
print('patched slab constants (2/8/4/16) and MIG device handling')
PYEOF
[ "${PIPESTATUS[0]}" = 0 ] || { echo "patch failed: method failure"; exit 4; }

t0=$(date +%s)
PWD_IN=/opt/w/src/spiral-fitting in_b $PY extract_surface_tracks.py --predictions $T/bin.zarr --out $T/trk/wsm_th$THR.dbm \
  --z-min $Z0 --z-max $Z1 --downsample-factor 2 --backend gpu --gpus 0 > $OUT/extract.log
rc=$?; echo "extract rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt; tail -15 $OUT/extract.log
[ "$rc" = 0 ] || { echo "extract failed: method failure"; exit 5; }
ls -la $T/trk | tee -a $OUT/info.txt
in_b $PY - $T/trk/wsm_th$THR.dbm <<'PYEOF' | tee $OUT/tracks_summary.txt
import dbm, pickle, sys, collections
n = collections.Counter(); pts = collections.Counter(); lens = collections.defaultdict(list)
with dbm.open(sys.argv[1], 'r') as db:
    for k in db.keys():
        fam = k.decode().split(':')[0]
        for t in pickle.loads(db[k]):
            n[fam] += 1; pts[fam] += len(t); lens[fam].append(len(t))
for f in sorted(n):
    L = sorted(lens[f]); print(f, 'tracks', n[f], 'points', pts[f], 'median_len', L[len(L) // 2], 'p90_len', L[int(len(L) * 0.9)])
print('total tracks', sum(n.values()), 'points', sum(pts.values()))
PYEOF

# test ingest into a node-local copy of the kit store
t0=$(date +%s)
cp $DATA/wc21/m1121seam22_wc21.vcobj $T/store_test.vcobj && chmod u+w $T/store_test.vcobj || { echo "store copy failed"; exit 6; }
in_b $PY - $T/store_test.vcobj $T/trk/wsm_th$THR.dbm.vctracks $TTAG <<'PYEOF' | tee $OUT/ingest_test.txt
import sys, json, time
from vc_object_store import ObjectStore
path, src, tag = sys.argv[1:4]
t = time.time()
with ObjectStore.open(path, author='protonjls') as store:
    rep = store.ingest_geometry_source('track', src, coordinate_context={'volume_uuid': '20251211183505', 'scale_factor': 0.25}, tags=[tag])
rep = dict(rep) if not isinstance(rep, dict) else rep
probs = rep.get('problems') or []
print(json.dumps({'ingested': rep.get('ingested'), 'problems': len(probs), 'first_problems': [str(p)[:300] for p in probs[:5]],
                  'existing': len(rep.get('existing') or []), 'fatal_error': rep.get('fatal_error'), 'cancelled': rep.get('cancelled'),
                  'seconds': round(time.time() - t, 1)}))
PYEOF
echo "ingest test rc=${PIPESTATUS[0]} in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
rm -f $T/store_test.vcobj*

t0=$(date +%s)
mkdir -p $SCR/b/wsm && tar -C $T/trk -cf $SCR/b/wsm/${EXP_NAME:-wsm}-tracks.tar . && \
  echo "tracks tar $(du -h $SCR/b/wsm/${EXP_NAME:-wsm}-tracks.tar | cut -f1) members $(tar -tf $SCR/b/wsm/${EXP_NAME:-wsm}-tracks.tar | grep -vc '/$') tree $(find $T/trk -type f | wc -l) in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
