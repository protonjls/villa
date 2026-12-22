#!/bin/bash
# PHercParis4 second-scroll test, step 3 (GPU): one spiral fit of the window (villa defaults), then the held-out scores.
#   ARM=B (patches at stored positions) | S (patches at the snapped positions of runs/<SNAPRUN>/snap_cache.pkl)  SEED=1|2  [OVR='{...}']
set -uo pipefail
PROJ=/path/to/project; SCR=/path/to/scratch
ARM=${ARM:?}; SEED=${SEED:?}; OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}; K=$SCR/b/p4; mkdir -p $T/w $T/in; umask 022
BSIF=/path/to/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
in_b() { apptainer exec --nv -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd /opt/w/src/spiral-fitting $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=$T/mpl TRITON_CACHE_DIR=$T/triton LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs "$@" 2>&1 | grep --line-buffered -v "bind mounting"; return ${PIPESTATUS[0]}; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python
{ echo "arm $ARM seed $SEED ovr ${OVR:-none}"; hostname; nproc; free -g | head -2; df -h $T | tail -1; nvidia-smi -L; } | tee $OUT/info.txt
tar -C $T/w -xf $SCR/envs/spiral-main-e3-a833ac554.tar && tar -C $T/in -xf $K/in.tar || { echo "extract failed"; exit 2; }
SNAPENV=""
if [ "$ARM" = S ]; then
  cp $PROJ/runs/${SNAPRUN:-p4-band-a}/snap_cache.pkl $T/snap_cache.pkl && cp $PROJ/tools/b/patch_snap.py $T/ || { echo "no snap cache"; exit 2; }
  python3 - $T/w/src/spiral-fitting/object_store_inputs.py <<'EOP' || { echo "loader patch failed"; exit 2; }
import sys
p = sys.argv[1]; s = open(p).read(); a1 = "        erosion = (obj.meta.get('source') or {}).get('spiral_patch_erode_cells')\n"
assert s.count(a1) == 1 and '\nimport os\n' in s
s = s.replace(a1, a1 + "        zyxs = _run_only_snap(obj.uuid, zyxs)  # run-only (tools/p4/fit.sh)\n")
s += ("\n\ndef _run_only_snap(uuid, zyxs):  # run-only: the positions tools/p4/snap_all.py wrote; a missing patch is an error\n"
      "    c = globals().get('_SNAPC')\n    if c is None:\n        import pickle\n        c = globals()['_SNAPC'] = pickle.load(open(os.environ['SNAP_CACHE'], 'rb'))\n        print('PATCH_SNAP cache', len(c), flush=True)\n"
      "    z = c[str(uuid)]\n    assert z.shape == zyxs.shape\n    return z.astype(zyxs.dtype, copy=True)\n")
open(p, 'w').write(s)
EOP
  SNAPENV="SNAP_CACHE=$T/snap_cache.pkl"
fi
python3 - $T/in/config.json $OUT/config.json $SEED "${OVR:-}" <<'EOP'
import json, sys
c = json.load(open(sys.argv[1])); c['optimizer_random_seed'] = int(sys.argv[3]); c.update(json.loads(sys.argv[4]) if sys.argv[4] else {}); json.dump(c, open(sys.argv[2], 'w'), indent=1); print(c)
EOP
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -l 300 > $OUT/gpu.log 2>/dev/null & SMI=$!
t0=$(date +%s)
in_b env $SNAPENV FIT_SPIRAL_CONFIG_OVERRIDES="$(tr -d '\n' < $OUT/config.json)" FIT_SPIRAL_RUN_DIR=$T/run FIT_SPIRAL_RUN_TAG=${ARM}_s$SEED WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY fit_spiral.py --inputs $T/in/spiral-inputs.json --object-store $T/in/store.vcobj --object-store-author protonjls --cache $T/in/cache > $OUT/fit.log
rc=$?; kill $SMI 2>/dev/null; echo "fit rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
ls -la $T/run | head -20; grep -E "PATCH_SNAP|loaded|patches" $OUT/fit.log | head -12 | cut -c1-300 | tee -a $OUT/info.txt
[ $rc = 0 ] || { tail -30 $OUT/fit.log; exit $rc; }
cp $T/run/satisfaction_metrics_fitted.json $OUT/ 2>/dev/null
cp $T/run/checkpoint_fitted.ckpt $K/${ARM}_s${SEED}${TAG:-}.ckpt && sha256sum $K/${ARM}_s${SEED}${TAG:-}.ckpt | tee -a $OUT/info.txt || exit 3
cp $PROJ/tools/p4/held_eval.py $T/ && cp $PROJ/tools/p4/{held_eval.py,fit.sh} $OUT/
in_b $PY $T/held_eval.py $T/in/held $T/in/umbilicus.json $OUT/held.json ${ARM}_s$SEED=$T/run/checkpoint_fitted.ckpt | tee -a $OUT/info.txt; [ ${PIPESTATUS[0]} = 0 ] || exit 4
echo "fit job done" | tee -a $OUT/info.txt
