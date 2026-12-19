#!/bin/bash
# Patch-snap arm (PHerc0332 kit, winding surface model v3): like e3_fit.sh / wt_fit_wsm.sh (kit runner run_main.sh fit,
# Va 10k, held pass, Vb 15k, held pass, frozen scorer; villa de47d3106 + a833ac554 env), but a run-only change in the
# job's copy of spiral-fitting/object_store_inputs.materialize_patches moves every loaded patch's vertices with
# tools/b/patch_snap.py (cached per patch UUID, so all stages see the same positions):
#   SNAP_MODE=wsm   onto the nearest WSM v3 band ridge along the patch normal (dense window copy of $BANDTAR)
#   SNAP_MODE=shift a constant SNAP_SHIFT voxels along each patch's own normal (control)
# The store, its links and every other input are unchanged.
#   ARM=<prefix> SEED=<1|2> SNAP_MODE=<wsm|shift> [KEEP_CKPT=0] [OVR='{json merged into the FR20 Va/Vb overrides}'] bash wt_fit_snap.sh
set -uo pipefail
PROJ=/path/to/project
SCR=/path/to/scratch
DATA=/path/to/pherc0332-kit
ENVTAR=${ENVTAR:-$SCR/envs/spiral-main-e3-a833ac554.tar}
LASTAR=$DATA/lasagna/PHerc0332-20251211183505-lasagna-20260724_nx_ny_grad_mag.tar
BSIF=/path/to/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
PSIF=/path/to/sif/villa-py-d63d3e968.sif
ARM=${ARM:?}; SEED=${SEED:?}; OVR=${OVR:-}; SNAP_MODE=${SNAP_MODE:?}
BANDTAR=${BANDTAR:-$SCR/b/wsm/wsm-band-win-band.tar}; BBOX=${BBOX:-1600 576 384 4700 3455 3839}
OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}
KEEP=$SCR/b/e3; mkdir -p $KEEP
umask 022
NV=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && NV="--nv"
in_b() { apptainer exec $NV -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd "${PWD_IN:-$T}" $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 MPLCONFIGDIR=$T/mpl TRITON_CACHE_DIR=$T/triton LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs "$@" 2>&1 | grep -v "bind mounting"; return ${PIPESTATUS[0]}; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python

{ echo "arm $ARM seed $SEED snap $SNAP_MODE ovr ${OVR:-none}"; hostname; nproc; free -g | head -2; df -h $T | tail -1; nvidia-smi -L 2>/dev/null; } | tee $OUT/info.txt
t0=$(date +%s)
mkdir -p $T/w $T/las $T/frozen
tar -C $T/w -xf $ENVTAR || { echo "env extract failed"; exit 2; }
tar -C $T/las -xf $LASTAR || { echo "lasagna extract failed"; exit 2; }
in_b $PY -c "import tarfile,sys; tarfile.open(sys.argv[1],'r:zst').extractall(sys.argv[2], filter='tar')" \
  $DATA/eval/frozen_source_s1_f327248db2c1f694.tar.zst $T/frozen || { echo "frozen extract failed"; exit 2; }
# scorer-side pass-through of the coarse factor (same line as the fitter patch)
FT=$T/frozen/spiral-fitting/transforms.py
python3 - $FT <<'EOF' || { echo "frozen patch failed"; exit 2; }
import sys
p = sys.argv[1]; s = open(p).read()
old = "        self.flow_field = flow_field_cls(\n            flow_resolution,\n"
assert s.count(old) == 1, 'anchor not found once'
s = s.replace(old, old + "            spatial_scale_factor=int(config.get('model_flow_field_low_res_scale_factor', 6)),\n")
open(p, 'w').write(s)
EOF
echo "staged env, lasagna, frozen in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
in_b $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" | tee -a $OUT/info.txt

# ---- run-only patch snap
cp $PROJ/tools/b/patch_snap.py $T/patch_snap.py && cp $PROJ/tools/b/patch_snap.py $OUT/
if [ "$SNAP_MODE" = wsm ]; then
  t0=$(date +%s)
  apptainer exec -C -B /project -B /scratch -B $T --pwd $T $PSIF /opt/venv/spiral/bin/python -I $PROJ/tools/b/band_dense.py \
    $BANDTAR $T/band.npy $BBOX 2>&1 | grep -v "bind mount" | tail -1 | tee $OUT/band_dense.json
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "band densify failed: method failure"; exit 2; }
  echo "band window dense in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
fi
read BZ BY BX _rest <<< "$BBOX"; ORIGIN="$BZ,$BY,$BX"
python3 - $T/w/src/spiral-fitting/object_store_inputs.py <<'EOF' || { echo "loader patch failed: method failure"; exit 2; }
import sys
p = sys.argv[1]; s = open(p).read()
a1 = "        erosion = (obj.meta.get('source') or {}).get('spiral_patch_erode_cells')\n"
a2 = "    counts['patches'] = len(patches)\n    return patches, counts\n"
assert s.count(a1) == 1 and s.count(a2) == 1, 'anchor not found once'
assert '\nimport os\n' in s, 'os not imported'
s = s.replace(a1, a1 + "        zyxs = _run_only_snap().snap(obj.uuid, zyxs, invalid, scale)  # run-only (wt_fit_snap.sh)\n")
s = s.replace(a2, "    _run_only_snap().save()  # run-only (wt_fit_snap.sh)\n" + a2)
s += ("\n\ndef _run_only_snap():  # run-only (wt_fit_snap.sh): tools/b/patch_snap.py at $SNAP_MODULE\n"
      "    m = globals().get('_RUN_ONLY_SNAP_MOD')\n"
      "    if m is None:\n"
      "        import importlib.util\n"
      "        spec = importlib.util.spec_from_file_location('patch_snap', os.environ['SNAP_MODULE'])\n"
      "        m = importlib.util.module_from_spec(spec)\n"
      "        spec.loader.exec_module(m)\n"
      "        globals()['_RUN_ONLY_SNAP_MOD'] = m\n"
      "    return m\n")
open(p, 'w').write(s)
print('patched object_store_inputs.materialize_patches: run-only patch snap')
EOF
SNAPENV="SNAP_MODE=$SNAP_MODE SNAP_CACHE=$T/snap_cache.pkl SNAP_BAND=$T/band.npy SNAP_ORIGIN=$ORIGIN SNAP_MODULE=$T/patch_snap.py SNAP_R=${SNAP_R:-5} SNAP_THR=${SNAP_THR:-64} SNAP_SIGMA_VX=${SNAP_SIGMA_VX:-4} SNAP_SHIFT=${SNAP_SHIFT:-3}"
echo "snap env: $SNAPENV" | tee -a $OUT/info.txt

# DATA-like folder for the runner
D=$T/D; mkdir -p $D
for x in umbilicus anchors slice_lines eval repro wc21; do ln -s $DATA/$x $D/$x; done
mkdir -p $D/fr20/inputs && cp -a $DATA/fr20/scripts $D/fr20/ && cp $DATA/fr20/inputs/spiral-inputs.json $D/fr20/inputs/
python3 - "$DATA/fr20/inputs" "$D/fr20/inputs" "$ARM" "$SEED" "$OVR" "$OUT" <<'EOF' || { echo "override generation failed"; exit 2; }
import json, sys
src, dst, arm, seed, ovr, out = sys.argv[1:7]
extra = json.loads(ovr) if ovr else {}
for stage, n in (('Va', '10k'), ('Vb', '25k')):
    c = json.load(open(f'{src}/overrides_{stage}_FR20_s{seed}_{n}.json'))
    c.update(extra)
    json.dump(c, open(f'{dst}/overrides_{stage}_{arm}_s{seed}_{n}.json', 'w'), indent=1)
    json.dump(c, open(f'{out}/overrides_{stage}_{arm}_s{seed}_{n}.json', 'w'), indent=1)
    print(stage, {k: c[k] for k in sorted(extra)})
EOF
( cd $D/fr20 && find . -type f ! -name SHA256SUMS | sed 's#^\./##' | sort | xargs sha256sum > SHA256SUMS )

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -l 300 > $OUT/gpu.log 2>/dev/null &
SMI=$!
t0=$(date +%s)
PWD_IN=$T in_b env $SNAPENV bash $D/fr20/scripts/run_main.sh fit --data $D --src $T/frozen --villa /opt/w/src --lasagna $T/las \
  --out $T/run --seeds "$SEED" --prefix $ARM --author protonjls > $OUT/chain.log
rc=$?; kill $SMI 2>/dev/null
echo "run_main fit rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
cp $T/snap_cache.pkl.json $OUT/snap_summary.json 2>/dev/null
grep -h PATCH_SNAP $OUT/chain.log $T/run/logs/*.log 2>/dev/null | cut -c1-600 | tee -a $OUT/info.txt
grep -E "TSCORE|done|failed" $OUT/chain.log | tee -a $OUT/info.txt
mkdir -p $OUT/logs; for f in $T/run/logs/*.log; do cut -c1-20000 $f > $OUT/logs/$(basename $f); done 2>/dev/null
for r in $T/run/D/out/*; do
  n=$(basename $r); mkdir -p $OUT/runs/$n
  cp $r/scores_trim.json $r/scores.json $r/satisfied_fitted.json $OUT/runs/$n/ 2>/dev/null
  [ -f $r/manifest.json ] && [ $(stat -c %s $r/manifest.json) -lt 5000000 ] && cp $r/manifest.json $OUT/runs/$n/
done
# jumps and per-point residuals on each scored held pass (frozen loader, scorer step 8)
specs=(); for r in $T/run/D/out/*_Hx_V*; do [ -f $r/checkpoint_fitted.ckpt ] && specs+=("$(basename $r | sed 's/.*_Hx_//')=$r"); done
if [ ${#specs[@]} -gt 0 ]; then
  in_b $PY $PROJ/tools/b/diag_slices.py --src $T/frozen --data $DATA --out $OUT/diag "${specs[@]}" > $OUT/diag.log
  echo "diag rc=$?" | tee -a $OUT/info.txt; grep -E "f025|jumps" $OUT/diag/summary.txt | tee -a $OUT/info.txt
fi
VB=$(ls -d $T/run/D/out/*_Vb_${ARM}_s${SEED}_25k 2>/dev/null | grep -v _Hx_ | tail -1)
[ -n "$VB" ] && [ "${KEEP_CKPT:-1}" = 1 ] && cp $VB/checkpoint_fitted.ckpt $KEEP/${ARM}_s${SEED}_Vb.ckpt && echo "kept $KEEP/${ARM}_s${SEED}_Vb.ckpt" | tee -a $OUT/info.txt
du -sh $T/run 2>/dev/null | tee -a $OUT/info.txt
exit $rc
