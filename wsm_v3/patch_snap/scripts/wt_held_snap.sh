#!/bin/bash
# Held-patch convention check (PHerc0332 kit, winding surface model v3 patch snap): 0-step held passes of FINISHED Vb
# checkpoints with the kit runner's own held() (frozen scorer, verify_held), several passes in one job:
#   PASSES="ARM:SEED:CKPT:SNAP_HELD ..."
#   SNAP_HELD=0: every patch at its stored position (no snap at all): control that this driver reproduces the chain's
#                TSCORE line for that checkpoint (same model hash, same held_patches);
#   SNAP_HELD=1: every loaded patch, the 597 held-back evaluation patches included, moved onto the WSM v3 band ridges by
#                tools/b/patch_snap.py with the fits' settings.
# The model is the checkpoint's (verify_held: unchanged model state, 0 steps); only patch positions differ, so the held
# patch score is measured against snapped or stored patch positions. object_store_allow_changed_inputs is set because
# the store copy here is fresh (the checkpoint pins the fit job's link commit); the SNAP_HELD=0 control checks it.
#   PASSES="..." [OVR='{json merged into the FR20 overrides}'] bash wt_held_snap.sh
set -uo pipefail
PROJ=/path/to/project
SCR=/path/to/scratch
DATA=/path/to/pherc0332-kit
ENVTAR=${ENVTAR:-$SCR/envs/spiral-main-e3-a833ac554.tar}
LASTAR=$DATA/lasagna/PHerc0332-20251211183505-lasagna-20260724_nx_ny_grad_mag.tar
BSIF=/path/to/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
PSIF=/path/to/sif/villa-py-d63d3e968.sif
PASSES=${PASSES:?}; OVR=${OVR:-}; SNAP_MODE=wsm
BANDTAR=${BANDTAR:-$SCR/b/wsm/wsm-band-all-band.tar}; BBOX=${BBOX:-640 720 540 8398 3270 3485}
OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}
umask 022
NV=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && NV="--nv"
in_b() { apptainer exec $NV -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd "${PWD_IN:-$T}" $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 MPLCONFIGDIR=$T/mpl TRITON_CACHE_DIR=$T/triton LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs "$@" 2>&1 | grep --line-buffered -v "bind mounting"; return ${PIPESTATUS[0]}; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python

{ echo "passes $PASSES ovr ${OVR:-none}"; hostname; nproc; free -g | head -2; df -h $T | tail -1; nvidia-smi -L 2>/dev/null; } | tee $OUT/info.txt
for spec in $PASSES; do IFS=: read -r a s c h <<< "$spec"; [ -f "$c" ] || { echo "no checkpoint $c"; exit 2; }; sha256sum "$c" | tee -a $OUT/info.txt; done
t0=$(date +%s)
mkdir -p $T/w $T/las $T/frozen
tar -C $T/w -xf $ENVTAR || { echo "env extract failed"; exit 2; }
tar -C $T/las -xf $LASTAR || { echo "lasagna extract failed"; exit 2; }
in_b $PY -c "import tarfile,sys; tarfile.open(sys.argv[1],'r:zst').extractall(sys.argv[2], filter='tar')" \
  $DATA/eval/frozen_source_s1_f327248db2c1f694.tar.zst $T/frozen || { echo "frozen extract failed"; exit 2; }
FT=$T/frozen/spiral-fitting/transforms.py
python3 - $FT <<'PYEOF' || { echo "frozen patch failed"; exit 2; }
import sys
p = sys.argv[1]; s = open(p).read()
old = "        self.flow_field = flow_field_cls(\n            flow_resolution,\n"
assert s.count(old) == 1, 'anchor not found once'
s = s.replace(old, old + "            spatial_scale_factor=int(config.get('model_flow_field_low_res_scale_factor', 6)),\n")
open(p, 'w').write(s)
PYEOF
echo "staged env, lasagna, frozen in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt

# ---- run-only patch snap (as wt_fit_snap.sh)
cp $PROJ/tools/b/patch_snap.py $T/patch_snap.py && cp $PROJ/tools/b/patch_snap.py $OUT/
t0=$(date +%s)
apptainer exec -C -B /project -B /scratch -B $T --pwd $T $PSIF /opt/venv/spiral/bin/python -I $PROJ/tools/b/band_dense.py \
  $BANDTAR $T/band.npy $BBOX 2>&1 | grep -v "bind mount" | tail -1 | tee $OUT/band_dense.json
[ "${PIPESTATUS[0]}" = 0 ] || { echo "band densify failed: method failure"; exit 2; }
echo "band window dense in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
read BZ BY BX _rest <<< "$BBOX"; ORIGIN="$BZ,$BY,$BX"
python3 - $T/w/src/spiral-fitting/object_store_inputs.py <<'PYEOF' || { echo "loader patch failed: method failure"; exit 2; }
import sys
p = sys.argv[1]; s = open(p).read()
a1 = "        erosion = (obj.meta.get('source') or {}).get('spiral_patch_erode_cells')\n"
a2 = "    counts['patches'] = len(patches)\n    return patches, counts\n"
assert s.count(a1) == 1 and s.count(a2) == 1, 'anchor not found once'
assert '\nimport os\n' in s, 'os not imported'
s = s.replace(a1, a1 + "        zyxs = _run_only_snap().snap(obj.uuid, zyxs, invalid, scale)  # run-only (wt_held_snap.sh)\n")
s = s.replace(a2, "    _run_only_snap().save()  # run-only (wt_held_snap.sh)\n" + a2)
s += ("\n\ndef _run_only_snap():  # run-only (wt_held_snap.sh): tools/b/patch_snap.py at $SNAP_MODULE\n"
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
PYEOF
SNAPENV="SNAP_MODE=$SNAP_MODE SNAPDIR=$T SNAP_BAND=$T/band.npy SNAP_ORIGIN=$ORIGIN SNAP_MODULE=$T/patch_snap.py SNAP_R=${SNAP_R:-5} SNAP_THR=${SNAP_THR:-64} SNAP_SIGMA_VX=${SNAP_SIGMA_VX:-4} SNAP_SHIFT=${SNAP_SHIFT:-3}"
echo "snap env: $SNAPENV" | tee -a $OUT/info.txt

# DATA-like folder for the runner
D=$T/D; mkdir -p $D
for x in umbilicus anchors slice_lines eval repro wc21; do ln -s $DATA/$x $D/$x; done
mkdir -p $D/fr20/inputs && cp -a $DATA/fr20/scripts $D/fr20/ && cp $DATA/fr20/inputs/spiral-inputs.json $D/fr20/inputs/
python3 - "$DATA/fr20/inputs" "$D/fr20/inputs" "$OVR" "$OUT" $PASSES <<'PYEOF' || { echo "override generation failed"; exit 2; }
import json, sys
src, dst, ovr, out = sys.argv[1:5]
extra = json.loads(ovr) if ovr else {}
extra['object_store_allow_changed_inputs'] = True
for spec in sys.argv[5:]:
    arm, seed = spec.split(':')[:2]
    for stage, n in (('Va', '10k'), ('Vb', '25k')):
        c = json.load(open(f'{src}/overrides_{stage}_FR20_s{seed}_{n}.json'))
        c.update(extra)
        json.dump(c, open(f'{dst}/overrides_{stage}_{arm}_s{seed}_{n}.json', 'w'), indent=1)
        json.dump(c, open(f'{out}/overrides_{stage}_{arm}_s{seed}_{n}.json', 'w'), indent=1)
    print(arm, {k: c[k] for k in sorted(extra)})
PYEOF
# runner copy: the fit loop replaced by held passes of the given checkpoints
python3 - $D/fr20/scripts/run_main.sh <<'PYEOF' || { echo "runner patch failed: method failure"; exit 2; }
import sys
p = sys.argv[1]; s = open(p).read()
a = ('  for S in $SEEDS; do\n'
     '    A=Va_${P}_s${S}_10k; B=Vb_${P}_s${S}_25k\n'
     '    [ -f "$MAINF/inputs/overrides_$A.json" ] || die "no settings for $A (seeds 1 and 2 only)"\n'
     '    fit "$A" "$MAINF/inputs/overrides_$A.json"; held "$A"\n'
     '    fit "$B" "$MAINF/inputs/overrides_$B.json" "$A"; held "$B"\n'
     '  done\n')
b = ('  for spec in $HELD_PASSES; do  # run-only (wt_held_snap.sh): ARM:SEED:CKPT:SNAP_HELD\n'
     '    IFS=: read -r HA HS HC HH <<< "$spec"; B=Vb_${HA}_s${HS}_25k\n'
     '    PD="$ND/out/2026-12-20_PHerc0332_slice-690-8395_182380-patch_$B"; mkdir -p "$PD"; ln -sf "$HC" "$PD/checkpoint_fitted.ckpt"\n'
     '    export SNAP_HELD=$HH SNAP_CACHE=$SNAPDIR/snap_cache_held$HH.pkl\n'
     '    echo "$(date) HELD_PASS $B ckpt $HC snap_held $HH"\n'
     '    held "$B"\n'
     '    HR=$(ls -d "$ND"/out/*_Hx_$B 2>/dev/null | tail -1 || true); mkdir -p "$HELD_SAVE/logs"  # run-only: keep each pass now\n'
     '    [ -n "$HR" ] && mkdir -p "$HELD_SAVE/runs/$(basename "$HR")" && cp "$HR/scores_trim.json" "$HR/satisfied_fitted.json" "$HELD_SAVE/runs/$(basename "$HR")/" || true\n'
     '    for f in "$OUT"/logs/*Hx_$B*; do cut -c1-20000 "$f" > "$HELD_SAVE/logs/$(basename "$f")"; done || true\n'
     '  done\n')
assert s.count(a) == 1, 'loop anchor not found once'
s = s.replace(a, b)
open(p, 'w').write(s)
print('patched run_main.sh: held passes only')
PYEOF
( cd $D/fr20 && find . -type f ! -name SHA256SUMS | sed 's#^\./##' | sort | xargs sha256sum > SHA256SUMS )

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -l 300 > $OUT/gpu.log 2>/dev/null &
SMI=$!
t0=$(date +%s)
PWD_IN=$T in_b env $SNAPENV HELD_PASSES="$PASSES" HELD_SAVE=$OUT bash $D/fr20/scripts/run_main.sh fit --data $D --src $T/frozen --villa /opt/w/src \
  --lasagna $T/las --out $T/run --seeds 1 --prefix HELD --author protonjls > $OUT/chain.log
rc=$?; kill $SMI 2>/dev/null
echo "run_main held passes rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
for f in $T/snap_cache_held*.pkl.json; do cp $f $OUT/$(basename $f .pkl.json)_summary.json; done 2>/dev/null
grep -h PATCH_SNAP $OUT/chain.log $T/run/logs/*.log 2>/dev/null | cut -c1-600 | tee -a $OUT/info.txt
grep -E "HELD_PASS|TSCORE|done|failed" $OUT/chain.log | tee -a $OUT/info.txt
mkdir -p $OUT/logs; for f in $T/run/logs/*.log; do cut -c1-20000 $f > $OUT/logs/$(basename $f); done 2>/dev/null
for r in $T/run/D/out/*_Hx_*; do
  n=$(basename $r); mkdir -p $OUT/runs/$n
  cp $r/scores_trim.json $r/satisfied_fitted.json $OUT/runs/$n/ 2>/dev/null
done
du -sh $T/run 2>/dev/null | tee -a $OUT/info.txt
exit $rc
