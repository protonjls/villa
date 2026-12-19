#!/bin/bash
# WSM-tracks arm of the tracks route (build test of winding surface model v3 on the PHerc0332 kit): like e3_fit.sh
# (kit runner run_main.sh fit, Va 10k, held pass, Vb 15k, held pass, frozen scorer; villa main de47d3106 env), but
# before the fit the run's store copy ($T/run/m1121seam22_wc21_run.vcobj, which the runner then uses as is) gets tracks
# extracted from the WSM v3 band ($BANDTAR) ingested with tag $TTAG, and OVR selects only those tracks.
#   ARM=<prefix> SEED=<1|2> [KEEP_CKPT=0 skips the Vb checkpoint copy] [OVR='{json merged into the FR20 Va/Vb overrides}'] bash e3_fit.sh
# ARM=FR20 with no OVR runs the published FR20 settings unchanged. Other arms get a generated fr20-like folder
# (inputs/overrides_{Va,Vb}_<ARM>_s<SEED>_*.json = FR20's + OVR; FR20's spiral-inputs.json and scripts; own SHA256SUMS).
# The frozen scorer tree gets the same one-line pass-through of model_flow_field_low_res_scale_factor as the fitter
# (a no-op at the default 6; checked here by re-scoring the published FR20 s1 checkpoint when CHECK_SCORER=1).
set -uo pipefail
PROJ=/path/to/project
SCR=/path/to/scratch
DATA=/path/to/pherc0332-kit
ENVTAR=${ENVTAR:-$SCR/envs/spiral-main-e3-a833ac554.tar}
LASTAR=$DATA/lasagna/PHerc0332-20251211183505-lasagna-20260724_nx_ny_grad_mag.tar
BSIF=/path/to/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
ARM=${ARM:?}; SEED=${SEED:?}; OVR=${OVR:-}
OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}
KEEP=$SCR/b/e3; mkdir -p $KEEP
umask 022
NV=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && NV="--nv"
in_b() { apptainer exec $NV -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd "${PWD_IN:-$T}" $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 MPLCONFIGDIR=$T/mpl TRITON_CACHE_DIR=$T/triton LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs "$@" 2>&1 | grep -v "bind mounting"; return ${PIPESTATUS[0]}; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python

{ echo "arm $ARM seed $SEED ovr ${OVR:-none}"; hostname; nproc; free -g | head -2; df -h $T | tail -1; nvidia-smi -L 2>/dev/null; } | tee $OUT/info.txt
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

# ---- store prep: WSM tracks (wsm_tracks_job.sh tar) ingested WITHOUT tags into the run's store copy (the env's
# vc_object_store has no tags argument, job wt-wsm-s1 30658182); the new track UUIDs go into the overrides as
# object_store_track_uuids (wsm_ingest_uuids.py checks bounds against the band bbox and the fitter's resolve_selector)
TRKTAR=${TRKTAR:-$SCR/b/wsm/wsm-trk-th128-tracks.tar}; BBOX=${BBOX:-1600 576 384 4700 3455 3839}
t0=$(date +%s); mkdir -p $T/trk $T/run && tar -C $T/trk -xf $TRKTAR || { echo "tracks extract failed: method failure"; exit 2; }
cp $DATA/wc21/m1121seam22_wc21.vcobj $T/run/m1121seam22_wc21_run.vcobj && chmod u+w $T/run/m1121seam22_wc21_run.vcobj \
  || { echo "store copy failed: method failure"; exit 2; }
VCT=$(ls -d $T/trk/*.dbm.vctracks | head -1)
in_b $PY $PROJ/tools/b/wsm_ingest_uuids.py $T/run/m1121seam22_wc21_run.vcobj $VCT $T/wsm_uuids.json $OUT/ingest.json $BBOX \
  --resolve /opt/w/src/spiral-fitting | tail -1 | cut -c1-2000 | tee $OUT/ingest.txt
[ "${PIPESTATUS[0]}" = 0 ] || { echo "ingest/selection check failed: method failure"; exit 2; }
echo "tracks ingested, $(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $T/wsm_uuids.json) new UUIDs, in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
[ "${INGEST_ONLY:-0}" = 1 ] && { echo "INGEST_ONLY: stop"; exit 0; }

# run-only fitter patch: run_main.sh passes the overrides in the env var FIT_SPIRAL_CONFIG_OVERRIDES, which cannot hold
# 1.2 M UUIDs (job wt-wsm2-s1 30708741: 'env: Argument list too long'), so the overrides carry '@<path>' and
# get_env_config_overrides reads the list from that file; nothing else in the fitter changes
python3 - $T/w/src/spiral-fitting/fit_spiral.py <<'EOF' || { echo "fitter patch failed: method failure"; exit 2; }
import sys
p = sys.argv[1]; s = open(p).read()
old = "    overrides = json.loads(overrides_json)\n"
new = old + ("    _v = overrides.get('object_store_track_uuids')  # run-only (wt_fit_wsm.sh): '@<path>' -> JSON list file\n"
             "    if isinstance(_v, str) and _v.startswith('@'):\n"
             "        with open(_v[1:]) as _f:\n"
             "            overrides['object_store_track_uuids'] = json.load(_f)\n")
assert s.count(old) == 1, 'anchor not found once'
open(p, 'w').write(s.replace(old, new))
print('patched fit_spiral.get_env_config_overrides: @file track UUIDs')
EOF

# DATA-like folder for the runner
D=$T/D; mkdir -p $D
for x in umbilicus anchors slice_lines eval repro wc21; do ln -s $DATA/$x $D/$x; done
if [ "$ARM" = FR20 ] && [ -z "$OVR" ]; then
  ln -s $DATA/fr20 $D/fr20
else
  mkdir -p $D/fr20/inputs && cp -a $DATA/fr20/scripts $D/fr20/ && cp $DATA/fr20/inputs/spiral-inputs.json $D/fr20/inputs/
  python3 - "$DATA/fr20/inputs" "$D/fr20/inputs" "$ARM" "$SEED" "$OVR" "$T/wsm_uuids.json" "$OUT" <<'EOF' || { echo "override generation failed"; exit 2; }
import json, sys
src, dst, arm, seed, ovr, ufile, out = sys.argv[1:8]
extra = json.loads(ovr) if ovr else {}
uuids = json.load(open(ufile))
for stage, n in (('Va', '10k'), ('Vb', '25k')):
    c = json.load(open(f'{src}/overrides_{stage}_FR20_s{seed}_{n}.json'))
    c.update(extra)
    c['object_store_track_uuids'] = '@' + ufile
    json.dump(c, open(f'{dst}/overrides_{stage}_{arm}_s{seed}_{n}.json', 'w'), indent=1)
    json.dump(c, open(f'{out}/overrides_{stage}_{arm}_s{seed}_{n}.json', 'w'), indent=1)
    print(stage, {k: c[k] for k in sorted(extra) + ['object_store_track_uuids']})
EOF
  ( cd $D/fr20 && find . -type f ! -name SHA256SUMS | sed 's#^\./##' | sort | xargs sha256sum > SHA256SUMS )
fi

if [ "${CHECK_SCORER:-0}" = 1 ]; then  # patched frozen scorer == published FR20 s1 score
  PWD_IN=$T in_b bash $DATA/fr20/scripts/run_main.sh score --data $DATA --src $T/frozen --villa /opt/w/src --out $T/chk --seed 1 > $OUT/check_scorer.log
  echo "patched frozen scorer on published FR20 s1: rc=$? (0 = identical)" | tee -a $OUT/info.txt
fi

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -l 300 > $OUT/gpu.log 2>/dev/null &
SMI=$!
t0=$(date +%s)
PWD_IN=$T in_b bash $D/fr20/scripts/run_main.sh fit --data $D --src $T/frozen --villa /opt/w/src --lasagna $T/las \
  --out $T/run --seeds "$SEED" --prefix $ARM --author protonjls > $OUT/chain.log
rc=$?; kill $SMI 2>/dev/null
echo "run_main fit rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
grep -E "TSCORE|done|failed" $OUT/chain.log | tee -a $OUT/info.txt
mkdir -p $OUT/logs; for f in $T/run/logs/*.log; do cut -c1-20000 $f > $OUT/logs/$(basename $f); done 2>/dev/null  # a logged config may hold 1.2 M UUIDs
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
