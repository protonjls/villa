#!/bin/bash
# E3 fit: one seed of one arm of the coarse/fine flow-lattice split on the team's PHerc0332 FR20 benchmark,
# run with the kit's own runner (DATA/fr20/scripts/run_main.sh fit: Va 10k, held pass, Vb 15k, held pass,
# frozen scorer) on villa main + the coarse-factor patch (env tar from e3_setup.sh).
#   ARM=<prefix> SEED=<1|2> [KEEP_CKPT=0 skips the Vb checkpoint copy] [OVR='{json merged into the FR20 Va/Vb overrides}'] bash e3_fit.sh
# ARM=FR20 with no OVR runs the published FR20 settings unchanged. Other arms get a generated fr20-like folder
# (inputs/overrides_{Va,Vb}_<ARM>_s<SEED>_*.json = FR20's + OVR; FR20's spiral-inputs.json and scripts; own SHA256SUMS).
# The frozen scorer tree gets the same one-line pass-through of model_flow_field_low_res_scale_factor as the fitter
# (a no-op at the default 6; checked here by re-scoring the published FR20 s1 checkpoint when CHECK_SCORER=1).
set -uo pipefail
PROJ=/project/6068156/junlong6/Joule/projects/vesuvius-contrib
SCR=/scratch/junlong6/projects/vesuvius-contrib
DATA=/project/6068156/junlong6/datasets/vesuvius-pherc0332-spiral
ENVTAR=${ENVTAR:-$SCR/envs/spiral-main-e3-a833ac554.tar}
LASTAR=$DATA/lasagna/PHerc0332-20251211183505-lasagna-20260724_nx_ny_grad_mag.tar
BSIF=/project/6068156/junlong6/.cache/vesuvius/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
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

# DATA-like folder for the runner
D=$T/D; mkdir -p $D
for x in umbilicus anchors slice_lines eval repro wc21; do ln -s $DATA/$x $D/$x; done
if [ "$ARM" = FR20 ] && [ -z "$OVR" ]; then
  ln -s $DATA/fr20 $D/fr20
else
  mkdir -p $D/fr20/inputs && cp -a $DATA/fr20/scripts $D/fr20/ && cp $DATA/fr20/inputs/spiral-inputs.json $D/fr20/inputs/
  python3 - "$DATA/fr20/inputs" "$D/fr20/inputs" "$ARM" "$SEED" "$OVR" <<'EOF' || { echo "override generation failed"; exit 2; }
import json, sys
src, dst, arm, seed, ovr = sys.argv[1:6]
extra = json.loads(ovr) if ovr else {}
for stage, n in (('Va', '10k'), ('Vb', '25k')):
    c = json.load(open(f'{src}/overrides_{stage}_FR20_s{seed}_{n}.json'))
    c.update(extra)
    json.dump(c, open(f'{dst}/overrides_{stage}_{arm}_s{seed}_{n}.json', 'w'), indent=1)
    print(stage, {k: c[k] for k in sorted(extra)} if extra else 'FR20 unchanged')
EOF
  ( cd $D/fr20 && find . -type f ! -name SHA256SUMS | sed 's#^\./##' | sort | xargs sha256sum > SHA256SUMS )
fi
cp $D/fr20/inputs/overrides_V*_${ARM}_s${SEED}_*.json $OUT/ 2>/dev/null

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
mkdir -p $OUT/logs; cp $T/run/logs/*.log $OUT/logs/ 2>/dev/null
for r in $T/run/D/out/*; do
  n=$(basename $r); mkdir -p $OUT/runs/$n
  cp $r/scores_trim.json $r/scores.json $r/satisfied_fitted.json $r/manifest.json $OUT/runs/$n/ 2>/dev/null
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
