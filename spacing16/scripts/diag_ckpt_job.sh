#!/bin/bash
# Jumps and per-point residuals (tools/b/diag_slices.py, frozen scorer loader, step 8) for kept Vb checkpoints.
#   bash diag_ckpt_job.sh NAME=/path/to/ckpt [NAME=/path/to/ckpt ...]
# Each checkpoint is linked into its own run dir as checkpoint_fitted.ckpt. Env = the e3 env tar (villa main + spiral venv).
set -uo pipefail
PROJ=/project/6068156/junlong6/Joule/projects/vesuvius-contrib
SCR=/scratch/junlong6/projects/vesuvius-contrib
DATA=/project/6068156/junlong6/datasets/vesuvius-pherc0332-spiral
ENVTAR=${ENVTAR:-$SCR/envs/spiral-main-e3-a833ac554.tar}
BSIF=/project/6068156/junlong6/.cache/vesuvius/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}
in_b() { apptainer exec -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd $T $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 MPLCONFIGDIR=$T/mpl LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs "$@" 2>&1 | grep -v "bind mounting"; return ${PIPESTATUS[0]}; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python
{ hostname; nproc; date; } | tee $OUT/info.txt
mkdir -p $T/w $T/frozen
tar -C $T/w -xf $ENVTAR || { echo "env extract failed"; exit 2; }
in_b $PY -c "import tarfile,sys; tarfile.open(sys.argv[1],'r:zst').extractall(sys.argv[2], filter='tar')" \
  $DATA/eval/frozen_source_s1_f327248db2c1f694.tar.zst $T/frozen || { echo "frozen extract failed"; exit 2; }
specs=()
for a in "$@"; do n=${a%%=*}; c=${a#*=}; mkdir -p $T/runs/$n; ln -s $c $T/runs/$n/checkpoint_fitted.ckpt
  echo "$n $c $(stat -c %s $c) bytes" | tee -a $OUT/info.txt; specs+=("$n=$T/runs/$n"); done
in_b $PY $PROJ/tools/b/diag_slices.py --src $T/frozen --data $DATA --out $OUT/diag "${specs[@]}" > $OUT/diag.log
echo "diag rc=$?" | tee -a $OUT/info.txt; grep -E "f025|jumps" $OUT/diag/summary.txt | tee -a $OUT/info.txt
