#!/bin/bash
# FR20 vs WC21 (the PHerc0332 kit team's published seed-N fits): slice-line diag of both (diag_slices.py; must
# reproduce the team's diag logs: WC21 s1 f025 0.5732 jumps 0.82, FR20 s1 0.5999 / 1.06), then jump_overlay.py
# (FR20-only jumps drawn on the CT with both fits' sheets). CPU job. SEED=1|2.
set -uo pipefail
PROJ=/project/6068156/junlong6/AutoAgent/projects/vesuvius-contrib
SCR=/scratch/junlong6/projects/vesuvius-contrib
DATA=/project/6068156/junlong6/datasets/vesuvius-pherc0332-spiral
ENVTAR=$SCR/envs/spiral-main-e3-a833ac554.tar
BSIF=/project/6068156/junlong6/.cache/vesuvius/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
B=https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505
SEED=${SEED:-1}; OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}
umask 022
in_b() { apptainer exec -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd "${PWD_IN:-$T}" $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 MPLCONFIGDIR=$T/mpl LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs "$@" 2>&1 | grep -v "bind mounting"; return ${PIPESTATUS[0]}; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python
{ echo "seed $SEED"; hostname; nproc; free -g | head -2; } | tee $OUT/info.txt
t0=$(date +%s)
mkdir -p $T/w $T/frozen $T/ck/WC21_s$SEED $T/ck/FR20_s$SEED
tar -C $T/w -xf $ENVTAR || { echo "env extract failed"; exit 2; }
in_b $PY -c "import tarfile,sys; tarfile.open(sys.argv[1],'r:zst').extractall(sys.argv[2], filter='tar')" \
  $DATA/eval/frozen_source_s1_f327248db2c1f694.tar.zst $T/frozen || { echo "frozen extract failed"; exit 2; }
ln -s $DATA/fr20/results/s$SEED/checkpoint_fitted.ckpt $T/ck/FR20_s$SEED/checkpoint_fitted.ckpt
curl -sS --fail --retry 5 -o $T/ck/WC21_s$SEED/checkpoint_fitted.ckpt $B/wc21/results/s$SEED/checkpoint_fitted.ckpt || { echo "WC21 ckpt download failed"; exit 2; }
( cd $DATA/wc21 && grep " ./results/s$SEED/checkpoint_fitted.ckpt\$" SHA256SUMS | sed "s#./results/s$SEED/#$T/ck/WC21_s$SEED/#" | sha256sum -c --quiet ) \
  && echo "WC21 s$SEED ckpt sha OK" | tee -a $OUT/info.txt || { echo "WC21 ckpt sha FAILED"; exit 2; }
echo "staged in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
t0=$(date +%s)
in_b $PY $PROJ/tools/b/diag_slices.py --src $T/frozen --data $DATA --out $OUT WC21_s$SEED=$T/ck/WC21_s$SEED FR20_s$SEED=$T/ck/FR20_s$SEED > $OUT/diag.log
echo "diag rc=$? in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
grep -E "^== |f025" $OUT/summary.txt | tee -a $OUT/info.txt
t0=$(date +%s)
in_b $PY $PROJ/tools/b/jump_overlay.py --src $T/frozen --data $DATA --out $OUT --a WC21_s$SEED=$T/ck/WC21_s$SEED --b FR20_s$SEED=$T/ck/FR20_s$SEED --n 12 > $OUT/overlay.log
echo "overlay rc=$? in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
tail -5 $OUT/overlay.log | tee -a $OUT/info.txt
rm -rf $OUT/_D
# step sizes of each fit's jumps on the same point pairs (near-threshold vs sheet switch)
in_b $PY $PROJ/tools/b/jump_steps.py $OUT WC21_s$SEED FR20_s$SEED > $OUT/steps.txt
echo "steps rc=$?" | tee -a $OUT/info.txt
