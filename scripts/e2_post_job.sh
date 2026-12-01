#!/bin/bash
# E2 post-analysis: per refit arm, slice f025 with the 51 lines moved by t_ct = (-0.50, -1.86) L2 vx and its
# long/short-scale split (gt_fitcontour.py, 4 fail + ctrl panels), and the unmoved scales. CPU.
#   ARMS="NAME=VB_DIR ..." bash tools/b/e2_post_job.sh      (VB_DIR holds checkpoint_fitted.ckpt; absolute paths)
source tools/b/env_job.sh
t0=$(date +%s)
for s in ${ARMS:?ARMS=NAME=VB_DIR ...}; do
  n=${s%%=*}; d=${s#*=}
  [ -f $d/checkpoint_fitted.ckpt ] || { echo "$n: no checkpoint in $d" | tee -a $OUT/info.txt; continue; }
  inenv /opt/w/venv/bin/python $PROJ/tools/b/gt_fitcontour.py --src $T/frozen --data $DATA --ckpt $d/checkpoint_fitted.ckpt --out $OUT/$n/t_ct --n 4
  echo "$n t_ct rc=$? at $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
  inenv /opt/w/venv/bin/python $PROJ/tools/b/gt_fitcontour.py --src $T/frozen --data $DATA --ckpt $d/checkpoint_fitted.ckpt --out $OUT/$n/none --tx 0 --ty 0 --n 0
  echo "$n none rc=$? at $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
  rm -rf $OUT/$n/t_ct/_D $OUT/$n/none/_D
done
# one-line summary per arm
for f in $OUT/*/t_ct/fitcontour_scales.txt $OUT/*/none/fitcontour_scales.txt; do
  echo "== $f"; grep -E "^f025|^long-scale|^short-scale" $f
done | tee -a $OUT/summary.txt
