#!/bin/bash
# B step 2: assemble a PHerc0332 dataset arm in $SLURM_TMPDIR and refit a published reference with the kit's
# run_reference.sh fit (equivalent replay of the recorded commands; GPU).
#   refit_job.sh REF SEED STAGE ARM        STAGE = both (Va 10k + Vb 25k) | Vb (resume from the published Va)
source tools/b/env_job.sh
REF=${1:?ref}; SEED=${2:?seed}; STAGE=${3:?both|Vb}; ARM=${4:?arm}
{ hostname; nproc; free -g | head -2; df -h $T | tail -1; nvidia-smi -L; } >> $OUT/info.txt 2>&1
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 60 > $OUT/gpu_mem.csv 2>/dev/null &
SMI=$!
t0=$(date +%s)
mkdir -p $T/data
tar -C $T/data -xf $DATA/packs/loose_$ARM.tar || { echo "loose tar extract failed"; exit 3; }
cp -rs --update=none $DATA/. $T/data/ || { echo "symlink tree failed"; exit 3; }  # coreutils 9.3: cp -n exits 1 on a skipped file
echo "data tree in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
t0=$(date +%s)
inenv /opt/w/venv/bin/python $PROJ/tools/b/assemble_arm_pyzstd.py --data $T/data --manifest $DATA/repro/arms/$ARM/dataset_manifest.json \
  --root $T/root --workers 12 > $T/assemble.log
rc=$?
python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print('assembled', r['arm'], 'entries', r['fresh_entries'], 'of', r['original_entries'], 'differences', r['differences'], r['first_differences'][:5])" $T/root/assembled_$ARM.json 2>&1 | tee -a $OUT/info.txt
echo "assemble rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
grep -v '"entries"' $T/assemble.log | head -40 > $OUT/assemble_head.log
[ $rc = 0 ] || { echo "assembly failed: method failure"; kill $SMI; exit 4; }
AD=$T/root/media/djosey/nvme4/spiral_0332/$ARM
inenv /opt/w/venv/bin/python $DATA/repro/check_track_caches.py $T/frozen $AD | tee -a $OUT/info.txt
VA=$(python3 -c "import json; print(json.load(open('$DATA/repro/recipes/$REF/$SEED/lineage.json'))['Va']['tag'])")
VB=$(python3 -c "import json; print(json.load(open('$DATA/repro/recipes/$REF/$SEED/lineage.json'))['Vb']['tag'])")
# tail -F follows by name until run_reference creates the logs
tail -F $T/out/D/work/fit_$VA.log > $OUT/fit_$VA.log 2>/dev/null & TA=$!
tail -F $T/out/D/work/fit_$VB.log > $OUT/fit_$VB.log 2>/dev/null & TB=$!
t0=$(date +%s)
inenv env -u PYTHONSAFEPATH bash $DATA/repro/run_reference.sh fit --data $T/data --src $T/frozen --ref $REF --seed $SEED --out $T/out \
  --arm-root $T/root --py /opt/w/venv/bin/python --stage $STAGE > $OUT/run_reference.log
rc=$?
echo "run_reference fit $REF $SEED $STAGE rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
kill $TA $TB $SMI 2>/dev/null
# keep the small results and the fitted checkpoints (no meshes, no caches)
for R in $T/out/D/out/*; do
  [ -d "$R" ] || continue
  d=$OUT/$(basename $R); mkdir -p $d
  for f in checkpoint_fitted.ckpt manifest.json scores.json scores_trim.json scoretrim.log compare.txt satisfied_fitted.json \
           satisfaction_metrics_fitted.json abs_winding_audit.jsonl training_metrics.jsonl stage.valid; do
    [ -e $R/$f ] && cp $R/$f $d/
  done
  ls $R > $d/listing.txt
  for m in $R/mesh*; do [ -e "$m" ] && tar -C $R -cf $SCR/b/${EXP_NAME}_$(basename $R)_$(basename $m).tar $(basename $m) \
    && echo "kept $SCR/b/${EXP_NAME}_$(basename $R)_$(basename $m).tar" | tee -a $OUT/info.txt; done
done
cp $T/out/D/work/s1/score_*.log $T/out/D/work/density/trackhash_*.json $OUT/ 2>/dev/null
cp $T/out/relocation.diff $OUT/ 2>/dev/null
du -sh $T/out/D/out/* $T/out/D/cache_* 2>/dev/null | tee -a $OUT/info.txt
echo done | tee -a $OUT/info.txt
exit $rc
