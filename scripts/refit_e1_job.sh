#!/bin/bash
# B experiment E1: refit_job.sh (assemble a PHerc0332 arm, refit REF/SEED with the kit's run_reference.sh fit) plus
#   (1) OVR_JSON: a JSON object merged into BOTH stages' recipe overrides (the job's symlinked DATA copy is patched;
#       DATA itself is untouched), copies in $OUT/overrides_<stage>.json;
#   (2) WIND_STORE_TAR: a tar holding store/ (compact winding-inference store) unpacked as <arm>/winding_inference,
#       the fit's conventional path for that input.
#   OVR_JSON='{...}' WIND_STORE_TAR=... refit_e1_job.sh REF SEED STAGE ARM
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
for st in Va Vb; do
  f=$T/data/repro/recipes/$REF/$SEED/$st/overrides.json
  python3 - "$f" "$OUT/overrides_$st.json" >> $OUT/info.txt 2>&1 <<'PY' || { echo "override patch failed" | tee -a $OUT/info.txt; exit 3; }
import json, os, sys
f, keep = sys.argv[1:3]
o = json.load(open(f)); patch = json.loads(os.environ.get('OVR_JSON') or '{}')
changed = {k: (o.get(k), v) for k, v in patch.items() if o.get(k) != v}
o.update(patch); os.remove(f); json.dump(o, open(f, 'w'), indent=1); json.dump(o, open(keep, 'w'), indent=1)
print(os.path.basename(os.path.dirname(f)), 'overrides changed:', changed)
PY
done
t0=$(date +%s)
inenv /opt/w/venv/bin/python $PROJ/tools/b/assemble_arm_pyzstd.py --data $T/data --manifest $DATA/repro/arms/$ARM/dataset_manifest.json \
  --root $T/root --workers 12 > $T/assemble.log
rc=$?
python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print('assembled', r['arm'], 'entries', r['fresh_entries'], 'of', r['original_entries'], 'differences', r['differences'], r['first_differences'][:5])" $T/root/assembled_$ARM.json 2>&1 | tee -a $OUT/info.txt
echo "assemble rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
grep -v '"entries"' $T/assemble.log | head -40 > $OUT/assemble_head.log
[ $rc = 0 ] || { echo "assembly failed: method failure"; kill $SMI; exit 4; }
AD=$T/root/media/djosey/nvme4/spiral_0332/$ARM
if [ -n "${WIND_STORE_TAR:-}" ]; then
  mkdir -p $AD/winding_inference && tar -xf $WIND_STORE_TAR -C $AD/winding_inference --strip-components=1 || { echo "store unpack failed"; exit 3; }
  python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print('winding store', sys.argv[2], 'rays', m['num_rays'], 'crossings', m['num_crossings'], 'fingerprint', m['fingerprint'])" \
    $AD/winding_inference/manifest.json $WIND_STORE_TAR | tee -a $OUT/info.txt
fi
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
grep -h -i -E "winding.inference|winding_model|dense_spacing_mode" $OUT/fit_$VA.log $OUT/fit_$VB.log 2>/dev/null | grep -v -E "^\s*$" | sort | uniq -c | sort -rn | head -20 > $OUT/winding_log_lines.txt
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
