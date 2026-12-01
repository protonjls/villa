#!/bin/bash
# B step 2a: stage what one PHerc0332 dataset arm needs into the datasets library as FEW files.
#   stage_arm.sh ARM PLAN_DIR       (PLAN_DIR = output of plan_arm.py: needed_loose.txt, needed_archives.txt)
# - archives (*.tar.zst) are downloaded as-is to $DATA/<published path>
# - loose files are downloaded into $SLURM_TMPDIR, sha256-checked against repro/members.sha256 and packed into ONE
#   tar $DATA/packs/loose_<ARM>.tar (published relative paths)
# - repro index files the assembler and run_reference.sh need (members, delta members, arm manifest + mtimes,
#   launch invocations, M6 recipes/runs for both seeds) are downloaded loose (a few hundred small files)
set -uo pipefail
ARM=${1:?arm}; PLAN=${2:?plan dir}
DATA=${DATA:?local copy of the PHerc0332 kit}
B=https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505
T=${SLURM_TMPDIR:?}; OUT=${EXP_OUTPUT_DIR:?}
umask 022; mkdir -p $DATA/packs $T/loose
# success = curl's exit status (published marker files such as stage.valid are empty)
get() { local p=$1 dst=${2:-$DATA}; mkdir -p "$dst/$(dirname "$p")"
  [ -e "$dst/$p" ] || { curl -sS --fail --retry 4 --retry-delay 5 -o "$dst/$p.part" "$B/$p" && mv "$dst/$p.part" "$dst/$p"; }
  [ -e "$dst/$p" ] || { rm -f "$dst/$p.part"; echo "DOWNLOAD FAILED $p" >> $OUT/failed.txt; }; }
getdir() { local p=$1 names; names=$(curl -sS --fail "$B/$p/" | grep -o 'href="[^"?]*"' | sed 's/href="//; s/"$//' | grep -v -E '^(\.\./|/|https?:)')
  for n in $names; do case $n in */) getdir "$p/${n%/}";; *) get "$p/$n";; esac; done; }
export -f get; export B DATA OUT
start=$(date +%s)
# 1. index + recipe files
for p in repro/members.sha256 repro/delta/lasagna_inputs.members.sha256 repro/delta/other.members.sha256 \
         repro/arms/$ARM/dataset_manifest.json repro/arms/$ARM/mtimes.json.gz repro/assemble_arm.py repro/check_track_caches.py \
         repro/dataset_manifest.py repro/compare_scores.py repro/run_reference.sh repro/README.md INVENTORY.json README.md; do get $p; done
getdir repro/launch
for s in s1 s2; do getdir repro/recipes/M6/$s; for st in Va Vb; do for f in checkpoint_fitted.ckpt manifest.json satisfied_fitted.json; do get repro/runs/M6/$s/$st/$f; done; done; done
echo "index files done after $(( $(date +%s) - start )) s" | tee -a $OUT/info.txt
# 2. archives
cut -f4 $PLAN/needed_archives.txt | while read -r a; do get "$a"; done
echo "archives done after $(( $(date +%s) - start )) s: $(cut -f4 $PLAN/needed_archives.txt | while read -r a; do du -b $DATA/$a | cut -f1; done | awk '{s+=$1} END {print s}') B" | tee -a $OUT/info.txt
# 3. loose files -> one tar
cut -f2 $PLAN/needed_loose.txt > $T/loose.list
xargs -P 8 -I{} bash -c 'get "$1" '"$T"'/loose' _ {} < $T/loose.list
echo "loose downloaded after $(( $(date +%s) - start )) s: $(find $T/loose -type f | wc -l) files" | tee -a $OUT/info.txt
# 3b. packed track stores the server refuses (HTTP 403 on tta_L2_th0.3.dbm.vctracks, 2026-11-28): rebuild each
#     from its published DBM with the frozen writer and require sha256 == published (tools/b/regen_store.py)
for st in $(grep -o '^tracks/[^/]*\.dbm\.vctracks/' $T/loose.list | sort -u); do
  st=${st%/}; dbmrel=${st%.vctracks}
  grep -q -F "$st/" $OUT/failed.txt 2>/dev/null || continue   # every store file downloaded
  [ -f "$T/loose/$dbmrel" ] || { echo "regen $st: DBM missing"; continue; }
  rm -rf "$T/loose/$st"
  [ -n "${PROJ:-}" ] || { source tools/b/env_job.sh; }
  t0=$(date +%s)
  inenv /opt/w/venv/bin/python -I $PROJ/tools/b/regen_store.py $T/frozen $T/loose/$dbmrel $DATA/repro/arms/$ARM/mtimes.json.gz \
    $DATA/repro/members.sha256 $dbmrel | tee -a $OUT/info.txt
  rc=${PIPESTATUS[0]}; echo "regen $st rc=$rc after $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
  [ $rc = 0 ] && [ -f $OUT/failed.txt ] && { grep -v -F "$st/" $OUT/failed.txt > $OUT/failed.tmp; mv $OUT/failed.tmp $OUT/failed.txt; }
done
python3 -I - $DATA/repro/members.sha256 $T/loose $T/loose.list <<'PY' | tee -a $OUT/info.txt
import hashlib, sys
want = {}
for l in open(sys.argv[1]):
    h, s, p = l.rstrip('\n').split('  ', 2)
    if '::' not in p and not h.startswith('symlink:'): want[p] = (h, int(s))
bad = 0; n = 0
for p in open(sys.argv[3]).read().split('\n'):
    if not p: continue
    n += 1
    try:
        d = open(f'{sys.argv[2]}/{p}', 'rb').read()
    except OSError:
        bad += 1; print('MISSING', p); continue
    if p not in want or hashlib.sha256(d).hexdigest() != want[p][0] or len(d) != want[p][1]:
        bad += 1; print('MISMATCH', p)
print(f'loose verify: {n} files, {bad} bad')
sys.exit(1 if bad else 0)
PY
[ "${PIPESTATUS[0]}" = 0 ] || { echo "loose verification failed"; exit 3; }
tar -C $T/loose -cf $DATA/packs/loose_$ARM.tar.tmp -T $T/loose.list && mv $DATA/packs/loose_$ARM.tar.tmp $DATA/packs/loose_$ARM.tar
echo "pack $(du -h $DATA/packs/loose_$ARM.tar | cut -f1), $(tar -tf $DATA/packs/loose_$ARM.tar | wc -l) members" | tee -a $OUT/info.txt
cp $PLAN/needed_loose.txt $PLAN/needed_archives.txt $DATA/packs/ 2>/dev/null; mv $DATA/packs/needed_loose.txt $DATA/packs/needed_loose_$ARM.txt; mv $DATA/packs/needed_archives.txt $DATA/packs/needed_archives_$ARM.txt
[ -s $OUT/failed.txt ] && { echo "FAILED downloads:"; cat $OUT/failed.txt; exit 4; }
echo "files in DATA: $(find $DATA -type f | wc -l), $(du -sh $DATA | cut -f1); total $(( $(date +%s) - start )) s" | tee -a $OUT/info.txt
