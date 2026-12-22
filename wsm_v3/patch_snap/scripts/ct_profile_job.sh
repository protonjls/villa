#!/bin/bash
# CT profile across the fitted windings (results/whole/ct_profile/PLAN.md): smoke pass on one slab, then the full run.
#   ARMS="NAME=ckpt ..." [EXTRA="--inv-max 0.1 --pictures <pictures.json>"] bash ct_profile_job.sh
set -uo pipefail
PROJ=/path/to/project
SCR=/path/to/scratch
DATA=/path/to/pherc0332-kit
ENVTAR=$SCR/envs/spiral-main-e3-a833ac554.tar
BSIF=/path/to/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}; ARMS=${ARMS:?}
umask 022
in_b() { apptainer exec --nv -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd /opt/w/src/spiral-fitting $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt MPLCONFIGDIR=$T/mpl TRITON_CACHE_DIR=$T/triton LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs "$@" 2>&1 | grep --line-buffered -v "bind mounting"; return ${PIPESTATUS[0]}; }
{ hostname; free -g | head -2; df -h $T | tail -1; nvidia-smi -L; } | tee $OUT/info.txt
A=(); for s in $ARMS; do n=${s%%=*}; f=${s#*=}; [ -f "$f" ] || { echo "no checkpoint $f"; exit 2; }; cp "$f" $T/$n.ckpt; sha256sum $T/$n.ckpt | tee -a $OUT/info.txt; A+=("$n=$T/$n.ckpt"); done
mkdir -p $T/w && tar -C $T/w -xf $ENVTAR || { echo "env extract failed"; exit 2; }
cp $PROJ/tools/b/ct_profile.py $T/ && cp $PROJ/tools/b/ct_profile.py $PROJ/results/whole/ct_profile/PLAN.md $OUT/
PY=/opt/w/src/spiral-fitting/.venv/bin/python
t0=$(date +%s)
in_b $PY $T/ct_profile.py --umb $DATA/umbilicus/umbilicus.json --out $OUT/smoke --smoke ${EXTRA:-} "${A[@]}" || { echo "smoke failed: method failure" | tee -a $OUT/info.txt; exit 3; }
echo "smoke ok in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt; t0=$(date +%s)
in_b $PY $T/ct_profile.py --umb $DATA/umbilicus/umbilicus.json --out $OUT/full ${EXTRA:-} "${A[@]}"; rc=$?
echo "full rc=$rc in $(( $(date +%s) - t0 )) s; peak gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)" | tee -a $OUT/info.txt
exit $rc
