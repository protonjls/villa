#!/bin/bash
# Common prelude for B jobs: frozen spiral env at /opt/w (from the packed env tar), frozen source at $T/frozen,
# and a helper `inenv CMD...` that runs CMD inside the builder image with the env bound.
#   source tools/b/env_job.sh
set -uo pipefail
PROJ=${PROJ:?project dir holding tools/b and runs/}
SCR=${SCR:?scratch dir for the env tar and arm packs}
DATA=${DATA:?local copy of the PHerc0332 kit}
ENVTAR=$SCR/envs/spiral-s1_f327.tar
BSIF=${BSIF:?Ubuntu 26.04 apptainer image with python 3.14}
T=${SLURM_TMPDIR:?}; OUT=${EXP_OUTPUT_DIR:?}
B=https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505
umask 022
mkdir -p $T/w $T/frozen
if [ ! -x $T/w/venv/bin/python ]; then
  t0=$(date +%s); tar -C $T/w -xf $ENVTAR || { echo "env tar extract failed"; exit 2; }
  echo "env extracted in $(( $(date +%s) - t0 )) s" >> $OUT/info.txt
fi
NV=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && NV="--nv"
inenv() { apptainer exec $NV -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd "${PWD_IN:-$T}" $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 MPLCONFIGDIR=$T/mpl TRITON_CACHE_DIR=$T/triton "$@" 2>&1 | grep -v "bind mounting"; return ${PIPESTATUS[0]}; }
if [ ! -d $T/frozen/spiral-fitting ]; then
  inenv /opt/w/venv/bin/python -c "import tarfile,sys; tarfile.open(sys.argv[1],'r:zst').extractall(sys.argv[2], filter='tar')" \
    $DATA/eval/frozen_source_s1_f327248db2c1f694.tar.zst $T/frozen || { echo "frozen src extract failed"; exit 2; }
fi
