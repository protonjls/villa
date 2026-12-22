#!/bin/bash
# PHercParis4 second-scroll test, step 1 (CPU): fetch the z window's inputs, ingest them into one store (human relative and
# absolute windings held out), pack the Lasagna pools, dump the patch grids, and keep ONE tar on scratch.
set -uo pipefail
PROJ=/path/to/project; SCR=/path/to/scratch
Z0=${Z0:-14000}; Z1=${Z1:-16000}; OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}; K=$SCR/b/p4; mkdir -p $K $T/w; umask 022
BSIF=/path/to/sif/vc-builder-ubuntu-26.04-11b6d3c2.sif
in_b() { apptainer exec -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd /opt/w/src/spiral-fitting $BSIF \
  env HOME=$T PYTHONSAFEPATH=1 PYTHONUNBUFFERED=1 SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs "$@" 2>&1 | grep --line-buffered -v "bind mounting"; return ${PIPESTATUS[0]}; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python
{ hostname; nproc; free -g | head -2; df -h $T | tail -1; } | tee $OUT/info.txt
cp $PROJ/tools/p4/*.py $PROJ/tools/p4/prep.sh $OUT/
tar -C $T/w -xf $SCR/envs/spiral-main-e3-a833ac554.tar || { echo "env extract failed"; exit 2; }
if [ -s $K/raw.tar ]; then mkdir -p $T/raw && tar -C $T/raw -xf $K/raw.tar && echo "reused raw.tar"; else
  in_b $PY $PROJ/tools/p4/fetch.py $T/raw $PROJ/runs/p4-probe-a/patch_meta.json.gz $((Z0-160)) $((Z1+160)) | tee -a $OUT/info.txt; [ ${PIPESTATUS[0]} = 0 ] || { echo "fetch failed"; exit 3; }
  tar -C $T/raw -cf $K/raw.tar.tmp . && mv $K/raw.tar.tmp $K/raw.tar; fi
in_b $PY $PROJ/tools/p4/build_store.py $T/raw $T/in | tee -a $OUT/info.txt; [ ${PIPESTATUS[0]} = 0 ] || { echo "ingest failed"; exit 4; }
# the fitter wants the three PCL role toggles equal; relative and absolute windings are simply not in the store
cat > $T/in/config.json <<EOJ
{"z_begin": $Z0, "z_end": $Z1, "input_use_fibers": false}
EOJ
cp $T/in/config.json $T/in/spiral-inputs.json $OUT/
in_b $PY $PROJ/tools/p4/dump_patches.py $T/in/store.vcobj $T/in/patches.pkl $Z0 $Z1 $T/in/config.json | tee -a $OUT/info.txt; [ ${PIPESTATUS[0]} = 0 ] || { echo "report failed"; exit 5; }
in_b $PY pack_resident_pools.py $T/raw/las/p4.lasagna.json --cache $T/in/cache --what normals,grad_mag --verify 2000 | tail -15 | tee -a $OUT/info.txt; [ ${PIPESTATUS[0]} = 0 ] || { echo "pack failed"; exit 6; }
du -sh $T/in/* | tee -a $OUT/info.txt
tar -C $T/in -cf $K/in.tar.tmp . && mv $K/in.tar.tmp $K/in.tar && ls -la $K | tee -a $OUT/info.txt && rm -f $K/raw.tar
echo "prep done" | tee -a $OUT/info.txt
