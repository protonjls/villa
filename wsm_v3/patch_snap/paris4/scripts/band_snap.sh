#!/bin/bash
# PHercParis4 test, step 2 (copy of tools/b/wsm_band_job.sh; the band stays on node-local disk and only the snapped patch
# positions are kept). Original header: Winding surface model v3 band over the PHerc0332 kit's test window (L2), for track extraction (tracks route of the
# WSM build test). Runs infer_volume like wsm_lines_job.sh, then packs fields.zarr/band (+ group metadata) into one tar
# on scratch ($SCR/b/wsm/<EXP_NAME>-band.tar). No line scoring here.
# Env: the villa-main spiral env tar (python 3.14, torch 2.11 cu128, zarr, triton) + vc_reader rebuilt at $SHA +
# vesuvius/src and dinovol on PYTHONPATH. Model output and fields.zarr stay on node-local disk.
set -uo pipefail
PROJ=/path/to/project
SCR=/path/to/scratch
DATA=/path/to/pherc0332-kit
SHA=${SHA:-4aedfb25892acd8f2b662b6e6d50cc845df5335c}
CKPT_URL=${CKPT_URL:-https://huggingface.co/scrollprize/winding_surface_model_v3/resolve/c465422ef757649cbe3e4c9e0c98316129453e71/winding_surface_model_v3.pt}
ENVTAR=$SCR/envs/spiral-main-e3-a833ac554.tar
SIFD=/path/to/sif
BSIF=$SIFD/vc-builder-ubuntu-26.04-11b6d3c2.sif
PSIF=$SIFD/villa-py-d63d3e968.sif   # only for its static uv binary
VOL=${VOL:-s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr}
BBOX=${BBOX:-"13960 1340 1468 16040 7372 7460"}
UMB_YX=${UMB_YX:-"4585.0 4460.0"}   # only sets the phase branch cut; band does not depend on it
OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}
umask 022
NV=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && NV="--nv"
in_b() { apptainer exec $NV -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w --pwd "${PWD_IN:-$T}" $BSIF \
  env HOME=$T SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt UV_CACHE_DIR=$T/uvcache UV_PYTHON_INSTALL_DIR=/opt/w/uvpy \
  UV_PYTHON_PREFERENCE=only-managed CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-8} PYTHONSAFEPATH=1 \
  MPLCONFIGDIR=$T/mpl TRITON_CACHE_DIR=$T/triton CMAKE_PREFIX_PATH=/opt/w/deps PKG_CONFIG_PATH=/opt/w/deps/lib/pkgconfig \
  LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs PYTHONPATH=/opt/w/src2/vesuvius/src:/opt/w/src2/dinovol \
  OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} "$@" 2>&1 | grep -v "bind mounting"; return ${PIPESTATUS[0]}; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python

{ echo "sha $SHA ckpt $CKPT_URL bbox $BBOX umb $UMB_YX gpus ${GPUS:-0} bs ${BS:-4}"; hostname; nproc; free -g | head -2; df -h $T | tail -1; nvidia-smi -L 2>/dev/null; } | tee $OUT/info.txt
t0=$(date +%s)
mkdir -p $T/w/src2 $T/wsm
tar -C $T/w -xf $ENVTAR || { echo "env extract failed: method failure"; exit 2; }
( curl -sS --fail --retry 5 -L -o $T/ckpt.pt "$CKPT_URL" && echo "ckpt ok $(stat -c %s $T/ckpt.pt) bytes" ) > $T/ckpt.log 2>&1 &
CK=$!
cp $SCR/tmp/villa-src-$SHA.tgz $T/villa.tgz 2>/dev/null || curl -sS --fail --retry 3 -o $T/villa.tgz https://codeload.github.com/ScrollPrize/villa/tar.gz/$SHA || { echo "tarball download failed: method failure"; exit 3; }
tar -xzf $T/villa.tgz -C $T --wildcards "villa-$SHA/vesuvius/src/*" "villa-$SHA/vc_reader/*" "villa-$SHA/dinovol/*" || { echo "tar extract failed"; exit 3; }
mv $T/villa-$SHA/{vesuvius,vc_reader,dinovol} $T/w/src2/ && rm -rf $T/villa.tgz $T/villa-$SHA
apptainer exec -C -W $T $PSIF cat /opt/uv/bin/uv > $T/uv && chmod +x $T/uv
echo "staged env + source in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
# vc_reader here is built without CUDA; Normalize on a CUDA tensor raises (wsm-lines-v3-a) -> normalize on CPU (local patch)
in_b $PY -I $PROJ/tools/b/wsm_cpu_norm_patch.py /opt/w/src2/vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/model.py | tee -a $OUT/info.txt
[ "${PIPESTATUS[0]}" = 0 ] || { echo "cpu-norm patch failed: method failure"; exit 7; }

# vc_reader at $SHA (infer_volume uses its ZarrWriter / open_zarr / transforms); keep the old build if this fails
t1=$(date +%s)
in_b $T/uv pip install --python $PY --reinstall-package vc-reader "/opt/w/src2/vc_reader[reader,transforms,torch]" > $OUT/vcr_build.log
echo "vc_reader rebuild rc=$? in $(( $(date +%s) - t1 )) s" | tee -a $OUT/info.txt
# keep the env's torch: an unpinned timm pulls the latest torchvision and torch 2.16, where timm 1.0.20 fails to import
# (torch.jit.interface missing; wsm-lines-a)
in_b $T/uv pip install --python $PY --extra-index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" "timm==1.0.20" pynrrd cachetools pyyaml pillow scikit-image tifffile tqdm > $OUT/pip_extra.log
echo "extra deps rc=$?" | tee -a $OUT/info.txt
in_b $PY -c "import torch, vc_reader, timm, zarr; import vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume as m; print('import ok torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', 'zarr', zarr.__version__)" | tee -a $OUT/info.txt
[ "${PIPESTATUS[0]}" = 0 ] || { echo "import failed: method failure"; exit 6; }
in_b $T/uv pip freeze --python $PY > $OUT/pip_freeze.txt
wait $CK; cat $T/ckpt.log | tee -a $OUT/info.txt
[ -s $T/ckpt.pt ] || { echo "no checkpoint: method failure"; exit 4; }
sha256sum $T/ckpt.pt | tee -a $OUT/info.txt

K=$SCR/b/p4; cp $PROJ/tools/p4/{snap_all.py,band_only.py,band_snap.sh} $PROJ/tools/b/patch_snap.py $OUT/
[ -s $K/in.tar ] && mkdir -p $T/in && tar -C $T/in -xf $K/in.tar ./patches.pkl ./held ./umbilicus.json || { echo "no inputs tar: method failure"; exit 8; }
chain() {  # NAME EVERY z0 y0 x0 z1 y1 x1: band of the box -> dense array -> snapped patches (every EVERY-th) in $T/NAME.pkl
  local n=$1 ev=$2; shift 2; local t2=$(date +%s)
  in_b $PY $PROJ/tools/p4/band_only.py --volume "$VOL" --volume-scale 2 --ckpt $T/ckpt.pt --out $T/$n --bbox $* --gpus ${GPUS:-0} \
    --batch-size ${BS:-4} --no-tifxyz --umbilicus-yx $UMB_YX --cache-dir $T/zcache --cache-writes --log-every 100 > $OUT/infer_$n.log
  local rc=$?; echo "$n: infer rc=$rc in $(( $(date +%s) - t2 )) s; $(grep 'Stage1 done' $OUT/infer_$n.log)" | tee -a $OUT/info.txt
  [ $rc = 0 ] || { tail -40 $OUT/infer_$n.log; return 5; }
  du -sh $T/$n/fields.zarr/band | tee -a $OUT/info.txt; rm -rf $T/zcache $T/$n/scratch* $T/$n/fields.zarr/Q; t2=$(date +%s)
  tar -C $T/$n -cf $T/$n.tar fields.zarr/band && rm -rf $T/$n || return 6
  apptainer exec -C -B /project -B $T --pwd $T $PSIF /opt/venv/spiral/bin/python -I $PROJ/tools/b/band_dense.py $T/$n.tar $T/$n.npy $* 2>&1 | grep -v "bind mount" | tail -1 | tee -a $OUT/info.txt
  [ -s $T/$n.npy ] || return 7
  in_b env OMP_NUM_THREADS=1 SNAP_EVERY=$ev SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8} $PY $PROJ/tools/p4/snap_all.py $T/in/patches.pkl $T/$n.npy $1,$2,$3 $T/$n.pkl $T/in/held $T/in/umbilicus.json | tee -a $OUT/info.txt
  [ ${PIPESTATUS[0]} = 0 ] || return 9; echo "$n: dense + snap in $(( $(date +%s) - t2 )) s" | tee -a $OUT/info.txt; }
chain mini 40 14080 4500 4900 14336 5012 5412 || { echo "mini chain failed ($?): nothing spent on the full box"; exit 10; }
rm -f $T/mini.*
chain full 1 $BBOX; rc=$?
[ $rc = 0 ] || { echo "full chain failed ($rc)"; [ -s $T/full.tar ] && cp $T/full.tar $K/band.tar && ls -la $K; exit 11; }
cp $T/full.pkl $OUT/snap_cache.pkl && ls -la $OUT/snap_cache.pkl | tee -a $OUT/info.txt; echo "band+snap done" | tee -a $OUT/info.txt
