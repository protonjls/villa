#!/bin/bash
# B experiment E1: the published neural winding model (hf scrollprize/winding_model_9um) on PHerc0332, seeded on a
# frozen-tree spiral fit, written as the compact Spiral supervision store (main's infer_winding_volume.py
# --spiral-supervision-only), then validated with the FROZEN fit's own loader (winding_supervision.py, identical in
# main and the frozen tree).
#   wind_infer_job.sh CKPT STORE_NAME ZC_LO ZC_HI [extra infer args...]
#     CKPT       frozen-tree checkpoint_fitted.ckpt (seeds: raw spiral, the frozen tree's build_seed_rays)
#     STORE_NAME output store name; kept as ONE tar in $SCR/b/<STORE_NAME>.tar
#     ZC_LO/HI   level-2 z chunk range (128 slices each) to fetch; seeds use z [ZC_LO*128+64, ZC_HI*128-64)
source tools/b/env_job.sh
CK=${1:?ckpt}; NAME=${2:?name}; ZCLO=${3:?}; ZCHI=${4:?}; shift 4
EXTRA=("$@")
PSIF=${PSIF:?apptainer image with the villa vesuvius python env}
TARBALL=$SCR/tmp/villa-b0306b882e53faaf91d8319fa7af02b0f1b63d3f.tar.gz
DEPS_TAR=$SCR/envs/vcr-deps-cq1.0.4-blosc2-2.15.2.tar; DEPS=$T/deps
mkdir -p $SCR/b
{ hostname; nproc; nvidia-smi -L; df -h $T | tail -1; } >> $OUT/info.txt 2>&1
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 30 > $OUT/gpu_mem.csv 2>/dev/null & SMI=$!
Z0=${SEED_Z0:-$(( ZCLO * 128 + 64 ))}; Z1=${SEED_Z1:-$(( ZCHI * 128 - 64 ))}  # SEED_Z0/SEED_Z1 env override (z shards)
# 1. volume (background) while the envs build
python3 -I $PROJ/tools/b/fetch_l2.py $T/vol.zarr $ZCLO $ZCHI --threads 32 > $OUT/fetch.log 2>&1 & FETCH=$!
# 2. seeds with the frozen env
t0=$(date +%s)
inenv env SPIRAL_SCRIPTS_DIR=/opt/w/src/spiral-fitting /opt/w/venv/bin/python $PROJ/tools/b/seed_rays.py $CK $DATA/umbilicus/umbilicus.json \
  $T/seeds.npz --z-range $Z0 $Z1 --winding-step 3 --seed-spacing 60 > $OUT/seeds.log
echo "seeds rc=$? in $(( $(date +%s) - t0 )) s: $(tail -1 $OUT/seeds.log)" | tee -a $OUT/info.txt
[ -s $T/seeds.npz ] || { tail -30 $OUT/seeds.log; kill $SMI $FETCH; exit 3; }
# 3. main vesuvius env (vc_reader built from source with the kept deps tar)
tar -xf $DEPS_TAR -C $T && sed -i "s#^prefix=.*#prefix=$DEPS#" $DEPS/lib/pkgconfig/blosc2.pc
TOP=$(tar -tzf "$TARBALL" | head -1 | cut -d/ -f1)
mkdir -p $T/msrc && tar -xzf "$TARBALL" -C $T/msrc "$TOP/vesuvius" "$TOP/vc_reader" "$TOP/vc_object_store" "$TOP/gpu_manager" "$TOP/volume-cartographer" || exit 2
MS=$T/msrc/$TOP
apptainer exec -C -W $T -B $T $PSIF cat /opt/uv/bin/uv 2>/dev/null > $T/uv; chmod +x $T/uv
inm() { apptainer exec --nv -C -W $T -B /project -B /scratch -B $T --pwd "${PWD_IN:-$T}" $BSIF env HOME=$T SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
  UV_CACHE_DIR=$T/uvcache UV_PYTHON_INSTALL_DIR=$T/uvpy UV_PROJECT_ENVIRONMENT=$T/mvenv UV_PYTHON_PREFERENCE=only-managed UV_CONCURRENT_BUILDS=1 \
  CMAKE_BUILD_PARALLEL_LEVEL=8 PYTHONSAFEPATH=1 CMAKE_PREFIX_PATH=$DEPS PKG_CONFIG_PATH=$DEPS/lib/pkgconfig LD_LIBRARY_PATH=$DEPS/lib:/.singularity.d/libs \
  HF_HOME=$HF_HOME MPLCONFIGDIR=$T/mpl TRITON_CACHE_DIR=$T/triton OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} "$@" 2>&1 | grep -v "bind mounting"; return ${PIPESTATUS[0]}; }
t0=$(date +%s)
PWD_IN=$MS/vesuvius inm $T/uv sync --frozen --extra models --no-install-package volume-cartographer --no-install-package vc-object-store > $OUT/uv_sync_main.log
rc=$?; echo "main env uv sync rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
[ $rc = 0 ] || { tail -30 $OUT/uv_sync_main.log; kill $SMI $FETCH; exit 4; }
MPY=$T/mvenv/bin/python
inm $MPY -c "import torch, vc_reader; print('main env torch', torch.__version__, 'cuda', torch.cuda.is_available())" | tee -a $OUT/info.txt
MODEL=$(inm $MPY -c "from huggingface_hub import hf_hub_download as d; d('scrollprize/winding_model_9um','config.json'); print(d('scrollprize/winding_model_9um','ckpt_final.pth'))" | tail -1)
echo "model $MODEL" | tee -a $OUT/info.txt
wait $FETCH; echo "fetch rc=$?: $(tail -1 $OUT/fetch.log)" | tee -a $OUT/info.txt
# 4. inference -> compact store
t0=$(date +%s)
G=$(echo ${CUDA_VISIBLE_DEVICES:-0} | tr ',' '\n' | awk '{print NR-1}' | paste -sd,)
PWD_IN=$MS/vesuvius/src inm $MPY -m vesuvius.neural_tracing.winding_models.infer_winding_volume $CK $T/store \
  --reference-zarr $T/vol.zarr --volume-scale 0 --model-ckpt $MODEL --umbilicus $DATA/umbilicus/umbilicus.json \
  --seed-rays-npz $T/seeds.npz --winding-step 3 --seed-spacing 60 --gpus $G --spiral-supervision-only "${EXTRA[@]}" > $OUT/infer.log
rc=$?; dt=$(( $(date +%s) - t0 ))
echo "infer rc=$rc in $dt s" | tee -a $OUT/info.txt
tail -25 $OUT/infer.log
# 5. validate with the frozen fit's loader
inenv /opt/w/venv/bin/python - $T/store <<'EOF' | tee -a $OUT/info.txt
import json, sys
sys.path.insert(0, '/opt/w/src/spiral-fitting')
import winding_supervision as ws
m = json.load(open(f'{sys.argv[1]}/manifest.json'))
print('manifest', {k: m.get(k) for k in ('artifact_type', 'format_version', 'num_rays', 'num_crossings', 'export_mode')})
s = ws.load_winding_inference_store(sys.argv[1], 'cpu', verify=True)
print('frozen loader OK:', type(s).__name__, getattr(s, 'summary', None) if not callable(getattr(s, 'summary', None)) else s.summary())
EOF
du -sh $T/store | tee -a $OUT/info.txt
tar -C $T -cf $SCR/b/$NAME.tar store seeds.npz && echo "kept $SCR/b/$NAME.tar ($(du -h $SCR/b/$NAME.tar | cut -f1))" | tee -a $OUT/info.txt
kill $SMI 2>/dev/null
exit $rc
