#!/bin/bash
# E3 setup (coarse vs fine flow lattice on the team's PHerc0332 FR20 benchmark):
#  1. download the published wc21 input store + wc21/fr20 bundles into $DATA (sha256-checked) and the public
#     Lasagna nx/ny/grad_mag zarrs into ONE tar in $DATA/lasagna/;
#  2. build the spiral-fitting env of villa main $SHA + the coarse-factor patch at /opt/w (uv sync --frozen),
#     run its config/flow tests, and the new test on unpatched main (must fail = sensitivity);
#  3. pack the env into ONE tar on scratch;
#  4. replay the published FR20 seed-1 score with the kit's own runner (exit 0 = identical leaves).
set -uo pipefail
PROJ=/project/6068156/junlong6/AutoAgent/projects/vesuvius-contrib
SCR=/scratch/junlong6/projects/vesuvius-contrib
DATA=/project/6068156/junlong6/datasets/vesuvius-pherc0332-spiral
SHA=${SHA:-de47d3106e1b76d8d2e2434a7d972d17e20f8db7}
PATCH=${PATCH:-$PROJ/tools/jobs/patches/e3-a833ac554.patch}
ENVTAR=${ENVTAR:-$SCR/envs/spiral-main-e3-a833ac554.tar}
SIFD=/project/6068156/junlong6/.cache/vesuvius/sif
BSIF=$SIFD/vc-builder-ubuntu-26.04-11b6d3c2.sif
PSIF=$SIFD/villa-py-d63d3e968.sif   # only for its static uv binary
OUT=${EXP_OUTPUT_DIR:?}; T=${SLURM_TMPDIR:?}
B=https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505
S3=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
LP=PHerc0332/representations/predictions/lasagna/20251211183505-lasagna-20260419180421-L2
LN=PHerc0332-20251211183505-lasagna-20260724
LASTAR=$DATA/lasagna/${LN}_nx_ny_grad_mag.tar
umask 022
mkdir -p $SCR/envs $T/w/src $T/frozen $DATA/lasagna
# vc_reader needs concurrentqueue + blosc2 (not in the builder image): the packed deps tar (KF38: rewrite blosc2.pc prefix);
# unpacked under /opt/w so it travels inside the env tar (runtime LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs, KF39)
DEPS_TAR=$SCR/envs/vcr-deps-cq1.0.4-blosc2-2.15.2.tar
tar -xf $DEPS_TAR -C $T/w || { echo "deps tar missing: method failure"; exit 3; }
sed -i "s#^prefix=.*#prefix=/opt/w/deps#" $T/w/deps/lib/pkgconfig/blosc2.pc
AX="apptainer exec -C -W $T -B /project -B /scratch -B $T -B $T/w:/opt/w"
in_b() { $AX --pwd "${PWD_IN:-/opt/w}" $BSIF env HOME=$T SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt UV_CACHE_DIR=$T/uvcache \
           UV_PYTHON_INSTALL_DIR=/opt/w/uvpy UV_PROJECT_ENVIRONMENT=/opt/w/src/spiral-fitting/.venv UV_PYTHON_PREFERENCE=only-managed \
           CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-8} PYTHONSAFEPATH=1 \
           CMAKE_PREFIX_PATH=/opt/w/deps PKG_CONFIG_PATH=/opt/w/deps/lib/pkgconfig LD_LIBRARY_PATH=/opt/w/deps/lib:/.singularity.d/libs "$@" 2>&1 | grep -v "bind mounting"; return ${PIPESTATUS[0]}; }

echo "== node probe" | tee $OUT/info.txt
{ hostname; nproc; free -g | head -2; df -h $T | tail -1; command -v python3; } | tee -a $OUT/info.txt

# ---- 1. downloads (background) -------------------------------------------------------------------------
get() { local p=$1; mkdir -p "$DATA/$(dirname "$p")"; [ -s "$DATA/$p" ] && return 0   # complete files only: downloads land in .part first
  curl -sS --fail --retry 5 -C - -o "$DATA/$p.part" "$B/$p" && mv "$DATA/$p.part" "$DATA/$p" || echo "DOWNLOAD FAILED $p"; }
getdir() { local p=$1 n; for n in $(curl -sS --fail "$B/$p/" | grep -o 'href="[^"?]*"' | sed 's/href="//; s/"$//' | grep -v -E '^(\.\./|/|https?:)'); do
  case $n in */) getdir "$p/${n%/}";; *) get "$p/$n";; esac; done; }
(
  t0=$(date +%s)
  getdir fr20; get wc21/SHA256SUMS; get wc21/README.md; getdir wc21/inputs; getdir wc21/scripts; get wc21/m1121seam22_wc21.vcobj
  echo "kit downloads done in $(( $(date +%s) - t0 )) s"
  # files written without .part by job 29391023 (killed mid-download) may be truncated: re-get every fr20 file whose sum fails
  ( cd $DATA/fr20 && sha256sum -c SHA256SUMS 2>/dev/null | grep -v ': OK$' | sed 's/: FAILED.*$//' ) | while read -r f; do
    echo "re-get fr20/$f"; rm -f "$DATA/fr20/$f"; get "fr20/$f"; done
  ( cd $DATA/fr20 && sha256sum -c --quiet SHA256SUMS ) && echo "fr20 SHA256SUMS OK" || echo "fr20 SHA256SUMS FAILED"
  ( cd $DATA/wc21 && grep -E ' (m1121seam22_wc21.vcobj|inputs/.*)$' SHA256SUMS | sha256sum -c --quiet ) && echo "wc21 store+inputs OK" || echo "wc21 store/inputs FAILED"
) > $OUT/download_kit.log 2>&1 &
KIT=$!
(
  t0=$(date +%s)
  if [ -s $LASTAR ]; then echo "lasagna tar present"; exit 0; fi
  python3 - "$S3" "$LP" "$LN" "$T/las" <<'EOF'
import os, sys, urllib.request, urllib.parse, re, concurrent.futures as cf
s3, prefix, name, dest = sys.argv[1:5]
keys = [f"{prefix}/{name}.lasagna.json"]
for ch in ("nx", "ny", "grad_mag"):
    token = None
    while True:
        q = {"list-type": "2", "prefix": f"{prefix}/{name}_{ch}.ome.zarr/"}
        if token: q["continuation-token"] = token
        x = urllib.request.urlopen(f"{s3}/?{urllib.parse.urlencode(q)}", timeout=120).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m: break
        token = m.group(1)
def fetch(k):
    p = os.path.join(dest, k[len(prefix) + 1:]); os.makedirs(os.path.dirname(p), exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{s3}/{urllib.parse.quote(k)}", timeout=300) as r, open(p, "wb") as f:
                n = 0
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b); n += len(b)
            return n
        except Exception as e:
            err = e
    raise RuntimeError(f"{k}: {err}")
with cf.ThreadPoolExecutor(32) as ex:
    total = sum(ex.map(fetch, keys))
print(f"lasagna keys {len(keys)}, bytes {total}")
EOF
  rc=$?; [ $rc = 0 ] || { echo "lasagna download FAILED rc=$rc"; exit 1; }
  tar -C $T/las -cf $LASTAR.tmp . && mv $LASTAR.tmp $LASTAR
  echo "lasagna tar $(du -h $LASTAR | cut -f1), $(tar -tf $LASTAR | wc -l) members, in $(( $(date +%s) - t0 )) s"
) > $OUT/download_lasagna.log 2>&1 &
LAS=$!

# ---- 2. env build -------------------------------------------------------------------------------------
t0=$(date +%s)
curl -sS --fail --retry 3 -o $T/villa.tgz https://codeload.github.com/ScrollPrize/villa/tar.gz/$SHA || { echo "tarball download failed"; exit 3; }
tar -xzf $T/villa.tgz -C $T --wildcards "villa-$SHA/spiral-fitting/*" "villa-$SHA/vc_reader/*" "villa-$SHA/vc_object_store/*" || { echo "tar extract failed"; exit 3; }
mv $T/villa-$SHA/{spiral-fitting,vc_reader,vc_object_store} $T/w/src/ && rm -f $T/villa.tgz
cp -a $T/w/src/spiral-fitting $T/unpatched-spiral-fitting   # unpatched main, for the sensitivity check
( cd $T/w/src && patch -p1 --no-backup-if-mismatch < $PATCH ) > $OUT/patch.log 2>&1 || { echo "patch failed"; cat $OUT/patch.log; exit 3; }
echo "source $SHA + $(basename $PATCH) in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
$AX $PSIF cat /opt/uv/bin/uv > $T/uv && chmod +x $T/uv
t0=$(date +%s)
PWD_IN=/opt/w/src/spiral-fitting in_b $T/uv sync --frozen > $OUT/uv_sync.log
rc=$?; echo "uv sync rc=$rc after $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt
[ "$rc" = 0 ] || { tail -30 $OUT/uv_sync.log; echo "uv sync failed: method failure"; kill $KIT $LAS; exit 4; }
PY=/opt/w/src/spiral-fitting/.venv/bin/python
in_b $PY -c "import sys, torch, vc_object_store, vc_reader; print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda)" | tee -a $OUT/info.txt
in_b $T/uv pip freeze --python $PY > $OUT/pip_freeze.txt

# ---- tests (CPU node: CUDA tests skip) ----
TESTS="tests/test_flow_low_res_scale_factor.py tests/test_config.py tests/test_checkpoint_tolerance.py tests/test_flow_stage_slabs.py tests/test_flow_grad_smoothing.py tests/test_checkpoint_load.py"
PWD_IN=/opt/w/src/spiral-fitting in_b $PY -m pytest -q -p no:cacheprovider $TESTS > $OUT/pytest_patched.log
echo "pytest patched rc=$? : $(tail -1 $OUT/pytest_patched.log)" | tee -a $OUT/info.txt
cp $T/w/src/spiral-fitting/tests/test_flow_low_res_scale_factor.py $T/unpatched-spiral-fitting/tests/
PWD_IN=$T/unpatched-spiral-fitting in_b $PY -m pytest -q -p no:cacheprovider tests/test_flow_low_res_scale_factor.py tests/test_config.py > $OUT/pytest_unpatched_newtest.log
echo "pytest unpatched main + new test rc=$? (must fail) : $(tail -1 $OUT/pytest_unpatched_newtest.log)" | tee -a $OUT/info.txt
grep -E "^(FAILED|ERROR)" $OUT/pytest_unpatched_newtest.log | head -10 | tee -a $OUT/info.txt

# ---- 3. pack env ----
t0=$(date +%s)
tar -C $T/w -cf $ENVTAR.tmp src uvpy deps && mv $ENVTAR.tmp $ENVTAR
echo "env tar $(du -h $ENVTAR | cut -f1), $(tar -tf $ENVTAR | wc -l) members, in $(( $(date +%s) - t0 )) s" | tee -a $OUT/info.txt

# ---- 4. score replay of published FR20 s1 ----
wait $KIT; echo "kit: $(tail -3 $OUT/download_kit.log | tr '\n' ' ')" | tee -a $OUT/info.txt
wait $LAS; echo "lasagna: $(tail -1 $OUT/download_lasagna.log)" | tee -a $OUT/info.txt
in_b $PY -c "import tarfile,sys; tarfile.open(sys.argv[1],'r:zst').extractall(sys.argv[2], filter='tar')" \
  $DATA/eval/frozen_source_s1_f327248db2c1f694.tar.zst $T/frozen
t0=$(date +%s)
PWD_IN=$T in_b bash $DATA/fr20/scripts/run_main.sh score --data $DATA --src $T/frozen --villa /opt/w/src --out $T/score-fr20 --seed 1 > $OUT/score_fr20_s1.log
rc=$?; echo "run_main score FR20 s1 rc=$rc in $(( $(date +%s) - t0 )) s (0 = identical leaves)" | tee -a $OUT/info.txt
tail -8 $OUT/score_fr20_s1.log
cp $T/score-fr20/published/s1/{scores_trim.json,compare.txt} $OUT/ 2>/dev/null; cp $T/score-fr20/logs/*.log $OUT/ 2>/dev/null
echo done | tee -a $OUT/info.txt
