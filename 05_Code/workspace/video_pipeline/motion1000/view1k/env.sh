#!/bin/bash
# Source inside a Slurm job launched from the batch root.
set -eo pipefail
umask 077
: "$SLURM_JOB_ID"
export MT_ROOT="$PWD" MT_RUNTIME="$PWD/runtime"
export MT_TMP="$(mktemp -d /tmp/zsy-motion."$SLURM_JOB_ID".XXXXXXXX)"
trap 'if [[ "$MT_TMP" == /tmp/zsy-motion."$SLURM_JOB_ID".* ]]; then rm -rf -- "$MT_TMP"; fi' EXIT
module load apps/python/3.11.8
source "$MT_RUNTIME/venv/bin/activate"
mkdir "$MT_TMP"/{src,home,tmp,bin}
cp -a "$MT_ROOT/pipeline-src/." "$MT_TMP/src"
install -m 700 "$MT_TMP/src/motion1000/view1k/node" "$MT_TMP/bin/node"
export TMPDIR="$MT_TMP/tmp" PATH="$MT_TMP/bin:$PATH" PYTHONNOUSERSITE=1
export GOMAXPROCS=2 RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset DEEPSEEK_API_KEY HARNESS_API_KEY HARNESS_BASE_URL NODE_OPTIONS
ulimit -n 4096 || :
cd "$MT_TMP/src"
tar -xf "$MT_RUNTIME/deps.tar"
# Rocky Linux 9 ships glibc 2.34. Only this compositor requires hypot@GLIBC_2.35.
# The newer loader is bound read-only and private to the rendering namespace.
patchelf --set-interpreter /opt/libc/ld-linux-x86-64.so.2 --force-rpath \
    --set-rpath '/opt/libc:$ORIGIN' node_modules/@remotion/compositor-linux-x64-gnu/remotion
node -e 'require("child_process").execFileSync("/opt/libc/ld-linux-x86-64.so.2",
    ["--list", "node_modules/@remotion/compositor-linux-x64-gnu/remotion"])'
node --version
node_modules/.bin/tsc --version
python3 -B -c 'from harness.context import resources; print("Qwen tokenizer",resources()[0].get_vocab_size())'
