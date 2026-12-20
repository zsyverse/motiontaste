#!/bin/bash
# JS2. Place the frozen model.py + lowmem.py beside these scripts.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
home="$PWD"
mode="${1:?choose probe, train or eval}"
case "$mode" in
    probe) count="${2:?give count at a shard boundary}";;
    train) count=500;;
    eval) count=550;;
    *) exit 2;;
esac
export PATH="$HOME/motiontaste/serve/mc/bin:$PATH"
export PYTHONPATH="$home:$home/../deps" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
export QWEN_BASE=/data/models/Qwen3.5-9B
export CUDA_VISIBLE_DEVICES="${MOTION_DEVICES:-4,7}" GLOO_SOCKET_IFNAME=lo
case "$CUDA_VISIBLE_DEVICES" in
    4,7) processes=2 ;;
    4) processes=1 ;;
    *) exit 2 ;;
esac
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
unset KEEP_ON_GPU MOTION_BATCH BUDGET MOTION_WAIT_FOR_PACK
scratch="$(mktemp -d /tmp/motion-full.XXXXXXXX)"
trap 'if [[ "$scratch" == /tmp/motion-full.* ]]; then rm -rf -- "$scratch"; fi' EXIT
# Extract only checked, complete archives. No generated code is executed.
(
    cd uploads
    shopt -s nullglob
    for path in full-????-????.tar.gz; do
        last="${path%.tar.gz}"
        last="${last##*-}"
        if (( 10#$last <= count )); then
            sha256sum -c "$path.sha256"
            tar --no-same-owner -xzf "$path" -C "$scratch"
        fi
    done
)
if [[ "${MOTION_STREAM:-0}" != 1 ]]; then
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
fi
launch=(torchrun --standalone --nnodes=1 --nproc-per-node="$processes")
case "$mode" in
    probe) "${launch[@]}" train_full.py "$scratch" "evidence/probe-$count" --probe "$count";;
    train) "${launch[@]}" train_full.py "$scratch" train;;
    eval) "${launch[@]}" eval_full.py "$scratch" train heldout;;
esac
echo "Finished $mode on $count complete videos."
