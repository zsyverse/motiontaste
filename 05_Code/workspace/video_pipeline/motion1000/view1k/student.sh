#!/bin/bash
# Single-model inference on an explicitly assigned physical GPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
case "$1" in
    base) export CUDA_VISIBLE_DEVICES=4 ;;
    lora) export CUDA_VISIBLE_DEVICES=7
        if [[ -f train/handoff.json ]]; then export CUDA_VISIBLE_DEVICES=4; fi ;;
    *) exit 2 ;;
esac
test -f train/complete.json
test -f heldout/paired.json
sha256sum -c --quiet files.sha256
export PATH="$HOME/motiontaste/serve/mc/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/../deps" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
if grep -q 'host_stream.py' train/config.json; then
    export MOTION_STREAM=1
    export PYTHONPATH="$PWD:$PWD/..:$PWD/../../deps:$PWD/../deps"
fi
export QWEN_BASE=/data/models/Qwen3.5-9B
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python -B -u generate_student.py "$1"
