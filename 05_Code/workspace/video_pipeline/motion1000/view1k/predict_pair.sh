#!/bin/bash
# Run only after the 24/8 diagnostic finishes. Both processes must exit successfully.
set -euo pipefail
umask 077
scripts="$(cd "$(dirname "$0")" && pwd)"
: "${QWEN_BASE:?point QWEN_BASE at the local unquantized Qwen3.5-9B}"
: "${1:?pass the path to the inference-only diagnostic adapter}"
adapter="$(cd "$1" && pwd)"
out="${2:?pass the results directory}"
test -f data/verified.json
test -s "$adapter/adapter_model.safetensors"
mkdir -p "$out"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=4 python -B -u "$scripts/predict.py" "$out/base" >"$out/base.log" 2>&1 &
base=$!
CUDA_VISIBLE_DEVICES=7 python -B -u "$scripts/predict.py" --adapter "$adapter" "$out/lora" >"$out/lora.log" 2>&1 &
lora=$!
status=0
wait "$base" || status=1
wait "$lora" || status=1
for model in base lora; do
    tail -c 1500 "$out/$model.log" | tr '\r' '\n' | tail -4 | cut -c1-180
done
exit "$status"
