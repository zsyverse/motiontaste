#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
adapter="$PWD/results/agent/adapter"
test -s "$adapter/adapter_model.safetensors" || { echo "未找到训练后的 V3 权重 $adapter" >&2; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CARDS:-0,1}" HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
exec "${VLLM_BIN:-$HOME/libero-delta/vllm-env/bin/vllm}" serve "$HOME/models/Qwen3.5-9B" \
 --served-model-name qwen-base --host 127.0.0.1 --port 31490 --tensor-parallel-size 2 \
 --max-model-len 98304 --gpu-memory-utilization "${ALLOCATION:-0.80}" --max-num-seqs "${SEQS:-2}" \
 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
 --limit-mm-per-prompt '{"image":5,"video":0}' --enable-lora --max-loras 1 --max-lora-rank 16 \
 --lora-modules qwen-agent-v3="$adapter"
