#!/bin/bash
set -eu
cd "$HOME/motion200_1217"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
exec "$HOME/libero-delta/vllm-env/bin/vllm" serve "$HOME/models/Qwen3.5-9B" \
 --served-model-name qwen-base --host 127.0.0.1 --port 31488 --tensor-parallel-size 2 \
 --max-model-len 49152 --gpu-memory-utilization 0.65 --max-num-seqs 6 \
 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
 --limit-mm-per-prompt '{"image":4,"video":0}' --enable-lora --max-loras 2 --max-lora-rank 16 \
 --lora-modules qwen-agent="$PWD/results/agent/adapter" qwen-pipeline="$PWD/results/pipeline/adapter"
