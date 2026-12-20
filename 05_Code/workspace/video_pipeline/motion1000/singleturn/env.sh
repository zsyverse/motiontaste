#!/usr/bin/env bash
# Source from a private sibling of full500_stream on JS2.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PATH="$HOME/motiontaste/serve/mc/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/../full500_stream:$PWD/../deps" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
export QWEN_BASE=/data/models/Qwen3.5-9B
export CUDA_VISIBLE_DEVICES=4 GLOO_SOCKET_IFNAME=lo MOTION_STREAM=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
unset MOTION_DUAL_SOURCE KEEP_ON_GPU MOTION_PROBE_WRITE
