#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/sft/qwen35_9b_lora.yaml}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config not found: $CONFIG_PATH" >&2
  exit 1
fi

echo "[MotionTaste SFT] Launching ms-swift with NPROC_PER_NODE=${NPROC_PER_NODE}, config=${CONFIG_PATH}"

NPROC_PER_NODE="${NPROC_PER_NODE}" \
MAX_PIXELS="${MAX_PIXELS:-1003520}" \
swift sft --config "${CONFIG_PATH}" "${@:2}"
