#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/rl/qwen35_9b_grpo.yaml}"
MODEL_PATH="${MODEL_PATH:-outputs/sft_qwen35_9b_merged}"
N_GPUS="${N_GPUS:-8}"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config not found: $CONFIG_PATH" >&2
  exit 1
fi

CONFIG_DIR="$(cd "$(dirname "$CONFIG_PATH")" && pwd)"
CONFIG_NAME="$(basename "$CONFIG_PATH" .yaml)"

echo "[MotionTaste RL] Launching verl GRPO with N_GPUS=${N_GPUS}, model=${MODEL_PATH}, config=${CONFIG_PATH}"

PYTHONPATH="src:${PYTHONPATH:-}" \
python3 -m verl.trainer.main_ppo \
  --config-path "${CONFIG_DIR}" \
  --config-name "${CONFIG_NAME}" \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  trainer.n_gpus_per_node="${N_GPUS}" \
  "${@:2}"
