#!/bin/bash
#SBATCH --partition=gpu_small,gpu
#SBATCH --constraint=a100_40|a100_80|h200_141
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --job-name=zsy_m200_eval
#SBATCH --output=eval-%j.log
set -eo pipefail
umask 077
cd $HOME/motiontaste/motion200_short_1218_222945
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 VLLM_USE_FLASHINFER_SAMPLER=0
unset PYTHONPATH
bash verify_archive.sh
archive=$HOME/motiontaste/motion200_cot_v3_1218/results/agent/adapter
short=$PWD/results/agent/adapter
test -s "$short/adapter_model.safetensors"
test -s results/agent/metrics.json
test "$(realpath "$archive")" != "$(realpath "$short")"
step_file=serving.step
hash_file=adapter_hashes.txt
if [[ "${MOTION_REPLICA:-0}" = 1 ]]; then
    step_file="serving-$SLURM_JOB_ID.step"
    hash_file="adapter_hashes-$SLURM_JOB_ID.txt"
fi
sha256sum "$archive/adapter_model.safetensors"  "$short/adapter_model.safetensors" > "$hash_file"
test "$(cut -d' ' -f1 "$hash_file" |sort -u|wc -l)" = 2
export VLLM_API_KEY=$(eval-env/bin/python -c 'import secrets; print(secrets.token_hex(32))')
port=$(eval-env/bin/python -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1])')
printf '%s %s %s\n' "$(hostname -s)" "$port" "$VLLM_API_KEY" > "endpoint-$SLURM_JOB_ID"
echo "$SLURM_JOB_ID.$SLURM_STEP_ID" > "$step_file"
trap 'rm -f "endpoint-$SLURM_JOB_ID" "$step_file"' EXIT
eval-env/bin/python serve_qwen35.py serve "$PWD/Qwen3.5-9B" --host "$(hostname -s)" --port "$port" --served-model-name qwen-base \
 --max-model-len 98304 --gpu-memory-utilization 0.90 --max-num-seqs 2 \
 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
 --limit-mm-per-prompt '{"image":5,"video":0}' --enable-lora --max-loras 2 --max-lora-rank 16 \
 --lora-modules qwen-archive="$archive" qwen-short="$short"
