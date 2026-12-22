#!/usr/bin/env bash
# Stage 4: GRPO with verl on the four-tool environment.
#
# Written against verl main at 1e6d6885 (2026-12-21, version 0.11.0.dev), after its
# examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh. This script has not been run on a GPU.
# Run it inside the Python environment that has verl, with node and ffmpeg on PATH.
#
#   EXPERIMENT_NAME=<name> MODEL_PATH=<stage-3 checkpoint> TRAIN_FILE=<parquet from training.tasks rl> \
#   OUT=<run directory> JUDGE=<judge> bash motion1000/rl/run_grpo.sh [--run]
set -euo pipefail
umask 077
[[ $# -eq 0 || ( $# -eq 1 && $1 == --run ) ]] || { echo "Usage: run_grpo.sh [--run]" >&2; exit 2; }

PIPELINE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

: "${EXPERIMENT_NAME:?name this run by the experiment naming rule}"
: "${MODEL_PATH:?full weights after correction SFT, with the processor files}"
: "${TRAIN_FILE:?parquet written by motion1000.training.tasks rl}"
: "${OUT:?run directory: rollouts, checkpoints and logs go here}"

: "${JUDGE:?set an explicit reward judge, different from the evaluation judge}"
PROBE=${PROBE:-0}
RESUME=${RESUME:-0}
export PROBE RESUME MODEL_PATH TRAIN_FILE OUT JUDGE
export CODEX_EFFORT=${CODEX_EFFORT:-low}
GROUP=${GROUP:-4}                # rollouts per brief
OPPONENTS=${OPPONENTS-2}         # comparisons per movie; OPPONENTS= compares all pairs
BRIEFS=${BRIEFS:-8}              # briefs per step; one policy update per step
N_GPUS=${N_GPUS:-8}
GEN_TP=${GEN_TP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}
SAVE_FREQ=${SAVE_FREQ:-10}
LOGGER=${LOGGER:-console}

export PYTHONPATH="${PIPELINE}:${PYTHONPATH:-}"
export MOTION_RL_OUT="${OUT}/rollouts"
export MOTION_RL_JUDGE="${JUDGE}"
export MOTION_RL_OPPONENTS="${OPPONENTS}"
export MOTION_RL_WORKERS="${WORKERS:-8}"            # rollouts rendering at once
export MOTION_RL_JUDGE_JOBS="${JUDGE_JOBS:-8}"      # groups judged at once

export GROUP OPPONENTS BRIEFS N_GPUS GEN_TP

DATA=(
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TRAIN_FILE}"                  # required by verl; validation is off below
    data.train_batch_size="${BRIEFS}"
    data.max_prompt_length=4096                     # the longest opening prompt is 2,113 tokens
    data.max_response_length=45056                  # prompt + response = 49,152, the evaluation context
    data.filter_overlong_prompts=True
    data.truncation=error
    data.return_raw_chat=True
    data.shuffle=True
    data.seed=1217
    +data.apply_chat_template_kwargs.enable_thinking=True
)

# Advantage = reward - group mean, not divided by the group's standard deviation. Dividing
# would blow judge noise in an all-delivered group up to the size of delivered vs. not.
ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.norm_adv_by_std_in_grpo=False
    algorithm.use_kl_in_reward=False
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.lora_rank=0
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

# Optimizer settings are those of the earlier verl config in 05_Code. None is tuned.
ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.optim.lr="${LR:-1e-6}"
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.ppo_mini_batch_size="${BRIEFS}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.clip_ratio_low=0.2
    actor_rollout_ref.actor.clip_ratio_high=0.28
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.freeze_vision_tower=False        # full fine-tuning, as in the SFT stages
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
)

REF=(
    actor_rollout_ref.ref.strategy=fsdp2
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.use_torch_compile=False
)

# Sampling uses the temperature alone, so the sampled distribution is the trained policy.
ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.n="${GROUP}"
    actor_rollout_ref.rollout.temperature="${TEMPERATURE:-1.0}"
    actor_rollout_ref.rollout.top_p=1
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.max_model_len=49152
    +actor_rollout_ref.rollout.limit_images=64
    actor_rollout_ref.rollout.tensor_model_parallel_size="${GEN_TP}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.agent.num_workers=1
    actor_rollout_ref.rollout.agent.default_agent_loop=four_tool_agent
    actor_rollout_ref.rollout.agent.agent_loop_config_path="${PIPELINE}/motion1000/rl/agent_loop.yaml"
)

# One reward worker: the rollouts of a brief are judged together in one process.
REWARD=(
    reward.num_workers=1
    reward.reward_manager.source=importlib
    reward.reward_manager.name=GroupRewardManager
    reward.reward_manager.module.path=pkg://motion1000.rl.reward_manager
)

TRAINER=(
    trainer.project_name=motiontaste-rl
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.default_local_dir="${OUT}/checkpoints"
    trainer.n_gpus_per_node="${N_GPUS}"
    trainer.nnodes=1
    trainer.total_epochs="${EPOCHS:-1}"
    trainer.save_freq="${SAVE_FREQ}"
    trainer.resume_mode=auto
    trainer.test_freq=-1
    trainer.val_before_train=False
    trainer.critic_warmup=0
    trainer.balance_batch=False
    trainer.logger="['${LOGGER}']"
)

if [[ "$PROBE" == 1 ]]; then
    TRAINER+=(trainer.total_training_steps=2)
fi
OPTS=(
    "${DATA[@]}" "${ALGORITHM[@]}" "${MODEL[@]}" "${ACTOR[@]}" "${REF[@]}"
    "${ROLLOUT[@]}" "${REWARD[@]}" "${TRAINER[@]}"
)
python3 -m motion1000.training.grpo "$@" -- "${OPTS[@]}"
if [[ $# -eq 0 ]]; then
    echo "Checked the GRPO plan. Pass --run to start training and enable the reward judge."
    exit 0
fi
python3 -m verl.trainer.main_ppo "${OPTS[@]}" 2>&1 | tee -a "${OUT}/train.log"
