#!/bin/bash
set -euo pipefail
cd "$HOME/motion200_1217"
source env.sh
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
while true; do
 cards=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '($1==0 || $1==1 || $1==3) && $2>=19000 {print $1}' |paste -sd, -)
 if [[ "$cards" = "0,1,3" ]]; then break; fi
 echo "$(date) Waiting for GPUs 0,1,3. Available: $cards"
 sleep 120
done
export CUDA_VISIBLE_DEVICES=$cards
for mode in pipeline agent; do
 if [ -f "results/$mode/metrics.json" ]; then continue; fi
 echo "$(date) Starting $mode on $cards"
 torchrun --standalone --nproc_per_node=3 train.py "$mode" >> "$mode.log" 2>&1
done
echo "$(date) Training and holdout scoring finished"
