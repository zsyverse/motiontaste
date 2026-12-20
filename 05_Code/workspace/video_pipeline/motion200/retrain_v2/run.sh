#!/bin/bash
set -eu
source "$HOME/motion200_1217/retrain_v2/env.sh"
export CUDA_VISIBLE_DEVICES=0,1,3 BUDGET=10.25,10.25,14.25
export V1_RESULTS=../results
python preflight.py
for mode in agent pipeline; do
 if [[ -s results/$mode/metrics.json ]];then continue;fi
 echo "$(date) Launching $mode"
 torchrun --standalone --nproc_per_node=3 train_v2.py "$mode" >> "$mode.log" 2>&1
done
echo "$(date) Done"
