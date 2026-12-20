#!/bin/bash
# Start inside an interactive srun. SSH forwards only framed requests and replies.
set -e
mode="$1"
case "$mode" in
    teacher|base|lora) ;;
    *) exit 2 ;;
esac
source pipeline-src/motion1000/view1k/env.sh
export RENDER_CONCURRENCY=1
tasks="$MT_ROOT/work/closed/heldout.jsonl"
options=()
output="$MT_ROOT/work/closed/$mode-$SLURM_JOB_ID"
if [[ "$mode" = teacher ]];then
    [[ $# = 1 ]] || exit 2
    tasks="$MT_ROOT/work/closed/diagnostic.jsonl"
    options=(--replay "$MT_ROOT/data/videos")
elif (( $# > 1 )); then
    [[ $2 =~ ^[0-9]+$ ]] || exit 2
    options=(--extend "$MT_ROOT/work/closed/$mode-$2")
    output="$MT_ROOT/work/closed/extended-$mode-$SLURM_JOB_ID"
    if (( $# > 2 )); then
        [[ $# = 3 && $3 = --check-only ]] || exit 2
        options+=(--check-only)
    fi
fi
python3 -B -u -m motion1000.view1k.rollout "$tasks" "$output" "${options[@]}"
