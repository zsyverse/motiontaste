#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_steps
#SBATCH --output=logs/steps-%j.out
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=17G
set -e
trial="$1"
variant="$2"
source pipeline-src/motion1000/view1k/env.sh
export RENDER_CONCURRENCY=1
mkdir -p "$MT_ROOT/reports"
args=()
case "$variant" in
    teacher) ;;
    base|lora) args=(--predictions "$MT_ROOT/work/predictions/$variant") ;;
    *) exit 2 ;;
esac
python3 -u -B -m motion1000.view1k.score_actions "$trial" "$MT_ROOT/data" \
    "$MT_ROOT/reports/$variant-$SLURM_JOB_ID.json" "${args[@]}"
