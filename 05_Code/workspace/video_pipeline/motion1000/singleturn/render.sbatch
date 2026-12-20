#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_single
#SBATCH --output=logs/frames-%j.out
#SBATCH --time=01:55:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
set -eo pipefail
batch="$1"
workers="${2:-3}"
[[ "$batch" =~ ^[a-z0-9_-]+$ ]] || exit 2
source pipeline-src/motion1000/view1k/env.sh
export RENDER_CONCURRENCY=1
exec 9>"$MT_ROOT/logs/$batch.lock"
flock -n 9 || exit 1
python3 -u -B -m motion1000.singleturn.render_batch "$MT_ROOT/attempts/$batch.json" "$MT_ROOT/results/$batch" --workers "$workers"
