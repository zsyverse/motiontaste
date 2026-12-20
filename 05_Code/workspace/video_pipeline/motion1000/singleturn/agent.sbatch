#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_sft20
#SBATCH --output=logs/generate-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=37G
#SBATCH --time=06:35:00
set -eo pipefail
umask 077
source pipeline-src/motion1000/view1k/env.sh
export RENDER_CONCURRENCY=1
inbox="/tmp/zsy-motion-inbox-$SLURM_JOB_ID"
mkdir -m 700 "$inbox"
trap 'rm -f -- "$inbox/key"; rmdir -- "$inbox" || :; if [[ "$MT_TMP" == /tmp/zsy-motion."$SLURM_JOB_ID".* ]]; then rm -rf -- "$MT_TMP"; fi' EXIT
python3 -u -B -m motion1000.singleturn.collect_agent "$@"
