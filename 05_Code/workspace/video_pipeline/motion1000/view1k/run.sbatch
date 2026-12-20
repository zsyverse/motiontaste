#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_view1k
#SBATCH --output=logs/generate-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=23G
#SBATCH --time=00:45:00
set -e
source pipeline-src/motion1000/view1k/env.sh
export RENDER_CONCURRENCY=1
inbox="/tmp/zsy-motion-inbox-$SLURM_JOB_ID"
mkdir -m 700 "$inbox"
trap 'rm -f -- "$inbox/key"; rmdir -- "$inbox" || :; if [[ "$MT_TMP" == /tmp/zsy-motion."$SLURM_JOB_ID".* ]]; then rm -rf -- "$MT_TMP"; fi' EXIT
python3 -u -B -m motion1000.view1k.generate "$@"
