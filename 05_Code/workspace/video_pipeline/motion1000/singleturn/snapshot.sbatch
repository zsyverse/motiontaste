#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=zsy_audit20
#SBATCH --output=logs/verify-%j.out
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
set -eo pipefail
umask 077
source pipeline-src/motion1000/view1k/env.sh
python3 -B -u -m motion1000.singleturn.agent_snapshot "$@"
