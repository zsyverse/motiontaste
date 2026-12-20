#!/bin/bash
#SBATCH --partition=gpu_small,gpu
#SBATCH --constraint=a100_40|a100_80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --gres=gpu:4
#SBATCH --time=22:00:00
#SBATCH --job-name=zsy_m200_short
#SBATCH --output=job-%j.log
set -eo pipefail
source env.sh
bash verify_archive.sh
test -s model.ok
export NCCL_DEBUG=WARN
nvidia-smi --query-gpu=name,memory.free --format=csv
if [[ "$1" = probe ]]; then
 cd pilot
 torchrun --standalone --nproc_per_node=1 train_v3.py --probe
 exit
fi
python - <<'PY'
from pathlib import Path
import json,hashlib
for f,h in json.load(open('data/images.json')).items():assert hashlib.sha256(Path('pack/images',f).read_bytes()).hexdigest()==h
PY
torchrun --standalone --nproc_per_node=4 train_v3.py --probe
torchrun --standalone --nproc_per_node=4 train_v3.py
