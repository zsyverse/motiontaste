#!/usr/bin/env bash
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
exec 9>job.lock
flock -n 9 || exit 0
trap 'echo "failed at line $LINENO" > state' ERR
echo verifying > state
cd "$HOME/motion200_1217"
source env.sh
cd "$here"
unset BUDGET
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
python - <<'PY'
import json,hashlib
from pathlib import Path
def check(p,h):assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
for name,meta in json.load(open('data/stats.json')).items():check('data/'+name+'.jsonl',meta['sha256'])
for name,h in json.load(open('data/images.json')).items():check('pack/images/'+name,h)
assert (Path.home()/'models/Qwen3.5-9B/config.json').exists()
PY
wait_cards(){
 echo waiting_for_gpus > state
 while true; do
   ready=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '($1==0 || $1==1 || $1==3) && $2>=19000 {print $1}' |paste -sd, -)
   if [[ "$ready" == "0,1,3" ]];then break;fi
   sleep 120
 done
 export CUDA_VISIBLE_DEVICES=0,1,3
}
if [[ ! -s results/agent/metrics.json ]]; then
 wait_cards
 echo probing > state
 torchrun --standalone --nproc_per_node=3 train_v3.py --probe
 echo training > state
 torchrun --standalone --nproc_per_node=3 train_v3.py
fi
echo trained > state
