#!/bin/bash
set -eo pipefail
cd $HOME/motiontaste/motion200_short_1218_222945
test -s model.ok
test -s data/agent_train.jsonl
test -s data/agent_val.jsonl
exec 8>reserved.lock
flock -n 8 || exit 1
trap 'echo failed > reserved.state' ERR
echo waiting_for_archive_completion > reserved.state
while tmux has-session -t =m200_archive_cot 2>/dev/null;do sleep 15;done
bash verify_archive.sh
echo checking > reserved.state
python - <<'PY'
from pathlib import Path
import json,hashlib
for f,h in json.load(open('data/images.json')).items():assert hashlib.sha256(Path('pack/images',f).read_bytes()).hexdigest()==h
PY
active(){
  squeue -h -u $USER -t RUNNING -o '%i %N %j' | grep -Fxq "$1 gpu-node motion-reservation"
}
choose_card(){
  for j in 8696425 8695722 8684353;do
    if active "$j";then echo "$j";return 0;fi
  done
  return 1
}
run_allocated(){
  if grep -qx 'warm starting' three.state && tmux has-session -t =m200_warm 2>/dev/null;then
    for rank in 0 1 2;do test -s "warm-$rank.json" || return 1;done
    sha256sum data/stats.json | cut -d" " -f1 > pack.ready.tmp || return 1
    mv pack.ready.tmp pack.ready || return 1
    while tmux has-session -t =m200_warm 2>/dev/null;do sleep 5;done
    grep -qx 'warm complete' three.state && test -s results/agent/metrics.json
  else
    active 8696425 && active 8695722 && active 8684353 && bash run_three.sh train
  fi
}
if [[ ! -s results/agent/metrics.json ]];then
  echo training > reserved.state
  if run_allocated; then
    echo 'three GPU run complete'
  else
    single=$(choose_card)
    echo single_gpu_training > reserved.state
    srun --jobid="$single" --overlap --immediate=45 -N1 -n1 -c4 --gres=gpu:A100_80:1 bash -c '
      set -e
      source $HOME/motiontaste/motion200_short_1218_222945/env.sh
      export KEEP_ON_GPU=1 MOTION_BATCH=3 MOTION_BACKEND=gloo GLOO_SOCKET_IFNAME=lo
      exec torchrun --standalone --nproc_per_node=1 train_v3.py
    ' >single.log 2>&1
  fi
fi
test -s results/agent/metrics.json
single=$(choose_card)
echo "$single" > reserved.evaljob
echo evaluating > reserved.state
srun --jobid="$single" --overlap --immediate=45 -N1 -n1 -c4 --gres=gpu:A100_80:1 bash eval_lovelace.sbatch >reserved-eval.log 2>&1
echo complete >reserved.state
