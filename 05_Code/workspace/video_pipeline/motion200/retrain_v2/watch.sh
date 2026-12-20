#!/bin/bash
set -eu
cd "$HOME/motion200_1217/retrain_v2"
if tmux has-session -t '=motionv2-probe' 2>/dev/null; then
 echo "$(date) waiting for 30k row test"
 while tmux has-session -t '=motionv2-probe' 2>/dev/null; do sleep 15; done
fi
grep 'MEM pp-v148-E012' probe.log || { echo 'Check peak memory'; exit 1; }
while ! nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '($1==0 || $1==1) && $2>11750 {n++} $1==3 && $2>16000 {n++} END{exit(n!=3)}'; do
 echo "$(date) waiting on 0 1 3"
 sleep 60
done
bash run.sh
