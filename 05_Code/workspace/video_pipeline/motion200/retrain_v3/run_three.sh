#!/bin/bash
set -eo pipefail
cd $HOME/motiontaste/motion200_short_1218_222945
ids=(8696425 8695722 8684353)
mode=$1
exec 9>three.lock
flock -n 9 || exit 1
export MASTER_PORT=$(python -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
echo "$mode starting" > three.state
trap 'echo "$mode failed" > three.state' ERR
pids=()
for r in 0 1 2; do
  srun --jobid=${ids[r]} --overlap --immediate=45 -N1 -n1 -c4 --gres=gpu:A100_80:1 bash -c '
   set -e
   source $HOME/motiontaste/motion200_short_1218_222945/env.sh
   export MASTER_ADDR=127.0.0.1 MASTER_PORT=$3 LOCAL_RANK=0 RANK=$1 WORLD_SIZE=3 KEEP_ON_GPU=1
   export MOTION_BACKEND=gloo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN NCCL_SOCKET_IFNAME=lo
   echo "$SLURM_JOB_ID $RANK $CUDA_VISIBLE_DEVICES"
   nvidia-smi --query-gpu=uuid,memory.used --format=csv
   if [[ $2 == probe ]];then cd pilot;exec python -u train_v3.py --probe;fi
   if [[ $2 == warm ]];then export MOTION_WAIT_FOR_PACK=1;fi
   exec python -u train_v3.py
  ' _ "$r" "$mode" "$MASTER_PORT" > "$mode-$r.log" 2>&1 &
  pids+=($!)
done
failed=0
for p in "${pids[@]}";do wait "$p" || failed=1;done
test "$failed" = 0
echo "$mode complete" > three.state
