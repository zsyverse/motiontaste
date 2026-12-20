#!/bin/bash
set -eu
ssh -o ConnectTimeout=10 -o ServerAliveInterval=15 -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L 127.0.0.1:39489:127.0.0.1:31488 motion-gpu >tunnel.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..120}; do
 sleep 10
 kill -0 "$pid" || exit 1
 if curl -fs --noproxy '*' -m 5 127.0.0.1:39489/v1/models|grep -q qwen-base; then
   EVAL_URL=http://127.0.0.1:39489/v1 python3 -u evaluate.py base
   ssh -o ClearAllForwardings=yes motion-gpu 'tmux send-keys -t motion200-base:0.0 C-c'
   exit 0
 fi
done
exit 2
