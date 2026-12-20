#!/bin/bash
set -eu
cd "$(dirname "$0")"
host=motion-gpu
remote() {
 ssh -o ClearAllForwardings=yes -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$host" "$@"
}
while ! remote 'cd ~/motion200_1217 && test -s results/agent/metrics.json && test -s results/pipeline/metrics.json'; do sleep 180; done
mkdir -p results
rsync -az -e 'ssh -o ClearAllForwardings=yes' --exclude 'resume.pt' --exclude 'temp.pt' "$host:motion200_1217/results/" results/
scp -q -o ClearAllForwardings=yes serve.sh "$host:motion200_1217/"
while ! remote 'cd ~/motion200_1217 && (tmux has-session -t "=motion200-serving" 2>/dev/null || (test "$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits|awk -F, '\''$1<2 && $2>18500{n++}END{print n}'\'')" = 2 && tmux new-session -d -s motion200-serving "bash serve.sh > serve.log 2>&1"))'; do sleep 120; done
ssh -o ConnectTimeout=10 -o ServerAliveInterval=15 -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L 127.0.0.1:39488:127.0.0.1:31488 "$host" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..120}; do
 sleep 10
 kill -0 "$pid" || exit 1
 if curl -fs --noproxy '*' -m 5 127.0.0.1:39488/v1/models|grep -q qwen-agent; then
   python3 -u evaluate.py
   remote 'tmux send-keys -t motion200-serving:0.0 C-c'
   exit 0
 fi
done
exit 2
