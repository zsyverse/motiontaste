#!/bin/bash
# Connect only to the dedicated vLLM on this experiment's local-only port.
set -euo pipefail
cd "$(dirname "$0")"
host=motion-gpu
remote() {
 ssh -o ClearAllForwardings=yes -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$host" "$@"
}
remote 'cd ~/motion200_1217/retrain_v2 && test -s results/pipeline/metrics.json && test -s results/agent/metrics.json && tmux has-session -t =motionv2-serve'
ssh -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=5 -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L 127.0.0.1:39490:127.0.0.1:31489 "$host" 2>>tunnel.log &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
export EVAL_URL=http://127.0.0.1:39490/v1
for i in {1..180}; do
 kill -0 "$pid"
 if curl -fs --noproxy '*' -m 5 127.0.0.1:39490/v1/models|grep -q qwen-agent-v2; then
  python3 -u confirm_adapters.py
  python3 -u paired.py
  python3 -u summarize.py
  break
 fi
 if [ $((i%12)) -eq 0 ]; then
  remote 'tmux has-session -t =motionv2-serve'
  echo "$(date) Loading model"
 fi
 sleep 10
done
test -e benchmark_summary.json
python3 -c "import json;assert len(json.load(open('benchmark_summary.json'))['runs'])==48"
echo "$(date) Paired runs complete"
