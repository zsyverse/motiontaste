#!/usr/bin/env bash
# One explicit action per invocation. All checkpoints have distinct directories.
set -euo pipefail
source "$(dirname "$0")/env.sh"
phase="${1:?verify, fit or score}"
mode="${2:?mixed, code or direct}"
case "$mode" in
  mixed|code) pack=pack ;;
  direct) pack=direct-pack ;;
  *) exit 2 ;;
esac
( cd ../full500_stream; sha256sum --quiet -c ../singleturn_20261220/pack/runtime.sha256 )
if [[ "$phase" = verify ]]; then
  export CUDA_VISIBLE_DEVICES=""
  exec python -Bu single_data.py "$pack" pack/cohorts.json
fi
test -s "$pack/verified.json"
mkdir -p "$mode"
exec 9>.gpu4.lock
flock -n 9 || { echo 'One single-turn job already in progress.' >&2; exit 1; }
launch=(torchrun --standalone --nnodes=1 --nproc-per-node=1)
case "$phase" in
  fit) test ! -f "$mode/train/complete.json"; exec "${launch[@]}" fit.py "$mode" "$pack" "$mode" ;;
  score) test -f "$mode/train/complete.json"; exec "${launch[@]}" single_score.py "$mode" ;;
  *) exit 2 ;;
esac
