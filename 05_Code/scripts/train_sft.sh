#!/usr/bin/env bash
# Run inside a single machine's GPU allocation. Keep paths relative to the caller.
set -euo pipefail
umask 077
PIPE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../workspace/video_pipeline" && pwd)"
export PYTHONPATH="${PIPE}:${PYTHONPATH:-}"
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid NPROC_PER_NODE" >&2; exit 2; }
for flag in "$@"; do
    if [[ "$flag" == --run ]]; then
        exec python -m torch.distributed.run --standalone --nproc-per-node="$NPROC_PER_NODE" \
            --module motion1000.training.sft "$@"
    fi
done
WORLD_SIZE="$NPROC_PER_NODE" exec python -m motion1000.training.sft "$@"
