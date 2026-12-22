#!/usr/bin/env bash
set -euo pipefail
PIPE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../workspace/video_pipeline" && pwd)"
exec bash "$PIPE/motion1000/rl/run_grpo.sh" "$@"
