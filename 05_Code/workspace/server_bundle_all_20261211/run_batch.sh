#!/bin/sh
# 跑一批：./run_batch.sh <批次名> <任务 jsonl> [并行数，默认 6]
# 环境变量：CODEX_MODEL（默认 gpt-6.3-astra）、RENDER_PORT（默认 8766；同时跑多批时每批用不同端口）、
#           PYTHON（默认 python3；要装了 pillow、requests，Python ≥ 3.10）
#           RENDER_PARALLEL（同时渲染几条，默认 1）、RENDER_CONCURRENCY（每次成片渲染开几个标签页，默认核数的一半）
# 中途断了重新运行同一条命令即可，已完成的任务自动跳过。跑完自动导出。
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
BATCH="$1"; TASKS="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; N="${3:-6}"
PY="${PYTHON:-python3}"
export RENDER_PORT="${RENDER_PORT:-8766}" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$ROOT/video_pipeline/$BATCH"
cd "$ROOT/work/pipeline"
"$PY" codex_render_server.py "$ROOT/video_pipeline/$BATCH" > "$ROOT/video_pipeline/$BATCH.render.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
sleep 2
"$PY" make_contract_batch.py "$BATCH" "$TASKS" --run "$N" 2>&1 | tee -a "$ROOT/video_pipeline/$BATCH.log"
"$PY" contract_tools.py export "$ROOT/video_pipeline/$BATCH" "$ROOT/video_pipeline/$BATCH/samples.jsonl" | tail -3
