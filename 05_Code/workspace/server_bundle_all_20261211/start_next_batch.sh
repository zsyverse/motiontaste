#!/bin/bash
# 排队跑下一批：./start_next_batch.sh <等这个进程号结束> <批次名> <任务 jsonl（相对本目录）> [并行数，默认 40]
# 跑完自动补验（渲染崩溃造成的误判）并重新导出。日志在 <批次名>.out
cd ~/motiontaste/server_bundle_all_20261211 || exit 1
export WAIT_PID="$1" BATCH="$2" TASKS="$3" N="${4:-40}" PYTHON=$HOME/miniconda3/bin/python3 RENDER_PARALLEL=12 RENDER_CONCURRENCY=8
nohup setsid bash -c '
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
./run_batch.sh "$BATCH" "$TASKS" "$N"
./reaudit_render_failed.sh "$BATCH" "" 4
' > "$BATCH.out" 2>&1 < /dev/null &
echo "started $!"
