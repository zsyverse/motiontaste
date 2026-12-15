#!/bin/bash
# 用法：./start_sft1k_20261212.sh [上一批补验脚本的进程号]
# 等上一批的补验脚本结束后，接着跑第二批 batch_codex_astra_sft1k_20261212（1000 条，40 路），跑完再补验一次
cd ~/motiontaste/server_bundle_all_20261211 || exit 1
export WAIT_PID="${1:-0}" PYTHON=$HOME/miniconda3/bin/python3 RENDER_PARALLEL=12 RENDER_CONCURRENCY=8
nohup setsid bash -c '
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
./run_batch.sh batch_codex_astra_sft1k_20261212 work/pipeline/tasks_codex_astra_sft1k_20261212.jsonl 40
./reaudit_render_failed.sh batch_codex_astra_sft1k_20261212 "" 4
' > run_sft1k.out 2>&1 < /dev/null &
echo started
