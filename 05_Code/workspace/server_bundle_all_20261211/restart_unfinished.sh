#!/bin/bash
# 停掉某一批正在跑的 Codex（只动本用户、本目录的进程），把没做完的工作区清回初始状态，再用新代码接着跑。
# 用法：./restart_unfinished.sh <批次名> <任务 jsonl（相对本目录）> <并行数>
cd ~/motiontaste/server_bundle_all_20261211 || exit 1
BATCH="$1"; ME=$(id -u); B="video_pipeline/$BATCH"
pkill -u "$ME" -f "make_contract_batch.py $BATCH "
sleep 2
pkill -u "$ME" -f "codex exec .*server_bundle_all_20261211/video_pipeline/$BATCH/"
sleep 5
pkill -9 -u "$ME" -f "codex exec .*server_bundle_all_20261211/video_pipeline/$BATCH/"   # Codex 不响应普通终止信号，要强制结束
sleep 3
echo "left: runners $(pgrep -u "$ME" -fc "make_contract_batch.py $BATCH ") codex $(pgrep -u "$ME" -fc "codex exec .*video_pipeline/$BATCH/")"
n=0
for d in "$B"/*/; do
  if [ -f "$d/.claim" ] && [ ! -f "$d/trace/info.json" ]; then
    rm -rf "$d/.claim" "$d/codex.log" "$d/trace" "$d/video_plan.json" "$d/video_plan.normalized.json" "$d/out" "$d/src/Shared.tsx" "$d/src/theme.ts" "$d/src/Root.tsx" "$d/src/LayoutProbe.tsx"
    rm -f "$d"/src/Segment_*.tsx; mkdir -p "$d/out"; n=$((n+1))
  fi
done
echo "reset unfinished: $n; done: $(ls $B/*/trace/info.json 2>/dev/null | wc -l)"
./add_runners.sh "$BATCH" "$2" "$3"
