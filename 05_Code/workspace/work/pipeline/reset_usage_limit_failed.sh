#!/bin/bash
# Codex 用量额度用完时失败的任务（codex.log 里有 "hit your usage limit" 且没通过验收），清回初始状态，等额度恢复后重跑。
# 用法：./reset_usage_limit_failed.sh <批次名>
cd ~/motiontaste/server_bundle_all_20261211 || exit 1
B="video_pipeline/$1"; n=0; kept=0
for t in $(cat "$B/usage_limit_failed.txt"); do
  d="$B/$t"
  if grep -q '"verdict": "accept"' "$d/out/quality_gate.json" 2>/dev/null; then kept=$((kept+1)); continue; fi
  rm -rf "$d/.claim" "$d/codex.log" "$d/trace" "$d/video_plan.json" "$d/video_plan.normalized.json" "$d/out" "$d/src/Shared.tsx" "$d/src/theme.ts" "$d/src/Root.tsx" "$d/src/LayoutProbe.tsx"
  rm -f "$d"/src/Segment_*.tsx; mkdir -p "$d/out"; n=$((n+1))
done
echo "$1 reset: $n; kept (accepted): $kept; done now: $(ls $B/*/trace/info.json 2>/dev/null | wc -l)"
