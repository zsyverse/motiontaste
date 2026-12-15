#!/bin/zsh
# 等 MiniMax 放宽规划那一批跑完，再逐条用 MiniMax Code（MiniMax-M4）自由写；单条超过 250 万 token 就停掉后面的。
B=/Users/zhoushengyao/data/video_pipeline/batch_mcode_cmp_20261210
while kill -0 93998 2>/dev/null; do sleep 30; done  # 93998 = batch_loose_planner_20261210 的 batch_run 进程
for t in hashtable_30s pp-v140-0012 pp-v92c-0260r; do
  start=$(date +%s)
  mcode exec --cwd $B/$t --model minimax_api/MiniMax-M4 --output-format json --max-steps 120 --timeout 60m     "Read TASK.md in this directory and do the task it describes." > $B/$t/mcode_result.json 2> $B/$t/mcode_stderr.log
  tok=$(python3 -c "import json;print(json.load(open('$B/$t/mcode_result.json'))['usage']['totalTokens'])" 2>/dev/null || echo 0)
  echo "$t done in $(( $(date +%s)-start ))s, tokens=$tok, mp4=$( [ -f $B/$t/out/final.mp4 ] && echo yes || echo no )"
  [ "$tok" -gt 2500000 ] && { echo "over budget, stopping"; break; }
done
