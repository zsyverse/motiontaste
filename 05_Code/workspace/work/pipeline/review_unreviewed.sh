#!/bin/zsh
# usage: review_unreviewed.sh [parallel jobs, default 8]
# Runs every job in agyq/rvu_queue.txt through cx_run.sh (skips finished ones; stops taking jobs once Codex reports its usage limit).
S=/Users/zhoushengyao/data/work/pipeline
cd /Users/zhoushengyao/data
xargs -P ${1:-8} -L 1 zsh $S/cx_run.sh < $S/agyq/rvu_queue.txt
echo "done: $(ls $S/agyq/rvu_p*.done 2>/dev/null | wc -l | tr -d ' ') of $(wc -l < $S/agyq/rvu_queue.txt | tr -d ' ') parts; blocked: $(ls $S/agyq/_blocked_codex 2>/dev/null | wc -l | tr -d ' ')"
