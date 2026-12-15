#!/bin/zsh
# Revise + re-review of benchmark tasks. usage: bench_revise.sh [queue file, default agyq/brr_queue.txt] [parallel, default 7]
# Queue lines: <revise job> <revised tasks file> <re-review job> <re-review file>. Finished steps are skipped.
S=/Users/zhoushengyao/data/work/pipeline
if [ "$1" = part ]; then
  zsh $S/cx_run.sh $2 $3
  [ -f $S/agyq/$2.done ] && zsh $S/cx_run.sh $4 $5
  exit 0
fi
Q=${1:-$S/agyq/brr_queue.txt}
xargs -P ${2:-7} -L 1 zsh $S/bench_revise.sh part < $Q
for j in $(awk '{print $2; print $4}' $Q); do :; done
echo "done markers: $(awk '{print $1; print $3}' $Q | while read j; do [ -f $S/agyq/$j.done ] && echo $j; done | wc -l | tr -d ' ') of $(( $(wc -l < $Q) * 2 ))"
