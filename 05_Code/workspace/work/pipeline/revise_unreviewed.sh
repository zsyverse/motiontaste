#!/bin/zsh
# Revise + re-review of the "revise" tasks from the unreviewed-task review. usage: revise_unreviewed.sh [parallel jobs, default 8]
# Finished steps are skipped (agyq/<job>.done), so rerunning resumes. Stops taking jobs at the Codex usage limit.
S=/Users/zhoushengyao/data/work/pipeline
if [ "$1" = part ]; then
  n=$2; out=$3; rr=$4
  zsh $S/cx_run.sh rvr_p$n $out
  [ -f $S/agyq/rvr_p$n.done ] && zsh $S/cx_run.sh rvh_p$n $rr
  exit 0
fi
xargs -P ${1:-8} -L 1 zsh $S/revise_unreviewed.sh part < $S/agyq/rvr_queue.txt
echo "revised: $(ls $S/agyq/rvr_p*.done 2>/dev/null | wc -l | tr -d ' '), re-reviewed: $(ls $S/agyq/rvh_p*.done 2>/dev/null | wc -l | tr -d ' ') of $(wc -l < $S/agyq/rvr_queue.txt | tr -d ' ') parts; blocked: $(ls $S/agyq/_blocked_codex 2>/dev/null | wc -l | tr -d ' ')"
