#!/bin/zsh
# One plan part through the whole loop on Codex sol: write -> review -> revise -> re-review -> second revise -> re-review.
# usage: pipe_part.sh <iteration> <short> <part>
# v2 (2026-12-02): a step that fails is never marked done. Client errors or two failed attempts stop this part
# (exit 1) and, for client errors, the whole queue (_blocked_codex), so a broken Codex cannot cascade through the steps.
S=/Users/zhoushengyao/data/work/pipeline
it=$1; sh=$2; part=$3; D=/Users/zhoushengyao/data/seed_sources/prompt_pool/iterations
key=${sh#v}$part
step() {  # step <job id> <output file> <1 if an empty result is legitimate>
  local jid=$1 out=$2 may_be_empty=$3 n=0
  while [ ! -f $S/agyq/$jid.done ]; do
    [ -f $S/agyq/_blocked_codex ] && exit 1
    if [ -d $S/agyq/$jid.lock ]; then sleep 30; continue; fi
    $S/cx_run.sh $jid $out
    [ -f $S/agyq/_blocked_codex ] && exit 1
    [ -f $S/agyq/$jid.done ] && break
    [ -d $S/agyq/$jid.lock ] && continue
    if grep -q "thread/start failed\|failed to load configuration\|stream disconnected\|failed to connect" <(tail -c 2000 $S/agyq/$jid.cxlog 2>/dev/null) && ! grep -q "^tokens used" $S/agyq/$jid.cxlog 2>/dev/null; then
      echo "$(date '+%m-%d %H:%M') $jid: codex client error" >> $S/pipe_errors.log
      n=$((n+1)); [ $n -ge 3 ] && { date +%s > $S/agyq/_blocked_codex; exit 1; }; sleep 120; continue
    fi
    # codex ran to the end but wrote no output file
    if [ "$may_be_empty" = 1 ] && grep -q "^tokens used" $S/agyq/$jid.cxlog 2>/dev/null; then touch $S/agyq/$jid.done; break; fi
    n=$((n+1)); [ $n -ge 2 ] && { echo "$(date '+%m-%d %H:%M') $jid: no output after 2 runs" >> $S/pipe_errors.log; exit 1; }
  done
}
step wr_${sh}_$part $D/$it/tasks_$part.jsonl 0
[ -s $D/$it/tasks_$part.jsonl ] || exit 0
step rv2_${sh}_$part $D/$it/review_g${part#q}.json 0
[ -s $D/$it/review_g${part#q}.json ] || exit 0
step rev2_${sh}_$part $D/v133_revise_new/tasks_$key.jsonl 1
[ -s $D/v133_revise_new/tasks_$key.jsonl ] || exit 0
step rr2_${sh}_$part $D/v133_revise_new/review_h$key.json 0
[ -s $D/v133_revise_new/review_h$key.json ] || exit 0
step rev3_${sh}_$part $D/v134_revise_new2/tasks_$key.jsonl 1
[ -s $D/v134_revise_new2/tasks_$key.jsonl ] || exit 0
step rr3_${sh}_$part $D/v134_revise_new2/review_h$key.json 0
exit 0
