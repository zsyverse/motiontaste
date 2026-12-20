#!/bin/bash
set -e
while [ "$(find motion200/videos -mindepth 2 -maxdepth 2 -name run_summary.json | wc -l)" -lt 11 ] && kill -0 84660 2>/dev/null; do
  state=$(ps -p 84660 -o stat= || true)
  [[ "$state" = *Z* ]] && break
  sleep 30
done
if test ! -e motion200/batch_015.jsonl && ps -p 84657 -o command= | grep -q 'motion200/generate.py$'; then
 while ps -p 84660 -o stat= | grep -Eq '^[^Z]*$'; do sleep 20; done
 kill -TERM 84657
 kill -CONT 84657 || true
fi
test ! -e motion200/batch_015.jsonl
echo $$ >motion200/continuous.pid
exec caffeinate -i python3 -u motion200/continuous.py
