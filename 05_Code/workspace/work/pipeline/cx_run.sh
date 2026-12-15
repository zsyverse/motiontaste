#!/bin/zsh
# usage: cx_run.sh <job id> <expected output file>   (prompt in agyq/<job id>.txt; shares .lock/.done with the agy runners)
# Codex with the sol model (user 2026-12-01: use sol, not the strongest model). Stops taking jobs once the usage limit is hit.
S=/Users/zhoushengyao/data/work/pipeline
J=$1; OUT=$2
[ -f $S/agyq/$J.done ] && exit 0
[ -f $S/agyq/_blocked_codex ] && exit 0
mkdir $S/agyq/$J.lock 2>/dev/null || exit 0
echo "$(date '+%H:%M') codex gpt-6.2-sol" >> $S/agyq/$J.model
command codex exec --skip-git-repo-check -s workspace-write -c sandbox_workspace_write.network_access=true -m gpt-6.2-sol -c model_reasoning_effort='"high"' -c mcp_servers.node_repl.enabled=false --disable plugins -C /Users/zhoushengyao/data - < $S/agyq/$J.txt > $S/agyq/$J.cxlog 2>&1
rmdir $S/agyq/$J.lock 2>/dev/null
# v6 (2026-12-03): --disable plugins, because the bundled computer-use plugin (tool cua_repl) let a writer take screenshots and open apps to read files.
# (v2: only the explicit usage-limit message blocks the queue)
if tail -c 3000 $S/agyq/$J.cxlog | grep -qi "hit your usage limit"; then date +%s > $S/agyq/_blocked_codex; exit 1; fi
# v4: done only when codex itself finished normally (its log has a "tokens used" line; the final message is repeated after it); a client error with a
# partial output file from an earlier attempt must not count as done.
if [ -s "$OUT" ] && grep -q "^tokens used" $S/agyq/$J.cxlog; then touch $S/agyq/$J.done; fi
exit 0
