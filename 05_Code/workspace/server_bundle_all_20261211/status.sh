#!/bin/bash
# 看各批次进度：./status.sh [批次名（默认所有 batch_codex_astra_*）]
cd ~/motiontaste/server_bundle_all_20261211 || exit 1
date
for B in ${1:+video_pipeline/$1} $( [ -z "$1" ] && ls -d video_pipeline/batch_codex_astra_*/ ); do
$HOME/miniconda3/bin/python3 - "$B" <<'PY'
import json, glob, os, collections, time, sys
B = sys.argv[1].rstrip("/")
c, ex, tm = collections.Counter(), collections.Counter(), []
for f in glob.glob(B + "/*/trace/info.json"):
    w = os.path.dirname(os.path.dirname(f)); g = w + "/out/quality_gate.json"
    d = json.load(open(g)) if os.path.exists(g) else {"verdict": "unchecked"}
    v = d["verdict"]
    if v == "reject" and str((d.get("reasons") or [""])[0]).startswith("render failed"): v = "reject(render crash)"
    elif v == "reject" and d.get("reasons"): v = "reject(delivery)"
    c[v] += 1; tm.append(os.path.getmtime(f))
    for e in json.load(open(f)).get("exclusions") or []: ex[e] += 1
now = time.time(); total = len(glob.glob(B + "/*/contract.json")); cl = glob.glob(B + "/*/.claim")
stale = [os.path.basename(os.path.dirname(x)) for x in cl if not os.path.exists(os.path.dirname(x) + "/trace/info.json")
         and os.path.exists(os.path.dirname(x) + "/codex.log") and now - os.path.getmtime(os.path.dirname(x) + "/codex.log") > 1800]
print(f"{os.path.basename(B)}: done {len(tm)}/{total} claimed {len(cl)} {dict(c)} exclusions {dict(ex)}")
if cl and len(tm) < total:
    print("  done per 15 min (latest first):", [sum(now - 900 * (i + 1) < t <= now - 900 * i for t in tm) for i in range(8)], "| stale >30min:", len(stale), stale[:4])
PY
done
echo "codex $(pgrep -u $USER -fc 'codex exec') render $(pgrep -u $USER -fc render_final.mjs) curl-waiting $(pgrep -u $USER -fc 'curl -s --max-time')"
top -bn1 | sed -n 3p; uptime
top -bn1 -w 200 | tail -n +8 | awk '{u[$2]+=$9} END {for(k in u) if(u[k]>100) print "  " k, u[k]/100, "cores"}'
