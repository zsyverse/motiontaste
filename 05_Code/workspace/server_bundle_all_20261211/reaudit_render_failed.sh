#!/bin/bash
# 把"验收时渲染程序崩溃"（quality_gate.json 的 reasons 以 render failed 开头）的工作区重新验收，然后重新导出。
# 用法：./reaudit_render_failed.sh <批次名> [等这个进程号结束后再开始] [并行数，默认 4]
cd "$(dirname "$0")" || exit 1
BATCH="video_pipeline/$1"; WAIT="$2"; N="${3:-4}"; PY="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
[ -n "$WAIT" ] && while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
"$PY" - "$BATCH" <<'PY' > /tmp/reaudit_$$.txt
import json, glob, sys, os
for g in glob.glob(sys.argv[1] + "/*/out/quality_gate.json"):
    d = json.load(open(g))
    if d.get("verdict") == "reject" and str((d.get("reasons") or [""])[0]).startswith("render failed"):
        print(os.path.abspath(os.path.dirname(os.path.dirname(g))))
PY
echo "to re-audit: $(wc -l < /tmp/reaudit_$$.txt)"
cd work/pipeline
xargs -P "$N" -I{} sh -c "echo \"\$(basename {}): \$($PY contract_tools.py audit {} | head -1)\"" < /tmp/reaudit_$$.txt
rm -f /tmp/reaudit_$$.txt
"$PY" contract_tools.py export "../../$BATCH" "../../$BATCH/samples.jsonl" | tail -3
