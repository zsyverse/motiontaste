#!/bin/bash
set -eu
old=$HOME/motiontaste/motion200_cot_v3_1218
test -s "$old/results/agent/adapter/adapter_model.safetensors"
test -s "$old/results/agent/metrics.json"
test ! -e "$old/yield_to_short"
test "$(realpath "$old/results/agent")" != "$(realpath -m results/agent)"
python - "$old" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
m=json.loads((p/'results/agent/metrics.json').read_text())
s=json.loads((p/'data/stats.json').read_text())
assert m['method']=='bf16_lora' and m['steps']==359 and m['training_rows']==1075
assert m['supervision']['train']['cot_tokens']>0 and m['lora_nll']>0
assert s['agent_train']['sha256']!=json.loads(Path('data/stats.json').read_text())['agent_train']['sha256']
PY
