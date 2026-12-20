from pathlib import Path
import json,sys
sys.path[:0]=['../..','../../../eval']
from harness.context import resources
from run_eval import validity
tok,_=resources()
task=json.loads(Path('minimal/task.jsonl').read_text())
for group in ['A','minimal']:
 p=Path(group)/task['task_id'];a=list(map(json.loads,(p/'trace/calls.jsonl').read_text().splitlines()))
 r=[len(tok.encode((c.get('reply') or {}).get('reasoning_content') or '',add_special_tokens=False).ids) for c in a]
 print(group,r,sum(r),sum(c['prompt_tokens'] for c in a),sum(c['completion_tokens'] for c in a))
 if (p/'run_summary.json').exists():
  s=json.loads((p/'run_summary.json').read_text())
  print(s['stop'],s['final_verdict'],s['steps'],s['model_calls'],s['elapsed_s'],validity(task,p/'out/final.mp4' if (p/'out/final.mp4').exists() else None))
