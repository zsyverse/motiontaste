"""Precommit the paired benchmark before running any v2 generation."""
from pathlib import Path
import json,hashlib,os
os.chdir(Path(__file__).parent)
keys=['pp-v18-0249','pp-v50-0039','pp-v24-0095','pp-v151-H238']
tasks=list(map(json.loads,open('../eval_tasks.jsonl')))
pool={t['task_id']:t for t in map(json.loads,open('../../../dataset/benchmark/benchmark_lite_100.jsonl'))}
all_tasks=tasks+[pool[k] for k in keys]
assert all(t['mode']=='T2V' and not t['assets'] and t['canvas']['fps']==30 and t['canvas']['durationInFrames']%30==0 for t in all_tasks)
teachers=list(map(json.loads,open('../tasks_200.jsonl')))
assert len({r['task_id'] for r in all_tasks+teachers})==208
canon=lambda s:''.join(s.lower().split())
assert not set(canon(t['prompt']) for t in all_tasks).intersection(canon(t['prompt']) for t in teachers)
p=Path('eval_tasks.jsonl')
data=''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in all_tasks)
if p.exists():assert p.read_text()==data
p.write_text(data)
print(hashlib.sha256(p.read_bytes()).hexdigest(),[t['task_id'] for t in all_tasks])
