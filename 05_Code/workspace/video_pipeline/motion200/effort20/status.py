from pathlib import Path
import json,collections
for g in 'ABC':
 s=[json.loads(p.read_text()) for p in Path(g).glob('*/run_summary.json')]
 calls=[json.loads(l) for p in Path(g).glob('*/trace/calls.jsonl') for l in p.read_text().splitlines() if l.endswith('}')]
 print(g,'done',len(s),'ok',sum(x['accepted'] for x in s),'rendered',len(list(Path(g).glob('*/out/final.mp4'))),'calls',len(calls),'output',sum(c['completion_tokens'] for c in calls),'format errors',sum('format_error' in c for c in calls),collections.Counter(x['stop'][:32] for x in s))
