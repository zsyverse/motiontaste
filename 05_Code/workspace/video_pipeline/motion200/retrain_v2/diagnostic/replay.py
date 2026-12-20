"""Replay a specific failed write without touching primary evaluation projects."""
from pathlib import Path
import re,sys,os,json,time,collections
import requests
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]))
from harness.run import wire
from harness.three import TOOLS
os.environ['NO_PROXY']=os.environ['no_proxy']='127.0.0.1,localhost'
base=here.parent/'benchmark/agent/v2/pp-v40-0097/trace'
d=json.loads((base/'decisions/0002.json').read_text())
r=next(c for c in map(json.loads,open(base/'calls.jsonl')) if c['step']==d['step'])
assert r['completion_tokens']==d['reply_limit']==16384
def inspect(reply):
    f=reply['tool_calls'][0]['function'] if reply.get('tool_calls') else None
    body=json.loads(f['arguments'])['items'] if f else reply.get('content') or ''
    valid=bool(f and f['name']=='write' and isinstance(body,list) and body and all(type(x.get('content')) is str and x.get('path') for x in body))
    lines=('\n'.join(x['content'] for x in body) if valid else str(body).replace('\\n','\n')).splitlines()
    longest=collections.Counter(x.strip() for x in lines if len(x.strip())>18).most_common(1)
    return dict(tool_valid=valid,paths=[x['path'] for x in body] if valid else [],clamp_count=sum('export const clamp01 =' in l for l in lines),most_repeated=longest)
payload=dict(model='qwen-agent-v2',messages=wire(d['messages'],base),tools=[{'type':'function','function':t} for t in TOOLS],temperature=.4,max_tokens=d['reply_limit'],chat_template_kwargs={'enable_thinking':False},top_p=.95)
variant=sys.argv[1]
if variant=='rep110':payload['repetition_penalty']=1.10
elif variant=='temp075':payload['temperature']=.75
elif variant=='rep105hot':payload.update(temperature=.75,repetition_penalty=1.05)
else:raise ValueError(variant)
f=here/(variant+'.json')
if not f.exists():
    start=time.time()
    res=requests.post('http://127.0.0.1:39490/v1/chat/completions',json=payload,timeout=3600)
    res.raise_for_status()
    out=res.json()
    f.write_text(json.dumps(dict(out=out,elapsed=time.time()-start,variant=variant),ensure_ascii=False))
out=json.loads(f.read_text())['out']
assert out['usage']['prompt_tokens']==r['prompt_tokens']
m=out['choices'][0]['message']
stats=dict(original=dict(**inspect(r['reply']),tokens=r['completion_tokens']),test=dict(**inspect(m),tokens=out['usage']['completion_tokens']))
print(json.dumps(stats,ensure_ascii=False))
(here/(variant+'_stats.json')).write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
if stats['test']['tool_valid']:
    for it in json.loads(m['tool_calls'][0]['function']['arguments'])['items']:
        if it['path'] in ('src/Shared.tsx','src/Segment_1.tsx'):
            (here/(variant+'_'+Path(it['path']).name)).write_text(it['content'])
