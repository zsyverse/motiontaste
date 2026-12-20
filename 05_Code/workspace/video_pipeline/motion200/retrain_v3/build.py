"""Restore the current teacher decision's reasoning without changing V2 history."""
import sys,json,hashlib,os
from pathlib import Path
from collections import defaultdict
here=Path(__file__).resolve().parent
base=here.parent
sys.path.insert(0,str(base.parent))
from harness.context import resources
tok,fmt=resources()
data=here/'data'
old=base/'retrain_v2/data'
def read(f):return json.loads(f.read_text())
def save(name,d):(data/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def length(s):return len(tok.encode(s,add_special_tokens=False).ids)
split=read(old/'split.json')
stats={};images={};exceptions=[]
for part in ['train','val']:
 name='agent_'+part
 grouped=defaultdict(list)
 for l in open(old/(name+'.jsonl')):
  r=json.loads(l);grouped[r['task']].append(r)
 assert list(grouped)==split[part]
 dest=data/(name+'.jsonl')
 rows=[];incomplete={}
 with dest.open('w') as out:
  for t,group in grouped.items():
   trace=base/'videos'/t/'trace'
   turns=read(trace/'turns.json')
   ix=[i for i,v in enumerate(turns,1) if not any(o.get('result','').startswith('error:') for o in v['ops'])]
   if t=='pp-v18-0068':ix.insert(3,5)
   files=set()
   for i,r in zip(ix,group,strict=True):
    target=read(trace/f'decisions/{i:04}.json')['target']
    thought=(target.get('reasoning_content') or '').strip()
    if r['isolated'] or not thought:
     exceptions.append(dict(task=t,part=part,step=i,index=r['index'],reason='mixed_failed_action' if r['isolated'] else 'empty_reasoning'))
     continue
    assert thought==turns[i-1]['text'].strip()
    assert not any(tag in thought for tag in ['<think>','</think>','<|im_start|>','<|im_end|>','<|image_pad|>'])
    assert r['prompt'].endswith('<think>\n\n</think>\n\n')
    prompt=r['prompt'][:-len('\n</think>\n\n')]
    answer=thought+'\n</think>\n\n'+r['answer']
    dummy=[{'role':'user','content':'q'}]
    prefix=fmt.render(messages=dummy,tools=[],add_generation_prompt=True,enable_thinking=True)
    full=fmt.render(messages=dummy+[target],tools=[],add_generation_prompt=False,enable_thinking=True)
    assert full==prefix+answer and prompt.endswith('<think>\n'),(t,i)
    assert prompt.count('<|image_pad|>')==len(r['images'])
    for im in r['images']:
     images[im]=hashlib.sha256((base/'pack/images'/im).read_bytes()).hexdigest()
    nr=length(thought);na=length(answer);n=length(prompt)+na+324*len(r['images'])
    files.update(r['files'])
    r.update(prompt=prompt,answer=answer,step=i,n=n,reasoning_tokens=nr,target_tokens=na)
    print(json.dumps(r,ensure_ascii=False),file=out)
    rows.append((n,nr,na))
   missing=set(f for r in group for f in r['files'])-files
   if missing:incomplete[t]=sorted(missing)
 ns,rs,ys=zip(*rows)
 stats[name]=dict(rows=len(rows),tasks=len(grouped),full=len(grouped)-len(incomplete),missing=incomplete,max_len=max(ns),max_target=max(ys),over32k=sum(n>32768 for n in ns),over48k=sum(n>49152 for n in ns),reasoning_tokens=sum(rs),target_tokens=sum(ys),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
 print(name,stats[name],flush=True)
split['max_len']=max(65536,max(s['max_len'] for s in stats.values()))
save('stats.json',stats);save('split.json',split);save('images.json',images);save('exceptions.json',exceptions)
