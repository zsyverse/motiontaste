"""Export every ready-made target, including outliers; verify file coverage before training."""
import sys,os,json,re,hashlib,copy
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
os.chdir(here)
old=here.parent
sys.path[:0]=[str(old),str(old.parent)]
from pack import wrap,TOOLS
read=lambda p:json.loads(p.read_text())
def save(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
s=read(old/'split.json')
assert s['max_len']==13312
s['old_max_len']=s.pop('max_len')
s['max_len']=32768
assert set(s['train']).isdisjoint(s['val']) and len(s['train'])==177 and len(s['val'])==20
assert not set(x['task_id'] for x in map(json.loads,open(old/'eval_tasks.jsonl'))).intersection(s['train']+s['val'])
# All candidate answers already include the original compact history. Restore a
# successful write that had shared a turn with an unrelated, failed edit.
def independent_write(t):
    d=old/'videos'/t
    row=read(d/'trace/decisions/0005.json')
    ops=read(d/'trace/turns.json')[4]['ops']
    assert len(ops)==2 and ops[0]['result'].startswith('error:') and ops[1]['result'].startswith('Saved src/Segment_2.tsx')
    target=row['target']
    assert target['tool_calls'][1]['arguments']==ops[1]['args']
    target['tool_calls']=target['tool_calls'][1:]
    target['content']=''
    messages=row['messages']
    if messages[-1]['role']=='user' and len(messages)>2:messages.pop()
    assert not any(isinstance(m['content'],list) and any(x['type']=='image' for x in m['content']) for m in messages if m.get('content'))
    return wrap(messages,target,TOOLS,d,'write')
def paths(row):
    answer=row['answer']
    calls=re.findall(r'<function=(write|edit)>\s*<parameter=items>\s*(.*?)\s*</parameter>',answer,re.S)
    assert len(calls)==sum(x in ('write','edit') for x in row['kind'].split('+'))
    files=[]
    for fn,text in calls:
        items=json.loads(text)
        assert type(items) is list and items
        for x in items:
            keys=['path','content'] if fn=='write' else ['path','old','new']
            assert all(type(x[k]) is str for k in keys)
            if fn=='write':files.append(x['path'])
    return set(files)
data=here/'data';data.mkdir(exist_ok=True)
stats={}; coverage=[]; images=set()
for part in ('train','val'):
    packs={t:read(old/'pack'/(t+'.json')) for t in s[part]}
    for mode in ('agent','pipeline'):
        baseline=iter(map(json.loads,open(old/(mode+'_'+part+'.jsonl'))))
        dest=data/(mode+'_'+part+'.jsonl')
        rows=[]; full=0; oldfull=0; recovered=0
        for t,pack in packs.items():
            assert pack['verdict']=='accept'
            required={'video_plan.json','src/Shared.tsx'}|{f'src/Segment_{i+1}.tsx' for i in range(len(read(old/'videos'/t/'video_plan.normalized.json')['segments']))}
            original=pack[mode]
            candidates=[(r,False) for r in original]
            if mode=='agent' and t=='pp-v18-0068':
                candidates.insert(3,(independent_write(t),True))
                recovered+=1
            before=set();after=set();j=0
            for ix,(r,extra) in enumerate(candidates):
                assert r['task']==t and r['answer'].endswith('<|im_end|>\n')
                assert r['n']<=s['max_len'],(t,r['n'])
                if mode=='agent':files=paths(r)
                elif r['kind']=='plan':files={'video_plan.json'}
                elif r['kind']=='shared':files={'src/Shared.tsx'}
                else:
                    j+=1;files={f'src/Segment_{j}.tsx'}
                    assert r['answer'][:-len('<|im_end|>\n')].strip()==(old/'videos'/t/f'src/Segment_{j}.tsx').read_text().strip()
                after|=files
                kept=not extra and r['n']<=s['old_max_len']
                if kept:
                    assert r==next(baseline)
                    before|=files
                for img in r['images']:
                    assert (old/'pack/images'/img).is_file()
                    images.add(img)
                rows.append(dict(r,index=ix,legacy=kept,files=sorted(files),isolated=extra))
            assert required<=after,(t,required-after)
            full+=1
            oldfull+=int(required<=before)
            coverage.append(dict(part=part,task=t,mode=mode,original_missing=sorted(required-before),new_missing=sorted(required-after)))
        assert next(baseline,None) is None
        dest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        stats[dest.stem]=dict(tasks=len(packs),rows=len(rows),old_rows=sum(r['legacy'] for r in rows),old_full=oldfull,full=full,isolated=recovered,max_estimate=max(r['n'] for r in rows),over20k=sum(r['n']>20480 for r in rows),kinds=dict(Counter(r['kind'] for r in rows)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        print(dest.stem,stats[dest.stem],flush=True)
save(data/'stats.json',stats);save(data/'coverage.json',coverage)
save(data/'images.json',{i:hashlib.sha256((old/'pack/images'/i).read_bytes()).hexdigest() for i in sorted(images)})
save(data/'split.json',s)
