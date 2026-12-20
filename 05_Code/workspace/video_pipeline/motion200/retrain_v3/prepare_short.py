"""Use only fresh, accepted, three-tool snapshots. Never splice or truncate targets."""
import sys,json,hashlib,os
from pathlib import Path
from collections import Counter
from PIL import Image
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from harness import context,three,run
from harness.export_steps import decisions,qwen_pair
root=here.parent
def read(p):return json.loads(p.read_text())
def save(p,obj):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tokens(s):return len(context.resources()[0].encode(s,add_special_tokens=False).ids)
def convert(d,s,images,skip):
    trace=d/'trace'
    assert s['settings']['thinking'] and s['settings']['reasoning_effort']=='low' and s['settings']['reasoning_style']=='short'
    tools=read(trace/'agent.json')['tools']
    turns=read(trace/'turns.json')
    assert len(turns)==s['steps']
    for row in decisions(d,s):
        i=row['step']
        assert row['messages'][0]['content']==three.SYSTEM+run.SHORT_REASONING
        target=row['target']
        thought=target.get('reasoning_content') or ''
        ops=turns[i-1]['ops']
        reason=None
        if not thought.strip():reason='empty_thinking'
        elif not ops or any(o.get('result','').lower().startswith('error:') or o.get('loop') for o in ops):reason='failed_action'
        elif any(tag in thought for tag in ('<think>','</think>','<|im_end|>','<|im_start|>')):reason='bad_tag'
        if reason:
            skip.append([d.name,i,reason]);continue
        try:
            pair=qwen_pair(row,tools,True)
        except ValueError as e:
            skip.append([d.name,i,'template',str(e)])
            continue
        answer=pair['answer']
        if not pair['prompt'].endswith('<think>\n') or '<tool_call>' not in answer.partition('\n</think>\n\n')[2]:
            skip.append([d.name,i,'missing_call']);continue
        enc=context.resources()[0]
        ids=enc.encode(answer,add_special_tokens=False).ids
        end,call=[enc.token_to_id(t) for t in ['</think>','<tool_call>']]
        if ids.count(end)!=1 or call not in ids or not 0<ids.index(end)<ids.index(call)<len(ids)-1:
            skip.append([d.name,i,'invalid_cot_boundary']);continue
        nt=len(ids)
        n=tokens(pair['prompt'])+nt+400*len(pair['images'])
        if n>65536:
            skip.append([d.name,i,'length',n]);continue
        refs=[]
        for name in pair['images']:
            src=context.image_path(trace,name)
            dest=images/(sha(src)+'.jpg')
            if not dest.exists():
                with Image.open(src) as im:
                    im.thumbnail((576,576))
                    im.convert('RGB').save(dest,quality=92)
            refs.append(dest.name)
        pair['images']=refs
        files=[item['path'] for c in target['tool_calls'] for item in c['arguments'].get('items',[]) if 'path' in item]
        kind=pair['kind']
        stage=('finish' if kind=='finish' else 'repair' if 'write' not in kind else
               'plan_only' if set(files)=={'video_plan.json'} else
               'plan_with_code' if 'video_plan.json' in files else
               'segment' if any('Segment_' in f for f in files) else 'shared')
        yield dict(**pair,stage=stage,task=d.name,index=i,step=i,legacy=False,files=files,n=n,target_tokens=nt,reasoning_tokens=tokens(thought))
def build(out,partial=False):
    tasks=[json.loads(l)['task_id'] for l in (root/'tasks_200.jsonl').read_text().splitlines()]
    hold=set(read(here/'holdout.json'))
    assert len(set(tasks))==200 and len(hold)==20 and hold<set(tasks)
    assert not set(tasks)&{json.loads(l)['task_id'] for l in (root/'eval_tasks.jsonl').read_text().splitlines()}
    data=out/'data';images=out/'pack/images'
    for p in (data,images):p.mkdir(parents=True,exist_ok=True)
    skip=[];stats={};split={'max_len':65536}
    for part in ['train','val']:
        key='agent_'+part
        f=data/(key+'.jsonl')
        tmp=f.with_suffix('.part')
        ids=[];kinds=Counter();tot=Counter();peak=0
        with tmp.open('w') as w:
            for t in tasks:
                if (t in hold)!=(part=='val'):continue
                d=root/'videos'/t
                if partial and not (d/'run_summary.json').exists():continue
                s=read(d/'run_summary.json')
                if not (s['accepted'] and s['final_verdict']=='accept' and s['stop']=='finished' and (d/'out/final.mp4').is_file() and set(s['exclusions'])<= {'invalid_tool_calls'}):
                    skip.append([t,0,'not_accepted',s['stop']]);continue
                # Format retries have no executed decision; train only the corrected snapshot.
                rows=list(convert(d,s,images,skip))
                if not rows:continue
                ids.append(t)
                for r in rows:
                    w.write(json.dumps(r,ensure_ascii=False)+'\n')
                    kinds[r['kind']]+=1
                    peak=max(peak,r['n'])
                    tot.update({k:r[k] for k in ('target_tokens','reasoning_tokens')})
        tmp.replace(f)
        split[part]=ids
        stats[key]=dict(rows=sum(kinds.values()),tasks=len(ids),kinds=kinds,peak=peak,sha256=sha(f),**tot)
    from statistics import median
    report={}
    for key in stats:
        groups={}
        for line in (data/(key+'.jsonl')).open():
            row=json.loads(line)
            groups.setdefault(row['stage'],[]).append(row['reasoning_tokens'])
        report[key]={k:dict(count=len(v),median=median(v),p90=sorted(v)[(9*len(v)-1)//10],maximum=max(v),over_10k=sum(x>10000 for x in v),tokens=sum(v)) for k,v in groups.items()}
    save(data/'reasoning.json',report)
    print(report,flush=True)
    save(data/'split.json',split);save(data/'stats.json',stats);save(data/'skipped.json',skip)
    save(data/'images.json',{f.name:sha(f) for f in images.glob('*.jpg')})
    print(stats,flush=True)
    if not partial:assert split['train'] and split['val'] and not set(split['train'])&set(split['val'])
if __name__=='__main__':
    if '--test' in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:build(Path(tmp),True)
    else:build(here)
