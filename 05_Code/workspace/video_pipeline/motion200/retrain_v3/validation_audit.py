"""Verify the actual recorded validation labels, compute paired per-task scores."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median,mean
import json, random, hashlib, math, csv
here=Path(__file__).resolve().parent
runs={'archive':here.parent/'archive_cot_trial','short':here}
keys=('nll','cot_nll','post_cot_nll')
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def key(r):return (r['task'],r['index'])
def action(r):
    if 'write' in r['kind']:return 'write'
    if 'edit' in r['kind']:return 'edit'
    assert r['kind']=='finish'
    return 'finish'
def weight(r,k):return {'nll':r['targets'],'cot_nll':r['cot_labels'],'post_cot_nll':r['targets']-r['cot_labels']}[k]
def score(group,k):
    return sum(r[k]*weight(r,k) for r in group)/sum(weight(r,k) for r in group)
def diff(a,b):
    return {'base':a,'trained':b,'reduction_pct':100*(1-b/a)}
def numbers(values):
    s=sorted(values)
    return {'n':len(s),'median':median(s),'mean':mean(s),'p90':s[math.ceil(.90*len(s))-1],'max':s[-1],'over_10k':sum(i>10000 for i in s)}
def weighted_detail(before,after):
    return {k:diff(score(before,k),score(after,k)) for k in keys}
def per_task(before,after):
    tasks=sorted({x['task'] for x in before})
    return {t:weighted_detail([x for x in before if x['task']==t],[x for x in after if x['task']==t]) for t in tasks}
def boot(tasks,k,rounds=5000):
    # Paired resampling by video so dependent steps always travel together.
    rng=random.Random(1217)
    pairs=[(v[k]['base'],v[k]['trained']) for v in tasks.values()]
    def reduction(p):return 100*(1-sum(x[1] for x in p)/sum(x[0] for x in p))
    vals=sorted(reduction(rng.choices(pairs,k=len(pairs))) for _ in range(rounds))
    return dict(macro_reduction_pct=reduction(pairs),p025=vals[int(.025*rounds)],p975=vals[int(.975*rounds)],improved=sum(x>y for x,y in pairs))
def stages(training):
    groups=defaultdict(list)
    for r in training:
        files=r['files'];kind=r['kind']
        stage=('finish' if kind=='finish' else 'repair' if 'write' not in kind else
               'plan_only' if set(files)=={'video_plan.json'} else
               'plan_with_code' if 'video_plan.json' in files else
               'segment' if any('Segment_' in f for f in files) else 'shared')
        assert r.get('stage',stage)==stage
        groups[stage].append(r['reasoning_tokens'])
    return {label:{**numbers(x),'tokens':sum(x)} for label,x in groups.items()}

def validation(run):
    base=runs[run]; result=base/'results/agent'
    metrics=read(result/'metrics.json')
    splits=read(base/'data/split.json')
    stats=read(base/'data/stats.json')
    assert not set(splits['train']) & set(splits['val'])
    assert metrics['method']=='bf16_lora' and metrics['steps']==math.ceil(metrics['training_rows']/3)
    for part in ('train','val'):
        path=base/'data'/('agent_'+part+'.jsonl')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==stats['agent_'+part]['sha256']
        items=rows(path)
        assert set(splits[part])=={r['task'] for r in items}
        assert len(items)==metrics['supervision'][part]['rows']
        assert all(r['thinking'] and r['prompt'].endswith('<think>\n') and r['answer'].partition('\n</think>\n\n')[0].strip() and '<tool_call>' in r['answer'].partition('\n</think>\n\n')[2] for r in items)
        assert sum(r['target_tokens'] for r in items)==metrics['supervision'][part]['labels']
        if part=='train':
            training=items
        else:holdout=items
    maps=[]
    for model in ('base','v3'):
        rr=read(result/(model+'_val.json'))
        assert len(rr)==len(holdout)==len(set(map(key,rr)))
        assert set(map(key,rr))==set(map(key,holdout))
        for k in keys:
            assert all(math.isfinite(r[k]) for r in rr)
            assert math.isclose(score(rr,k),metrics['validation'][model][k],rel_tol=1e-6)
        maps.append({key(r):r for r in rr})
    for r in holdout:
        a,b=[mp[key(r)] for mp in maps]
        assert all(a[k]==b[k] for k in ['length','targets','kind','cot_labels','files'])
        assert r['target_tokens']==a['targets'] and r['kind']==a['kind']
    pre,post=[[d[k] for k in sorted(d)] for d in maps]
    tasks=per_task(pre,post)
    by_action={}
    for kind in ('write','edit','finish'):
        aa,bb=[[r for r in items if action(r)==kind] for items in (pre,post)]
        by_action[kind]=dict(n=len(aa),**weighted_detail(aa,bb),improved={k:sum(y[k]<x[k] for x,y in zip(aa,bb)) for k in keys})
    regressions=[dict(task=r['task'],index=r['index'],action=r['kind'],labels=weight(r,'post_cot_nll'),**diff(r['post_cot_nll'],t['post_cot_nll'])) for r,t in zip(pre,post) if t['post_cot_nll']>=r['post_cot_nll']]
    lengths=[r['reasoning_tokens'] for r in training]
    by_video=defaultdict(int)
    for r in training:by_video[r['task']]+=r['reasoning_tokens']
    return dict(tasks=tasks,macro={k:boot(tasks,k) for k in keys},weighted=weighted_detail(pre,post),by_action=by_action,
            post_cot_regressions=regressions,training=dict(stages=stages(training),videos=len(by_video),updates=metrics['steps'],per_step=numbers(lengths),per_task=numbers(by_video.values()),cot_share=metrics['supervision']['train']['cot_tokens']/metrics['supervision']['train']['labels'],**metrics['supervision']['train'])),by_video
def main():
    summary={};lengths={}
    seen=set();held=set()
    for model,exp in runs.items():
        s=read(exp/'data/split.json')
        seen.update(s['train']);held.update(s['val'])
        summary[model],lengths[model]=validation(model)
    eval_ids={r['task_id'] for r in rows(here.parent/'eval_tasks.jsonl')}
    assert len(eval_ids)==4 and not (seen&held or (seen|held)&eval_ids)
    films=rows(here.parent/'eval_tasks.jsonl')
    for corpus in (here.parent,here.parents[1]/'archive_motion200_20261218'):
        batch=rows(corpus/'tasks_200.jsonl')
        assert len(batch)==200
        for field in ('task_id','prompt'):
            assert not {t[field] for t in films}&{t[field] for t in batch}
        assert not {s for t in films for s in t['meta']['source_ids']}&{s for t in batch for s in t['meta']['source_ids']}
    common=sorted(set(lengths['archive'])&set(lengths['short']))
    a,b=[[lengths[k][i] for i in common] for k in runs]
    summary['paired_training']={'tasks':len(a),'old':numbers(a),'new':numbers(b),'reduction_pct':100*(1-sum(b)/sum(a)),'shorter':sum(x>y for x,y in zip(a,b))}
    summary['common_validation_ids']=sorted(set(summary['archive']['tasks'])&set(summary['short']['tasks']))
    summary['independent_eval_ids']=sorted(eval_ids)
    with (here/'per_video_validation.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out);w.writerow(['training_data','task','metric','base','trained','reduction_pct'])
        for model in runs:
            for t,v in summary[model]['tasks'].items():
                for k in keys:w.writerow([model,t,k,*v[k].values()])
    (here/'validation_audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print('Common training rows by task:',summary['paired_training'])
    for model in runs:
        print(model,summary[model]['macro'],summary[model]['training'])
if __name__=='__main__':main()
