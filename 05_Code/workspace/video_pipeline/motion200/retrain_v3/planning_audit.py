"""Compare planning effort up to the first compile-positive plan, rerolls included."""
from video_audit import HERE,resources,tasks,lines,read
import json,statistics
MODELS=('qwen-archive','qwen-short')
def run():
    tok,_=resources()
    results={}
    for model in MODELS:
        by_task={}
        for tid in tasks():
            d=HERE/'paired'/model/tid/'trace'
            turns=read(d/'turns.json')
            end=next(i+1 for i,step in enumerate(turns) if any('OK: src/theme.ts and src/Root.tsx' in o.get('result','')[:128] for o in step['ops']))
            actual=[o for step in turns[:end] for o in step['ops']]
            assert all(op['tool'] in ('write','edit') and {f['path'] for f in op['args']['items']}=={'video_plan.json'} for op in actual)
            calls=[r for r in lines(d/'calls.jsonl') if r['step']<=end]
            assert len(calls)==sum(bool(c.get('error_kind')) for c in calls)+end
            counts=[len(tok.encode((c.get('reply') or {}).get('reasoning_content') or '',add_special_tokens=False).ids) for c in calls]
            by_task[tid]=dict(steps=end,calls=len(calls),thought=sum(counts),thought_each=counts,
                response=sum(c['completion_tokens'] for c in calls),prompt=sum(c['prompt_tokens'] for c in calls))
        results[model]=dict(tasks=by_task,totals={k:sum(x[k] for x in by_task.values()) for k in ('steps','calls','thought','response','prompt')},
               median_thought=statistics.median(x['thought'] for x in by_task.values()))
    old,new=[results[m] for m in MODELS]
    results['shorter']=sum(old['tasks'][t]['thought']>new['tasks'][t]['thought'] for t in old['tasks'])
    results['reduction']={k:1-new['totals'][k]/old['totals'][k] for k in ('thought','response')}
    (HERE/'planning_audit.json').write_text(json.dumps(results,indent=2)+'\n')
    print(old['totals'],new['totals'],results['shorter'],results['reduction'])
if __name__=='__main__':run()
