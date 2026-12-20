"""Record paired results for 8 independent prompts with identical budgets.
V1's finished 16 runs are read from disk. All additional generations run via local vLLM.
"""
from pathlib import Path
import os,re,sys,subprocess,concurrent.futures,time,json,hashlib,collections,threading
import requests
home=Path(__file__).resolve().parent
os.chdir(home.parent.parent)
url=os.environ.get('EVAL_URL','http://127.0.0.1:39490/v1')
os.environ.update(LOCAL_LLM_BASE_URLS=url,LOCAL_LLM_THINKING='0',HARNESS_API_KEY='EMPTY',NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1')
taskfile=home/'eval_tasks.jsonl'
assert hashlib.sha256(taskfile.read_bytes()).hexdigest()=='6c9bfba2294c48475103d7274fdd66ea99206edd445c243ccf6931d330a52bd8'
tasks=[json.loads(x) for x in taskfile.read_text().splitlines()]
def model(m,v):
    return {'base':'qwen-base','v1':f'qwen-{m}','v2':f'qwen-{m}-v2'}[v]
def path(m,v,i):
    return ((home.parent/'benchmark'/m/('lora' if v=='v1' else v)) if v!='v2' and i<4 else (home/'benchmark'/m/v))/tasks[i]['task_id']
def summarize(m,v,i):
    p=path(m,v,i)
    if not (p/'run_summary.json').is_file():return
    s=json.loads((p/'run_summary.json').read_text())
    assert s['model']==model(m,v) and s['prompt']==tasks[i]['prompt'],p
    if s.get('stop','').startswith('model_error'):raise RuntimeError(f'check service error {p}')
    log=(p/'log.txt').read_text()
    r=dict(mode=m,variant=v,task=tasks[i]['task_id'],sample='original' if i<4 else 'extra',previous=i<4 and v!='v2',
           workspace=os.path.relpath(p,home),verdict=s.get('final_verdict','none'),rendered=s['rendered'],success=bool(s.get('accepted',s['rendered']) and s['rendered']),
           steps=s.get('steps'),time=s.get('elapsed_s'),usage=s.get('llm_usage'),frames=len(list((p/'out/audit').glob('frame_*.jpeg'))),
           has_segment=(p/'src/Segment_1.tsx').is_file(),stop=s.get('stop',s.get('stage','')),plan_first='plan ok (attempt 1)' in log)
    if m=='agent':
        calls=list(map(json.loads,(p/'trace/calls.jsonl').read_text().splitlines()))
        turns=json.loads((p/'trace/turns.json').read_text())
        ops=[o for x in turns for o in x['ops']]
        r.update(limit=sum(c['completion_tokens']>=16384 for c in calls),calls=len(calls),tools=len(ops),
                 edits=sum(o['tool']=='edit' for o in ops),edits_applied=sum(o['tool']=='edit' and o.get('result','').startswith('Saved') for o in ops),
                 plan_first=bool(ops and ops[0].get('result','').startswith('Saved video_plan.json.\nOK:')))
    return r

def test(spec):
    m,v,i=spec
    if summarize(*spec):return 'cached'
    assert v=='v2' or i>=4
    p=path(m,v,i)
    p.mkdir(parents=True,exist_ok=True)
    t=tasks[i];c=t['canvas'];name=model(m,v)
    cmd=[sys.executable,'-u','-m','harness.three' if m=='agent' else 'pipeline.run_v2','--prompt',t['prompt'],'--width',str(c['width']),'--height',str(c['height']),'--duration',str(c['durationInFrames']//30),'--project-dir',str(p),'--model',name]
    if m=='agent':cmd+=['--base-url',url,'--no-thinking','--max-tokens','16384']
    print(time.ctime(),'START',m,v,t['task_id'],flush=True)
    with (p/'log.txt').open('a') as f:
        rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
    if rc:
        log=(p/'log.txt').read_text()
        if 'plan failed after' not in log:raise RuntimeError(str(p)+' '+log[-520:])
        u=re.findall(r'usage\] prompt=(\d+) completion=(\d+)',log)
        usage={'calls':len(u),'prompt_tokens':sum(int(a) for a,b in u),'completion_tokens':sum(int(b) for a,b in u)}
        (p/'run_summary.json').write_text(json.dumps(dict(prompt=t['prompt'],model=name,rendered=False,final_verdict='reject',stage='plan',llm_usage=usage)))
    r=summarize(*spec)
    assert r
    print(time.ctime(),'DONE',m,v,t['task_id'],r['success'],r['verdict'],flush=True)
    return 'complete'
specs=[(m,v,i) for i in range(len(tasks)) for m in ('agent','pipeline') for v in ('base','v1','v2')]
def collect():
    rows=[s for sp in specs if (s:=summarize(*sp))]
    out=home/'comparison.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(out)
    for k in sorted(set((s['mode'],s['variant']) for s in rows)):
        subset=[s for s in rows if (s['mode'],s['variant'])==k]
        print(k,'success',sum(s['success'] for s in subset),'frames',sum(bool(s['frames']) for s in subset),'of',len(subset))
    return rows
if __name__=='__main__':
    if 'collect' in sys.argv:
        collect()
        raise SystemExit
    need=[s for s in specs if not summarize(*s)]
    models={r['id'] for r in requests.get(url+'/models',timeout=10).json()['data']}
    assert all(model(m,v) in models for m,v,i in need),models
    # At most two distinct LoRAs in any batch to avoid adapter eviction.
    for active in ['agent','pipeline']:
        selected=sorted((s for s in need if s[0]==active),key=lambda s:(s[1]!='v2',s[2],s[1]))
        failures=[]
        with concurrent.futures.ThreadPoolExecutor(int(os.environ.get('PARALLEL','6'))) as ex:
            futs={ex.submit(test,s):s for s in selected}
            for fut in concurrent.futures.as_completed(futs):
                if fut.exception():
                    print('ERROR',futs[fut],str(fut.exception()),flush=True)
                    failures.append(futs[fut])
                else:
                    print('Progress',active,sum(x.done() for x in futs),'/',len(futs),flush=True)
        if failures:raise RuntimeError(failures)
        collect()
    assert len(collect())==48
