import json,os,sys,subprocess,time,requests,fcntl
from pathlib import Path
here=Path(__file__).resolve().parent
os.chdir(here.parents[1])
url=os.environ.get('MOTION_EVAL_URL','http://127.0.0.1:39518/v1')
from urllib.parse import urlsplit
if urlsplit(url).hostname!='127.0.0.1':raise ValueError('Evaluation requires the local SSH forward')
os.environ.update(NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1')
tasks=here.parent/'eval_tasks.jsonl'
sys.path.insert(0,str(here.parents[1]))
from harness.context import resources
tok,_=resources()
ids=[json.loads(l)['task_id'] for l in tasks.read_text().splitlines()]
models=['qwen-base','qwen-archive','qwen-short']
assert len(set(ids))==len(ids)==4
for experiment in [here,here.parent/'archive_cot_trial']:
    groups=json.loads((experiment/'data/split.json').read_text())
    assert not (set(ids)&(set(groups['train'])|set(groups['val'])))
for i in range(120):
    try:
        available={m['id'] for m in requests.get(url+'/models',headers={'Authorization':'Bearer '+os.environ['HARNESS_API_KEY']},timeout=5).json()['data']}
        if set(models)<=available:break
    except (requests.RequestException,KeyError):pass
    time.sleep(10)
else:raise RuntimeError('model server unavailable')
only=os.getenv('MOTION_EVAL_ONLY')
if only and only not in models:raise ValueError('Invalid model selection')
os.environ.setdefault('RENDER_CONCURRENCY','1')
report={}
for model in models:
    if only and model!=only:continue
    lock=(here/(model+'.eval.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    out=here/'paired'/model
    args=[sys.executable,'-u','-m','harness.three','--tasks',str(tasks),'--batch-dir',str(out),'--base-url',url,'--model',model,'--parallel','2','--thinking','--reasoning-style','short','--context-budget','98304','--max-tokens','49152','--max-steps','15','--seed','1217','--retry-model-errors']
    for attempt in range(2):
        subprocess.run(args,check=True)
        if not any(json.loads((out/t/'run_summary.json').read_text())['stop'].startswith('model_error') for t in ids):break
        time.sleep(5)
    rows={}
    for t in ids:
        s=json.loads((out/t/'run_summary.json').read_text())
        rows[t]={k:s[k] for k in ('stop','final_verdict','rendered','steps','format_errors','tool_errors','llm_usage','steps_with_reasoning')}
        log=out/t/'trace/calls.jsonl'
        counts=[len(tok.encode((c.get('reply') or {}).get('reasoning_content') or '',add_special_tokens=False).ids) for c in map(json.loads,log.read_text().splitlines())] if log.exists() else []
        rows[t].update(reasoning_tokens=sum(counts),calls_with_reasoning=sum(n>0 for n in counts),calls=len(counts))
        assert s['model']==model and s['settings']['thinking']
        rows[t].update(model_error=s['stop'].startswith('model_error'),accepted=bool(s['accepted'] and s['final_verdict']=='accept'))
    report[model]={'tasks':rows,'accepted':sum(v['accepted'] for v in rows.values()),'rendered':sum(v['rendered'] for v in rows.values())}
    with (here/'comparison.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        output=here/'comparison.json'
        combined=json.loads(output.read_text()) if output.exists() else {}
        combined[model]=report[model]
        tmp=output.with_suffix('.tmp')
        tmp.write_text(json.dumps(combined,indent=2,ensure_ascii=False))
        tmp.replace(output)
        subprocess.run([sys.executable,str(here/'comparison_report.py')],check=True)
    lock.close()
