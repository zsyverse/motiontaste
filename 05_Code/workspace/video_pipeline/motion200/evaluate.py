"""Paired end-to-end evaluation on 4 disjoint short benchmark tasks. Local rendering."""
import json,os,sys,subprocess,concurrent.futures,time
from pathlib import Path
home=Path(__file__).resolve().parent
os.chdir(home.parent)
url=os.environ.get('EVAL_URL','http://127.0.0.1:39488/v1')
os.environ.update(LOCAL_LLM_BASE_URLS=url,LOCAL_LLM_THINKING='0',HARNESS_API_KEY='EMPTY',NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1')
tasks=[json.loads(l) for l in (home/'eval_tasks.jsonl').read_text().splitlines()]
train={json.loads(l)['task_id'] for l in Path('../work/pilot200/tasks_200.jsonl').read_text().splitlines()}
assert not train.intersection(t['task_id'] for t in tasks)
import requests
models={m['id'] for m in requests.get(url+'/models',timeout=10).json()['data']}
def test(spec):
    mode,variant,t=spec
    model='qwen-'+('base' if variant=='base' else mode)
    assert model in models
    d=home/'benchmark'/mode/variant/t['task_id']
    d.mkdir(parents=True,exist_ok=True)
    c=t['canvas']
    cmd=[sys.executable,'-u','-m','harness.three' if mode=='agent' else 'pipeline.run_v2','--prompt',t['prompt'],'--width',str(c['width']),'--height',str(c['height']),'--duration',str(c['durationInFrames']//30),'--project-dir',str(d),'--model',model]
    if mode=='agent':
        cmd+=['--base-url',url,'--no-thinking','--max-tokens','16384']
    summary=d/'run_summary.json'
    if not summary.exists():
        with (d/'log.txt').open('a') as f:
            rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
        if rc and not summary.exists():
            log=(d/'log.txt').read_text()
            if 'plan failed after' not in log:raise RuntimeError(str(d)+' '+log[-350:])
            summary.write_text(json.dumps({'rendered':False,'final_verdict':'reject','stage':'plan'}))
    r=json.loads(summary.read_text())
    if r.get('stop','').startswith('model_error'):raise RuntimeError(str(d)+r['stop'])
    result={'task':t['task_id'],'mode':mode,'variant':variant,'verdict':r['final_verdict'],'rendered':r['rendered'],'success':r.get('accepted',r['rendered']),'steps':r.get('steps'),'time':r.get('elapsed_s'),'usage':r.get('llm_usage')}
    print(time.ctime(),result,flush=True)
    return result
variants=sys.argv[1:] or ['base','lora']
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    results=list(pool.map(test,[(m,v,t) for t in tasks for m in ('agent','pipeline') for v in variants]))
(home/('benchmark_'+'_'.join(variants)+'.json')).write_text(json.dumps(results,indent=2))
