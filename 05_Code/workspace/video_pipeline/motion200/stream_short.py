"""Keep eight workers busy, respecting already-dispatched batches and service failures."""
import sys,os,threading,shutil,time,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root.parent);sys.path.insert(0,os.getcwd())
from harness import run,three
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
tasks=rows(root/'tasks_200.jsonl')
assert len(tasks)==len({r['task_id'] for r in tasks})==200
skip=int(sys.argv[1])
todo=tasks[skip:]
assert len(todo)>0
queue=root/'queue_remaining.jsonl'
queue.write_text(''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in todo))
stop=threading.Event()
old=run.run_one
def guarded(d,args):
    while shutil.disk_usage(root).free<3*1024**3 and not stop.is_set():
        print('Under 3GiB free, waiting',flush=True);time.sleep(120)
    if stop.is_set():raise RuntimeError('API failure, dispatch paused')
    result=old(d,args)
    if result['stop'].startswith(('model_error: HTTP 401','model_error: HTTP 402','model_error: HTTP 403','model_error: HTTP 400')):
        stop.set()
    print(time.ctime(),d.name,result['stop'],result['final_verdict'],flush=True)
    return result
run.run_one=guarded
print(time.ctime(),'Streaming',len(todo),'remaining tasks',flush=True)
with three.profile():
    run.main(['--tasks',str(queue),'--batch-dir',str(root/'videos'),'--model','deepseek-flash','--parallel','8','--max-steps','15','--thinking','--reasoning-effort','low','--reasoning-style','short'])
