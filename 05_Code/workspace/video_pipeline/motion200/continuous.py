"""Run remaining candidates after the first batch once, with disk checks before dispatch."""
import sys,json,time,shutil,os,threading
from pathlib import Path
home=Path(__file__).resolve().parent
os.chdir(home.parent)
sys.path.insert(0,str(home.parent))
from harness import three,run
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
excluded={x['task_id'] for x in read(home/'batch_000.jsonl')}
tasks=read('../work/pilot200/tasks_200.jsonl')
todo=[r for r in tasks if r['task_id'] not in excluded]
assert len(todo)+len(excluded)==200
queue=home/'queue_remaining.jsonl'
queue.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in todo))
orig=run.run_one
stop=threading.Event()
def guarded(d,args):
    while shutil.disk_usage(home).free<5*1024**3 and not stop.is_set():
        print('Space low. Paused.',flush=True)
        time.sleep(120)
    if stop.is_set(): raise RuntimeError("API failure, check log before resuming")
    r=orig(d,args)
    if r['stop'].startswith('model_error: HTTP') and any(s in r['stop'] for s in ('401','402','403')):
        stop.set()
    print(time.ctime(),'DONE',d.name,r['stop'],r['steps'],r['accepted'],flush=True)
    return r
run.run_one=guarded
sys.argv=[sys.argv[0],'--tasks',str(queue),'--batch-dir',str(home/'videos'),'--parallel','12']
three.main()
