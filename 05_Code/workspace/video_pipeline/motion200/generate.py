import json,subprocess,sys,shutil,time,os
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root.parent)
def tasks(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]
rest=tasks(root/'tasks_200.jsonl')
assert len(rest)==len({t['task_id'] for t in rest})==200
out=root/'videos'
out.mkdir(exist_ok=True)
for i in range(0,len(rest),10):
    chunk=rest[i:i+10]
    while shutil.disk_usage(root).free < 3*1024**3:
        print('Paused. Less than 3 GiB free',flush=True);time.sleep(300)
    f=root/f'batch_{i:03}.jsonl'
    f.write_text(''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in chunk))
    print(time.ctime(),f,flush=True)
    subprocess.run([sys.executable,'-u','-m','harness.three','--tasks',str(f),'--batch-dir',str(out),'--parallel','8','--thinking','--reasoning-effort','low','--reasoning-style','short'],check=True)
    summaries=[json.loads((out/t['task_id']/'run_summary.json').read_text()) for t in chunk]
    if sum(s['stop'].startswith('model_error') for s in summaries)>=4: sys.exit('Repeated API failure, paused')
