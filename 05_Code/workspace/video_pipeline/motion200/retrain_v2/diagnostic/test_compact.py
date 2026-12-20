"""Only the two named tasks, one attempt each. Never overwrite completed work."""
import sys,os,subprocess,time,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from paired_agent import tasks,url
plan=(4,5)
assert [tasks[i]['task_id'] for i in plan]==['pp-v18-0249','pp-v50-0039']
assert url=='http://127.0.0.1:39490/v1'
def run(i):
    t=tasks[i];c=t['canvas']
    d=root/'prompt_test'/t['task_id']
    d.mkdir(parents=True,exist_ok=True)
    sig=hashlib.sha256((here/'compact_agent.py').read_bytes()).hexdigest()
    key=d/'prompt_sha256.txt'
    if key.exists():assert key.read_text().strip()==sig
    else:key.write_text(sig+'\n')
    f=d/'run_summary.json'
    if f.exists():
        s=json.loads(f.read_text())
        if not s['stop'].startswith('model_error'):return
        f.replace(f.with_name('interrupted_'+str(int(time.time()))+'.json'))
    cmd=[sys.executable,'-u',str(here/'compact_agent.py'),'--prompt',t['prompt'],'--width',str(c['width']),'--height',str(c['height']),'--duration',str(c['durationInFrames']//c['fps']),'--project-dir',str(d),'--model','qwen-agent-v2','--base-url',url,'--no-thinking','--max-tokens','16384']
    print(time.ctime(),'START',d.name,flush=True)
    with (d/'log.txt').open('a') as log:
        subprocess.run(cmd,cwd=root.parent.parent,stdout=log,stderr=subprocess.STDOUT,check=True)
    s=json.loads(f.read_text())
    print(time.ctime(),d.name,s['stop'],s['rendered'],s['accepted'],flush=True)
if __name__=='__main__':
    for i in plan:run(i)
