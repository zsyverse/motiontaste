from pathlib import Path
import time,subprocess,os,sys,json,concurrent.futures,hashlib,requests
here=Path(__file__).resolve().parent
root=here.parent
os.chdir(root.parent.parent)
sys.path.insert(0,str(root))
os.environ.update(HARNESS_API_KEY='EMPTY',NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1')
from paired_agent import tasks,summarize
url='http://127.0.0.1:39490/v1'
assert 'qwen-agent-v2' in {r['id'] for r in requests.get(url+'/models',timeout=10).json()['data']}
def runone(i):
 t=tasks[i]
 d=root/'sampling/v2'/t['task_id']
 d.mkdir(parents=True,exist_ok=True)
 c=t['canvas']
 f=d/'run_summary.json'
 if f.exists():
    prev=json.loads(f.read_text())
    if not prev.get('stop','').startswith('model_error'):return
    f.replace(d/f'interrupted_{int(time.time())}.json')
 cmd=[sys.executable,'-u',str(here/'agent_repeat.py'),'--prompt',t['prompt'],'--width',str(c['width']),'--height',str(c['height']),'--duration',str(c['durationInFrames']//30),'--project-dir',str(d),'--model','qwen-agent-v2','--base-url',url,'--no-thinking','--max-tokens','16384']
 print(time.ctime(),'START',d.name,flush=True)
 with (d/'log.txt').open('a') as log:
    rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
 if rc or not f.exists():raise RuntimeError(str(d))
 s=json.loads(f.read_text())
 if s['stop'].startswith('model_error'):raise RuntimeError(s['stop'])
 print(time.ctime(),'DONE',d.name,s['stop'],s['accepted'],s['rendered'],s['final_verdict'],flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(runone,[4,0,5,6,1,2,3,7]))
