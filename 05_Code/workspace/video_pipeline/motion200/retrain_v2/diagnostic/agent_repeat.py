"""Run the same 3-tool Agent with only one extra vLLM sampling parameter."""
from pathlib import Path
import os,sys,requests
home=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(home.parent.parent))
from harness import run,three
class LocalSampler:
    exceptions=requests.exceptions
    RequestException=requests.RequestException
    @staticmethod
    def post(url,*a,**kw):
        assert url.startswith('http://127.0.0.1:39490/v1/') and kw['json']['model']=='qwen-agent-v2'
        kw['json']['repetition_penalty']=1.10
        return requests.post(url,*a,**kw)
run.requests=LocalSampler
print('Isolated experiment repetition_penalty=1.10',flush=True)
three.main()
