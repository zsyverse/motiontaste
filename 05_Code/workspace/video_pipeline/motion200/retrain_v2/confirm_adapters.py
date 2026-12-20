"""Validate endpoint, adapter identity and distinct log probabilities on a fixed probe."""
from pathlib import Path
import os,json,requests
url=os.environ['EVAL_URL']
models=requests.get(url+'/models',timeout=10).json()['data']
expected={'qwen-base','qwen-agent','qwen-pipeline','qwen-agent-v2','qwen-pipeline-v2'}
assert {m['id'] for m in models}==expected
records={}
for item in models:
    name=item['id']
    if name!='qwen-base':
        mode=name.split('-')[1]
        suffix=('/retrain_v2' if name.endswith('-v2') else '')+'/results/'+mode+'/adapter'
        assert os.path.normpath(item['root']).endswith('/motion200_1217'+suffix)
    print(name,os.path.normpath(item['root']),flush=True)
    payload=dict(model=name,messages=[{'role':'user','content':'Write the opening line of a short TypeScript file for an animated title.'}],temperature=0.,max_tokens=6,logprobs=True,top_logprobs=3,chat_template_kwargs={'enable_thinking':False})
    res=requests.post(url+'/chat/completions',json=payload,timeout=600)
    res.raise_for_status()
    raw=res.json()
    records[name]=dict(path=item['root'],probe=raw['choices'][0]['logprobs']['content'])
Path('adapter_check.json').write_text(json.dumps(records,indent=2))
assert all(x['probe'] for x in records.values())
assert len({json.dumps(r['probe'],sort_keys=True) for r in records.values()})==len(expected)
print('Verified 5 unique responses to the control prompt.',flush=True)
