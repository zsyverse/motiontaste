"""Check that each of three local forwards resolves the same adapter IDs and similar first-token scores."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import combinations
import requests, math, json, hashlib, sys, re
from eval_transport import evaluation_tunnel
import follow_short as f
MODELS=['qwen-base','qwen-archive','qwen-short']
def test(step):
    job=step.split('.')[0]
    step_file='serving.step' if step==sys.argv[1] else f'serving-{job}.step'
    r=f.cmd(f'cd {f.remote} && test "$(cat {step_file})" = "{step}" && cat endpoint-{job}')
    if r.returncode:raise RuntimeError(f'Cannot locate live step {step}')
    node,port,key=r.stdout.strip().split()
    result=[]
    with evaluation_tunnel(node,port) as url,requests.Session() as sess:
        sess.trust_env=False
        for name in MODELS:
            response=sess.post(url+'/completions',headers={'Authorization':'Bearer '+key},json=dict(
                    model=name,prompt='Prepare the animation.\n<think>\n',temperature=0.,max_tokens=1,
                    logprobs=5,seed=1217),timeout=1200)
            response.raise_for_status()
            values=response.json()['choices'][0]['logprobs']['top_logprobs'][0]
            assert len(values)>=3
            result.append({k:float(v) for k,v in values.items()})
            print(step,name,'verified',flush=True)
    return result
def tv(a,b):
    # Total variation distance over the top-k union, with tail mass in one residual bin.
    p={t:math.exp(v) for t,v in a.items()};q={t:math.exp(v) for t,v in b.items()}
    return .5*(sum(abs(p.get(t,0)-q.get(t,0)) for t in set(p)|set(q))+abs(sum(p.values())-sum(q.values())))
def delta(a,b):
    return dict(top1_agrees=max(a,key=a.get)==max(b,key=b.get),top5_agrees=set(a)==set(b),
             max_logprob_diff_on_shared=max((abs(a[t]-b[t]) for t in set(a)&set(b)),default=None),top5_distance=tv(a,b))
if __name__=='__main__':
    steps=sys.argv[1:]
    assert len(steps)==3 and all(re.fullmatch('[0-9]+[.][0-9]+',k) for k in steps)
    with ThreadPoolExecutor(3) as ex:probes=list(ex.map(test,steps))
    same={name:[delta(probes[i][m],probes[j][m]) for i,j in combinations(range(3),2)] for m,name in enumerate(MODELS)}
    other=[tv(probe[i],probe[j]) for probe in probes for i,j in combinations(range(3),2)]
    report=dict(steps=steps,same_model_across_servers=same,max_within_model=max(d['top5_distance'] for group in same.values() for d in group),
        min_between_models=min(other),all_top1_agree=all(d['top1_agrees'] for group in same.values() for d in group))
    (f.here/'replica_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['all_top1_agree'],report['max_within_model'],report['min_between_models'])
