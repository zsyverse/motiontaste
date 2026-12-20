"""Resume the 12 held-out runs on an existing, authenticated Lovelace model step.
No training, no job creation or cancellation, no endpoint credentials written to disk.
"""
from pathlib import Path
import fcntl, subprocess, json, os, re, sys, time, argparse
from eval_transport import evaluation_tunnel,wait_for_models,control
import follow_short as f

def progress(phase,**updates):
    path=f.root/'progress.json'
    data=json.loads(path.read_text())
    data.update(updates,phase=phase,time=time.strftime('%F %T'))
    temp=path.with_suffix('.evaltmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    temp.replace(path)
    subprocess.run([sys.executable,str(f.here/'comparison_report.py')],check=True)
    print(time.strftime('%F %T'),phase,flush=True)
def probe(url,key,step,only=None):
    # The same prompt, a single next-token distribution and no paid endpoint.
    import hashlib,requests
    with requests.Session() as client:
        client.trust_env=False
        hashes={}
        for name in ('qwen-base','qwen-archive','qwen-short'):
            r=client.post(url+'/completions',headers={'Authorization':'Bearer '+key},json=dict(
                model=name,prompt='Prepare the animation.\n<think>\n',temperature=0.,max_tokens=1,logprobs=5,seed=1217),timeout=180)
            if not r.ok:raise RuntimeError(f'Smoke test {name}: HTTP {r.status_code} '+r.text[:260].replace(key,'[redacted]'))
            vector=r.json()['choices'][0]['logprobs']['top_logprobs'][0]
            assert len(vector)>=3
            hashes[name]=hashlib.sha256(json.dumps(vector,sort_keys=True).encode()).hexdigest()
            print(name,'next-token distribution',hashes[name][:12],flush=True)
        if len(set(hashes.values()))!=3:raise RuntimeError('Check adapter activation before evaluation')
        result=dict(step=step,distribution_hashes=hashes)
        if only:
            path=f.here/f'inference_check_{only}.json'
            reference=json.loads((f.here/'inference_check.json').read_text())['distribution_hashes']
            result['same_probe_as_primary']=hashes==reference
            print('Same probe as primary:',result['same_probe_as_primary'],flush=True)
        else:path=f.here/'inference_check.json'
        path.write_text(json.dumps(result,indent=2)+'\n')

def run(step,only=None):
    if not re.fullmatch(r'[1-9][0-9]*\.[0-9]+',step):raise ValueError('Expected the exact serving step ID')
    job=step.split('.')[0]
    step_file=f'serving-{job}.step' if only else 'serving.step'
    lock=open(f.here/(f'follow-{only}.lock' if only else 'follow.lock'),'a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if control('check').returncode:
        raise RuntimeError('Missing SSH master. Use Lovelace-login.command and try again.')
    checkcmd=(f'cd {f.remote} && test "$(cat {step_file})" = "{step}" && '
              f'squeue -s -h -u $USER -o "%i" | grep -Fxq "{step}"')
    result=f.cmd(checkcmd+f' && cat endpoint-{job}')
    if result.returncode or len(result.stdout.split())!=3:
        raise RuntimeError('No live model endpoint found for this Slurm step')
    node,port,key=result.stdout.split()
    if not (re.fullmatch(r'[A-Za-z0-9-]+',node) and port.isdigit() and re.fullmatch('[a-f0-9]{64}',key)):
        raise RuntimeError('Unrecognized endpoint')
    last=0
    def health():
        nonlocal last
        if time.monotonic()-last>40:
            test=f.cmd(checkcmd)
            if test.returncode and test.returncode!=255:raise RuntimeError('The evaluation step stopped during model startup')
            last=time.monotonic()
    if not only:progress('opening_tunnel',server='lovelace',eval_job=job,eval_step=step,detail='等待基座和两套 LoRA 就绪')
    with evaluation_tunnel(node,port) as url:
        print('Private SSH forward established. Waiting for all model IDs.',flush=True)
        wait_for_models(url,key,timeout=1200,check=health)
        probe(url,key,step,only)
        if not only:progress('paired_eval',detail='同题生成中')
        env=dict(os.environ,HARNESS_API_KEY=key,MOTION_EVAL_URL=url)
        env.pop('DEEPSEEK_API_KEY',None)
        if only:env['MOTION_EVAL_ONLY']=only
        else:env.pop('MOTION_EVAL_ONLY',None)
        subprocess.run([sys.executable,'-u',str(f.here/'paired_short.py')],env=env,check=True)
    report=json.loads((f.here/'comparison.json').read_text())
    if only:
        assert len(report[only]['tasks'])==4 and all(not r['model_error'] for r in report[only]['tasks'].values())
        print('Replica complete:',only,flush=True)
        return
    complete=sum(not r['model_error'] for model in report.values() for r in model['tasks'].values())
    progress('finished' if complete==12 else 'error',comparison=report,detail=f'{complete}/12 道成片任务完成')
    if complete!=12:raise RuntimeError('Some tasks were interrupted by inference errors')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step')
    parser.add_argument('--only',choices=['qwen-archive','qwen-short'])
    opt=parser.parse_args()
    run(opt.step,opt.only)
