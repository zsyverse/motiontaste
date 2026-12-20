"""One read of three base failure states per model. Apply edits only to isolated copies."""
from types import SimpleNamespace
import shutil,sys,json,os,re,argparse,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from boundary_probe import cases
from video_audit import HERE,PIPE,read,MODELS,resources
from harness import run,three
from eval_transport import evaluation_tunnel
from trajectory_audit import feedback
import follow_short as f

DEST=HERE/'repair_diagnostic'
def fingerprint(root):
    files=[root/'video_plan.json',root/'task.json']+sorted((root/'src').glob('*'))
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
def execute(model,case,key,url):
    tid,n,expected,msgs=case
    source=HERE/'paired/qwen-base'/tid
    out=DEST/model/tid
    target=out/'diagnostic.json'
    if target.exists():return read(target)
    if out.exists():raise FileExistsError(out)
    original=fingerprint(source)
    shutil.copytree(source,out,ignore=shutil.ignore_patterns('out','trace','run_summary.json'))
    (out/'out').mkdir(exist_ok=True);(out/'trace').mkdir(exist_ok=True)
    assert original==fingerprint(out)
    tok,_=resources()
    args=SimpleNamespace(model=model,base_url=url,api_key=key,temperature=0.4,max_tokens=4096,
        no_thinking=False,seed=1217,repetition_penalty=1.1,reasoning_effort=None,one_observation=False)
    rec=dict(model=model,task=tid,base_failed_call=n,cap=4096,prompt_sha256=hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).hexdigest(),
        issue={'pp-v40-0097':'shared','pp-v4-0247r':'segment','pp-v150-G307':'plan'}[tid],
        valid=False,applied=False,passed_stage=False,error=None)
    try:
        _,calls,response=run.ask(msgs,args)
        rec['valid']=True
    except run.ModelError as exc:
        if exc.kind!='format':raise RuntimeError('Inference unavailable') from None
        response=exc.record;calls=[];rec['error']=response.get('error_kind',exc.kind)
    assert response['prompt_tokens']==expected
    rec.update(prompt_tokens=expected,output_tokens=response['completion_tokens'],action='+'.join(c['name'] for c in calls) or None,
        thought_tokens=len(tok.encode((response.get('reply') or {}).get('reasoning_content') or '',add_special_tokens=False).ids))
    ops=[]
    if calls and all(c['name'] in ('write','edit') for c in calls):
        ws=three.Studio(out,4)
        for c in calls:
            op=ws.execute(c['name'],c['arguments'])
            ops.append(dict(tool=c['name'],**op))
        last=ops[-1].get('result','')
        rec['feedback']=feedback(ops)
        rec['applied']=fingerprint(out)!=original and all(o.get('result','').startswith('Saved ') for o in ops)
        if rec['applied']:
            if rec['issue']=='segment':rec['passed_stage']=bool(ops[-1].get('images')) or 'verdict:' in last[:170]
            elif rec['issue']=='shared':rec['passed_stage']='Missing files:' in last[:520] and 'Shared.tsx' not in last.split('Missing files:')[-1].split('. Write')[0] or 'verdict:' in last[:180]
            elif rec['issue']=='plan':rec['passed_stage']='OK: src/theme.ts' in last[:380] or 'verdict:' in last[:180]
        if 'automatic check could not complete' in last:raise RuntimeError('Check infrastructure failed')
    assert original==fingerprint(source)
    target.write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
    print(tid,model,rec['action'] or rec['error'],rec['output_tokens'],rec.get('feedback'),rec['passed_stage'],flush=True)
    return rec
def main(step):
    assert re.fullmatch(r'\d+\.\d+',step)
    remote=f.cmd(f'cd {f.remote} && test "$(cat serving.step)" = "{step}" && cat endpoint-{step.split(".")[0]}')
    if remote.returncode:raise RuntimeError('Evaluation endpoint not ready')
    node,port,key=remote.stdout.split()
    os.environ.update(NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1',RENDER_CONCURRENCY='1')
    os.chdir(PIPE)
    with three.profile(),evaluation_tunnel(node,port) as url,ThreadPoolExecutor(2) as pool:
        data=list(cases(only_request=True))
        assert len(data)==3
        reports=[]
        for model in MODELS:
            futures=[pool.submit(execute,model,item,key,url) for item in data]
            reports.extend(v.result() for v in futures)
    for item in data:
        group=[v for v in reports if v['task']==item[0]]
        assert len(group)==3 and len({r['prompt_sha256'] for r in group})==1
    (HERE/'repair_probe.json').write_text(json.dumps(dict(scope='three text-only base failure states, selected after the run. one 4096-token attempt, independent copies, no submission.',results=reports),ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
