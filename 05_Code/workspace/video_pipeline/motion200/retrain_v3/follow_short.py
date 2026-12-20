"""One batch of 200 tasks. Resume without redispatching completed videos or jobs."""
import json,sys,os,time,subprocess,fcntl,shlex,traceback
from eval_transport import evaluation_tunnel,wait_for_models
from pathlib import Path
here=Path(__file__).resolve().parent
os.chdir(here)
root=here.parent
host='lovelace'
remote='zsy/motion200_short_1218_222945'
ssh=['ssh','-x','-o','ControlPath=~/.ssh/cm-%C','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','ClearAllForwardings=yes']
tasks=[json.loads(l)['task_id'] for l in (root/'tasks_200.jsonl').read_text().splitlines()]
status={}
def update(**kw):
    status.update(kw,time=time.strftime('%Y-%m-%d %H:%M:%S'))
    tmp=root/'progress.tmp'
    tmp.write_text(json.dumps(status,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(root/'progress.json')
    print(json.dumps(status,ensure_ascii=False),flush=True)
def cmd(command,timeout=90):
    return subprocess.run(ssh+[host,command],capture_output=True,text=True,timeout=timeout)
def connect(command):
    for _ in range(288):
        try:
            r=cmd(command)
            if r.returncode==0:return r.stdout.strip()
            if r.returncode!=255:raise RuntimeError((r.stderr+r.stdout)[-1000:])
            update(server='unreachable',detail=r.stderr[-240:])
        except subprocess.TimeoutExpired:update(server='timeout')
        time.sleep(300)
    raise RuntimeError('training host unavailable for 24 hours')
def sync(files,dest):
    for _ in range(12):
        if not subprocess.call(['rsync','-az','--timeout=180','-e',shlex.join(ssh),*files,dest]):return
        time.sleep(120)
    raise RuntimeError('rsync failed')
def monitor():
    check=0
    while True:
        reports=[]
        for t in tasks:
            p=root/'videos'/t/'run_summary.json'
            if p.exists():reports.append(json.loads(p.read_text()))
        done=len(reports)
        if time.time()>=check:
            check=time.time()+300
            try:
                r=cmd(f'cd {remote} && test -s model.ok && cat three.state && squeue -h -j 8696425,8695722,8684353 -o "%i %T %L"')
                status.update(server='reachable' if not r.returncode else 'unavailable',detail=(r.stdout+r.stderr)[-250:])
            except subprocess.TimeoutExpired:status.update(server='timeout')
        update(phase='generating',total=len(tasks),ended=done,accepted=sum(s['final_verdict']=='accept' and s['accepted'] for s in reports),rendered=sum(s['rendered'] for s in reports),started=len(list((root/'videos').glob('*/trace/context.json'))),steps=len(list((root/'videos').glob('*/trace/decisions/*.json'))))
        if done==len(tasks):break
        try:os.kill(int((root/'generate.pid').read_text()),0)
        except ProcessLookupError:raise RuntimeError('generation stopped before completion; see generate.log')
        time.sleep(30)
    update(phase='packing')
    subprocess.run([sys.executable,'prepare_short.py'],check=True)
    update(phase='waiting_for_server',dataset=json.loads(Path('data/stats.json').read_text()))
    connect(f'cd {remote} && test -s model.ok && test -f env.sh')
    update(phase='uploading',server='reachable',detail=remote)
    sync(['train_v3.py','model.py','lowmem.py','encode_v3.py','lovelace.sbatch','eval_lovelace.sbatch','serve_qwen35.py','run_three.sh','launch_reserved.sh','verify_archive.sh','data','pack'],host+':'+remote+'/')
    while True:
        old=connect('cd zsy/motion200_cot_v3_1218 && cat three.state')
        if old=='train complete':break
        if old!='train starting':raise RuntimeError('archive training did not complete: '+old)
        update(phase='waiting_for_archive_completion',detail=old)
        time.sleep(30)
    connect(f'cd {remote} && bash verify_archive.sh')
    def submit(script,name,dependency=""):
        reply=connect(f'cd {remote} && (test -s {name}.job || sbatch --parsable {dependency} {script} {name} > {name}.job) && cat {name}.job')
        job=reply.split(';')[0]
        assert job.isdigit()
        return job
    def state(job):
        result=connect(f'sacct -n -X -P -j {job} -o State |head -1')
        return result.split()[0] if result else 'QUEUED'
    ids=['8696425','8695722','8684353']
    probe=connect(f'cd {remote} && cat three.state')
    active=connect("squeue -h -t RUNNING -u $USER -o '%i %N %j'")
    reserved=any(f"{j} gpu-node motion-reservation" in active.splitlines() for j in ids)
    if reserved:
        connect(f'cd {remote} && (tmux has-session -t =m200_reserved 2>/dev/null || tmux new-session -d -s m200_reserved "bash launch_reserved.sh >reserved.log 2>&1")')
        eval_job=ids[0]
        while True:
            time.sleep(30)
            st=connect(f'cd {remote} && cat reserved.state')
            update(phase=st,allocations=ids,detail=connect(f'cd {remote}; tail -c 300 single.log 2>/dev/null || tail -c 300 train-0.log 2>/dev/null || tail -c 300 warm-0.log 2>/dev/null || true'))
            if st=='evaluating':
                eval_job=connect(f'cd {remote} && cat reserved.evaljob')
                assert eval_job in ids
                break
            if st=='failed':raise RuntimeError('reserved job failed; see reserved.log and train-0.log')
    else:
        job=submit('lovelace.sbatch','train')
        eval_job=submit('eval_lovelace.sbatch','eval',f'--dependency=afterok:{job} --kill-on-invalid-dep=yes')
        update(train_job=job,eval_job=eval_job)
        while True:
            st=state(job)
            update(phase='train_'+st,train_job=job,server='lovelace')
            if st=='COMPLETED':break
            if st not in ('PENDING','RUNNING','CONFIGURING','COMPLETING','REQUEUED','QUEUED','SUSPENDED'):raise RuntimeError(f'job {job}: {st}')
            time.sleep(120)
    for source,dest in [(remote,here),('zsy/motion200_cot_v3_1218',root/'archive_cot_trial')]:
        result=dest/'results/agent'
        result.mkdir(parents=True,exist_ok=True)
        for filename in ['metrics.json','supervision.json','base_val.json','v3_val.json']:
            sync([host+':'+source+'/results/agent/'+filename],str(result)+'/')
    subprocess.run([sys.executable,'comparison_report.py'],check=True)
    update(phase='trained',metrics=json.loads(Path('results/agent/metrics.json').read_text()))
    job=eval_job
    while True:
        if reserved and connect(f'cd {remote} && cat reserved.state')=='failed':
            raise RuntimeError('see reserved-eval.log')
        st=state(job)
        update(phase='eval_'+st,eval_job=job)
        if st=='RUNNING':
            value=connect(f'cd {remote}; if test -s endpoint-{job}; then cat endpoint-{job}; fi')
            if value:break
        elif st not in ('PENDING','CONFIGURING','REQUEUED','QUEUED','SUSPENDED'):raise RuntimeError(f'eval {job}: {st}')
        time.sleep(60)
    node,port,key=value.split()
    assert node.replace('-','').isalnum() and port.isdigit() and len(key)==64
    try:
        update(phase='opening_tunnel')
        with evaluation_tunnel(node,port) as url:
            wait_for_models(url,key)
            update(phase='paired_eval')
            subprocess.run([sys.executable,'-u','paired_short.py'],env=dict(os.environ,HARNESS_API_KEY=key,MOTION_EVAL_URL=url),check=True,timeout=6*3600)
    finally:
        if reserved:
            step=connect(f'cd {remote} && cat serving.step')
            if step.startswith(job+'.') and step.split('.')[-1].isdigit():
                cmd(f'cd {remote} && test "$(cat serving.step)" = "{step}" && scancel {step}')
        else:
            cmd(f'cd {remote} && test "$(cut -d ";" -f1 eval.job)" = "{job}" && scancel {job}')
    update(phase='collecting_adapters')
    for source,dest in [(remote,here),('zsy/motion200_cot_v3_1218',root/'archive_cot_trial')]:
        result=dest/'results/agent'
        sync([host+':'+source+'/results/agent/adapter'],str(result)+'/')
        import hashlib
        digest=hashlib.sha256((result/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()
        expected=connect(f'cd {source} && sha256sum results/agent/adapter/adapter_model.safetensors').split()[0]
        if digest!=expected:raise ValueError('adapter hash mismatch')
        (result/'adapter.sha256').write_text(digest+'  adapter/adapter_model.safetensors\n')
    update(phase='finished',comparison=json.loads(Path('comparison.json').read_text()))
if __name__=='__main__':
    lock=open('follow.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:monitor()
    except Exception as e:
        update(phase='error',error=str(e)[-600:]);raise
