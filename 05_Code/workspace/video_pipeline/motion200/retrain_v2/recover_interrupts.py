"""Resume only the bounded list of trials interrupted in transport, preserving partial renders."""
from pathlib import Path
import os,sys,time,json,shutil,concurrent.futures,requests
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'diagnostic'),str(root)]
import paired_agent as p
from test_repeat import runone as sample
def dest(v,i):
    return (root/'sampling/v2'/p.tasks[i]['task_id']) if v=='rep110' else p.path('agent',v,i)
def run_job(job):
    v,ix=job.split('.');i=int(ix)
    d=dest(v,i)
    f=d/'run_summary.json'
    for n in range(5):
        if not f.exists():return 'skip unstarted or active '+job
        s=json.loads(f.read_text())
        if not s['stop'].startswith('model_error:'):return 'complete '+job
        if not any(key in s['stop'] for key in ['HTTPConnection','Connection aborted','502','Read timed out','Connection reset']):raise RuntimeError(s['stop'])
        assert len(json.loads((d/'trace/turns.json').read_text()))==s['steps'] if s['steps'] else True
        for retry in range(48):
            try:
                if requests.get(p.url+'/models',timeout=8).ok:break
            except requests.RequestException:pass
            time.sleep(5)
        else:raise RuntimeError('tunnel '+job)
        stamp=str(time.time_ns())
        print(time.ctime(),'RESUME',job,d.name,'after',s['steps'],'steps',flush=True)
        if s.get('rendered'):
            cache=d/'interrupted'/stamp
            cache.mkdir(parents=True,exist_ok=False)
            for fn in ['final.mp4','quality_gate.json','decoded.json','poster.jpg','reviewed_sha256.txt','sheet.jpg','video_check.txt']:
                x=d/'out'/fn
                if x.is_file():x.replace(cache/fn)
            shutil.copy(f,cache/'run_summary.json')
        f.replace(d/f'interrupted_{stamp}.json')
        try:
            if v=='rep110':sample(i)
            else:p.test(('agent',v,i))
        except RuntimeError:
            if not f.exists() or not json.loads(f.read_text())['stop'].startswith('model_error'):raise
    raise RuntimeError('retry limit '+job)
if __name__=='__main__':
    jobs=sys.argv[1:]
    assert len(set(jobs))==len(jobs)
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get('SLOTS','2'))) as ex:
        by_fut={ex.submit(run_job,job):job for job in jobs}
        errors=[]
        for fut in concurrent.futures.as_completed(by_fut):
            if fut.exception():
                print('CHECK',by_fut[fut],fut.exception(),flush=True);errors.append(by_fut[fut])
            else:print(fut.result(),flush=True)
        if errors:raise RuntimeError(errors)
