from pathlib import Path
import subprocess,time,sys,os,re,json
os.chdir(Path(__file__).parent)
def progress(verbose=False):
    allruns=sorted(Path('benchmark/agent').glob('*/*/log.txt'))
    log=Path('agent_eval.log').read_text(errors='replace')
    v2=total=0
    if verbose:print(time.ctime(),flush=True)
    error='ERROR ' in log[-2500:] or 'Traceback (' in log[-1500:]
    for f in allruns:
        status=f.parent/'run_summary.json'
        result=''
        if status.exists():
            try:q=json.loads(status.read_text())
            except ValueError:continue
            result=str(q.get('stop'))+' '+str(q.get('final_verdict'))+(' rendered' if q.get('rendered') else '')
            total+=1
            if f.parts[2]=='v2':v2+=1
        else:result=(f.read_text(errors='replace').splitlines() or ['just started'])[-1][:96]
        if verbose:
            d=f.parent
            code=[p.stem for p in (d/'src').glob('Segment*.tsx')]
            view=len(list((d/'out/audit').glob('frame*jpeg')))
            trace=d/'trace/calls.jsonl'
            calls=trace.read_text().splitlines() if trace.exists() else []
            try:cap=sum(json.loads(x)['completion_tokens']>=16384 for x in calls)
            except Exception:cap=-1
            print(str(f.parts[2:4]),'files',len(code),'frames',view,'cap',cap,'/',len(calls),result)
    if verbose:print('v2 done',v2,'all new runs',total,'\n'+log[-440:])
    return v2,total,error,len(allruns)
if __name__=='__main__':
    if len(sys.argv)>1:
        until=time.monotonic()+float(sys.argv[2])
        while time.monotonic()<until:
            v2,total,error,launched=progress()
            if error or (sys.argv[1]=='start' and launched) or (sys.argv[1]!='start' and (total if sys.argv[1][0]=='t' else v2)>=int(sys.argv[1].lstrip('t'))):break
            if subprocess.run(['tmux','has-session','-t','=motionv2-eval'],stderr=subprocess.DEVNULL).returncode:break
            time.sleep(12)
    progress(True)
