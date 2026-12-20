from pathlib import Path
import time, json,sys,os
os.chdir(Path(__file__).resolve().parent)
def measure():
    result=[]
    new_video=[]
    interrupted=[]
    for folder in ['benchmark/agent/base','benchmark/agent/v1','benchmark/agent/v2','sampling/v2','prompt_test']:
        root=Path(folder)
        for f in sorted(root.glob('*/log.txt')):
            d=f.parent
            p=d/'run_summary.json'
            try:r=json.loads(p.read_text()) if p.exists() else {}
            except ValueError:r={}
            if r.get('stop','').startswith('model_error'):
                interrupted.append(d)
                r={'stop':'queued'}
            if r.get('rendered') and not (d/'out/decoded.json').exists():new_video.append(d)
            try:turns=json.loads((d/'trace/turns.json').read_text())
            except (ValueError,FileNotFoundError):turns=[]
            calls=d/'trace/calls.jsonl'
            hits=calls.read_text().count('"completion_tokens": 16384') if calls.exists() else 0
            if not r and not turns and 'KeyboardInterrupt' in f.read_text()[-50:]:continue
            result.append((folder,d.name,len(turns),hits,int((d/'src/Segment_1.tsx').is_file()),len(list((d/'out/audit').glob('frame*jpeg'))),r.get('stop','working')[:30],int(r.get('rendered',False)),int(r.get('accepted',False))))
    return result,interrupted,new_video
def watch(minimum,timeout):
    end=time.monotonic()+timeout
    errors0={d:(d/'run_summary.json').stat().st_mtime_ns for d in measure()[1] if (d/'run_summary.json').is_file()}
    watch=['agent_eval.log','repeat.log','recovery.log','extra_recovery.log','remaining_rep.log','compact.log']
    offsets={p:Path(p).stat().st_size if Path(p).exists() else 0 for p in watch}
    while True:
        rows,interrupt,vid=measure()
        error_new=any((d/'run_summary.json').is_file() and (d/'run_summary.json').stat().st_mtime_ns!=errors0.get(d) for d in interrupt)
        if error_new or vid or sum(r[6] not in ('working','queued') for r in rows)>=minimum or time.monotonic()>=end:break
        if any('Traceback (' in Path(p).read_text()[n:] or 'CHECK ' in Path(p).read_text()[n:] for p,n in offsets.items() if Path(p).is_file()):break
        time.sleep(12)
    print(time.ctime(), 'interrupted',len(interrupt),'videos to inspect',vid)
    for row in rows:
        print(*row)
if __name__=='__main__':watch(int(sys.argv[1]) if len(sys.argv)>1 else 0,int(sys.argv[2]) if len(sys.argv)>2 else 0)
