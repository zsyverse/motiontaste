"""Assemble measurements from previous runs and new jobs, then verify MP4s exactly once."""
from pathlib import Path
from collections import Counter
import json,os,subprocess,hashlib
os.chdir(Path(__file__).resolve().parent)
read=lambda p:json.loads(Path(p).read_text())
def verify(f,canvas):
    key=hashlib.sha256(f.read_bytes()).hexdigest()
    p=f.parent/'decoded.json'
    if p.exists() and read(p).get('sha256')==key and 'unique_frames' in read(p):return read(p)
    probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,r_frame_rate,duration,codec_name','-of','json',str(f)])
    stream=json.loads(probe)['streams'][0]
    digests=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(f),'-map','0:v:0','-f','framemd5','-'],text=True)
    frames=[line.rsplit(',',1)[-1].strip() for line in digests.splitlines() if line and not line.startswith('#')]
    assert len(frames)==int(stream['nb_frames'])
    stream['unique_frames']=len(set(frames))
    ratio=[int(x) for x in stream['r_frame_rate'].split('/')]
    stream.update(sha256=key,exact=stream['width']==canvas['width'] and stream['height']==canvas['height'] and int(stream['nb_frames'])==canvas['durationInFrames'] and ratio[0]==canvas['fps']*ratio[1])
    p.write_text(json.dumps(stream,indent=2))
    return stream
def breakdown(rows):
    def total(k):return sum(int(r.get(k) or 0) for r in rows)
    return {'trials':len(rows),'first_plan':total('plan_first'),'segment':total('has_segment'),'frame_preview':sum(bool(r['frames']) for r in rows),'rendered':total('rendered'),'success':total('success'),'static':sum(r.get('media',{}).get('unique_frames')==1 for r in rows),'accept':sum(r['success'] and r['verdict']=='accept' for r in rows),'review':sum(r['success'] and r['verdict']=='review' for r in rows),'containers_exact':sum(bool(r.get('media',{}).get('exact')) for r in rows),'output_tokens':sum((r.get('usage') or {}).get('completion_tokens',0) for r in rows),'input_tokens':sum((r.get('usage') or {}).get('prompt_tokens',0) for r in rows),'usage_available':sum(bool(r.get('usage')) for r in rows),'agent_limit':total('limit'),'agent_calls':total('calls'),'edits':total('edits'),'edits_applied':total('edits_applied')}
def aggregate():
    tasks={t['task_id']:t for t in map(json.loads,open('eval_tasks.jsonl'))}
    rows=read('agent_comparison.json')
    keys={(r['task'],r['mode'],r['variant']) for r in rows}
    assert len(keys)==len(rows)
    results={}
    for r in rows:
        p=Path(r['workspace'])
        if r['rendered']:
            f=p/'out/final.mp4'
            assert f.exists()
            r['media']=verify(f,tasks[r['task']]['canvas'])
        s=read(p/'run_summary.json')
        g=s.get('gate') or {}
        reasons=g.get('hard') or g.get('reasons') or []
        r['issue']=(s.get('verification') or (str(reasons[0]) if reasons else '') or s.get('stage',''))[:400]
    for mode in ['agent']:
        results[mode]={}
        for v in ['base','v1','v2']:
            group=[r for r in rows if r['variant']==v and r['mode']==mode]
            results[mode][v]={name:breakdown([r for r in group if name=='all' or r['sample']==name]) for name in ['all','original','extra']}
            print(mode,v,results[mode][v]['all'])
    Path('agent_benchmark_summary.json').write_text(json.dumps(dict(summary=results,runs=rows),ensure_ascii=False,indent=2))
    return results,rows
if __name__=='__main__':aggregate()
