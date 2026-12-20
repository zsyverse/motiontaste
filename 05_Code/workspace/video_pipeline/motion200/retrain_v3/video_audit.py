"""Validate independent motion tasks, settings, model responses and every decoded frame."""
from pathlib import Path
from fractions import Fraction
import hashlib, json, subprocess, statistics, sys, csv, argparse
from collections import Counter
HERE=Path(__file__).resolve().parent
MOTION=HERE.parent
PIPE=MOTION.parent
sys.path.insert(0,str(PIPE))
from harness.context import resources
MODELS=('qwen-base','qwen-archive','qwen-short')
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tasks():
    held=lines(MOTION/'eval_tasks.jsonl')
    assert len(held)==len({t['task_id'] for t in held})==4
    for corpus in [MOTION,PIPE/'archive_motion200_20261218']:
        db=lines(corpus/'tasks_200.jsonl')
        assert len(db)==200
        for field in ['task_id','prompt']:
            assert not {t[field] for t in held}&{t[field] for t in db}
        assert not {s for t in held for s in t['meta']['source_ids']}&{s for t in db for s in t['meta']['source_ids']}
    return {t['task_id']:t for t in held}
def inspect(path,c):
    output=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,r_frame_rate,nb_frames,duration,codec_name','-of','json',str(path)])
    metadata=json.loads(output)['streams'][0]
    assert metadata['width']==c['width'] and metadata['height']==c['height']
    assert Fraction(metadata['r_frame_rate'])==c['fps'] and int(metadata['nb_frames'])==c['durationInFrames']
    assert abs(float(metadata['duration'])-c['durationInFrames']/c['fps'])<0.02
    # Decode fully, check timing/format without inferring content correctness.
    output=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(path),'-an','-vf',
        'scale=120:120:flags=area,format=gray','-f','framemd5','-'])
    hashes=[ln.rsplit(b',',1)[-1].strip() for ln in output.splitlines() if ln and not ln.startswith(b'#')]
    assert len(hashes)==c['durationInFrames']
    return {**metadata,'sha256':sha(path),'bytes':path.stat().st_size,'decoded_frames':len(hashes),'distinct_small_frames':len(set(hashes))}
def run(partial=False):
    held=tasks()
    tok,_=resources()
    settings=[]
    check=read(HERE/'inference_check.json')
    assert set(check['distribution_hashes'])==set(MODELS) and len(set(check['distribution_hashes'].values()))==3
    comp=read(HERE/'comparison.json') if (HERE/'comparison.json').is_file() else {}
    rows=[];report={'models':{},'files':{},'inference_check':check,'tasks_sha256':sha(MOTION/'eval_tasks.jsonl')}
    for model in MODELS:
        local=[]
        for tid,task in held.items():
            d=HERE/'paired'/model/tid
            p=d/'run_summary.json'
            if partial and not p.exists():continue
            s=read(p)
            assert s['model']==model and s['prompt']==task['prompt']
            assert s['settings']['thinking'] and s['settings']['reasoning_style']=='short'
            assert s['settings']['max_steps']==15 and s['settings']['seed']==1217
            settings.append(s['settings'])
            calls=lines(d/'trace/calls.jsonl') if (d/'trace/calls.jsonl').exists() else []
            counts=[len(tok.encode((r.get('reply') or {}).get('reasoning_content') or '',add_special_tokens=False).ids) for r in calls]
            assert len(counts)==s['model_calls']
            for k in ['prompt_tokens','completion_tokens']:
                assert sum(c[k] for c in calls)==s['llm_usage'][k]
            assert not s['stop'].startswith('model_error'),(model,tid,'service error')
            turns=read(d/'trace/turns.json') if (d/'trace/turns.json').is_file() else []
            ops=[op for step in turns for op in step['ops']]
            any_segment=any(x.stat().st_size>0 for x in (d/'src').glob('Segment_*.tsx'))
            any_preview=any(op.get('images') for op in ops)
            accepted_preview=any('verdict: ACCEPT' in str(op.get('result',''))[:200] for op in ops)
            finish=any(o['tool']=='finish' for o in ops)
            error_kinds=Counter(c['error_kind'] for c in calls if c.get('error_kind'))
            missing=[c for c in calls if c.get('error_kind')=='missing_call']
            tool_inside_thought=[c for c in missing if '<tool_call>' in ((c.get('reply') or {}).get('reasoning_content') or '')]
            valid_thought=[n for n,c in zip(counts,calls) if not c.get('error_kind')]
            assert sum(error_kinds.values())==s['format_errors']
            passed=bool(s['accepted'] and s['final_verdict']=='accept')
            row=dict(model=model,task=tid,stop=s['stop'],technical_pass=passed,rendered=s['rendered'],
                verdict=s['final_verdict'],steps=s['steps'],calls=len(calls),format_errors=s['format_errors'],
                wrote_segment=any_segment,previewed=any_preview,preview_accepted=accepted_preview,called_finish=finish,
                tool_errors=s['tool_errors'],thought_calls=sum(n>0 for n in counts),thought_tokens=sum(counts),
                largest_thought=max(counts,default=0),missing_call=len(missing),
                inside_thought=len(tool_inside_thought),parsed_thought_tokens=sum(valid_thought),
                valid_format_calls=len(valid_thought),**s['llm_usage'])
            if not partial or model in comp:
                c=comp[model]['tasks'][tid]
                assert c['reasoning_tokens']==row['thought_tokens'] and c['accepted']==passed and c['rendered']==s['rendered']
            if s['rendered']:
                video=(d/s['artifact']).resolve()
                assert video.is_relative_to(d.resolve()) and video.is_file()
                rec=inspect(video,task['canvas'])
                rel=str(video.relative_to(MOTION))
                report['files'][rel]=rec
                row.update(video=rel,frames=rec['decoded_frames'],unique_frames=rec['distinct_small_frames'])
            else:row.update(video='',frames=0,unique_frames=0)
            rows.append(row)
            local.append(row)
        if not local:continue
        totals={k:sum(r[k] for r in local) for k in ['technical_pass','rendered','calls','steps','format_errors','tool_errors',
            'thought_calls','thought_tokens','prompt_tokens','completion_tokens','missing_call',
            'inside_thought','valid_format_calls','parsed_thought_tokens','wrote_segment','previewed','preview_accepted','called_finish']}
        totals.update(tasks=len(local),median_thought=statistics.median(r['thought_tokens'] for r in local),
                      median_output=statistics.median(r['completion_tokens'] for r in local))
        totals['parsed_thought_per_call']=totals['parsed_thought_tokens']/max(1,totals['valid_format_calls'])
        totals['format_valid_rate']=totals['valid_format_calls']/max(1,totals['calls'])
        report['models'][model]=totals
        print(model,totals)
    if not settings and partial:return
    assert all(x==settings[0] for x in settings)
    report['settings']=settings[0]
    if partial:return
    assert len(rows)==12 and len(report['files'])==sum(r['rendered'] for r in rows)
    assert len({rec['sha256'] for rec in report['files'].values()})==len(report['files'])
    with (HERE/'video_runs.csv').open('w',encoding='utf-8-sig',newline='') as out:
        wr=csv.DictWriter(out,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    (HERE/'video_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    opt=parser.parse_args();run(opt.partial)
