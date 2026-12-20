import json,subprocess,collections,statistics,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
tasks=list(map(json.loads,open('../../work/pilot200/tasks_200.jsonl')))
summary=[]
for t in tasks:
 d=Path('videos')/t['task_id']
 if not (d/'run_summary.json').exists():continue
 r=json.loads((d/'run_summary.json').read_text())
 if not r['accepted']:continue
 c=t['canvas']
 meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,avg_frame_rate,codec_name','-of','json',d/'out/final.mp4']))['streams'][0]
 correct=meta['width']==c['width'] and meta['height']==c['height'] and int(meta['nb_frames'])==c['durationInFrames'] and meta['avg_frame_rate']=='30/1'
 summary.append(dict(id=d.name,video_ok=correct,verdict=r['final_verdict'],steps=r['steps'],tools=sum(r['tool_counts'].values()),calls=r['model_calls'],flags=r['exclusions'],**r['llm_usage'],**meta))
Path('inspect.json').write_text(json.dumps(summary,indent=1))
print('videos',len(summary),'wrong_format',[t['id'] for t in summary if not t['video_ok']])
print(collections.Counter(s['verdict'] for s in summary),sum(not s['flags'] for s in summary))
for key in ['steps','tools','calls','prompt_tokens','completion_tokens']:
 a=[s[key] for s in summary]
 print(key,round(statistics.mean(a),2),statistics.median(a),min(a),max(a))
split=json.loads(Path('split.json').read_text())
for m in ['agent','pipeline']:
 for part in ('train','val'):
    rows=[r for t in split[part] for r in json.loads(Path('pack',t+'.json').read_text())[m] if r['n']<=split['max_len']]
    print(m,part,len(rows),sum(r['n'] for r in rows),collections.Counter(r['kind'] for r in rows).most_common(4))
