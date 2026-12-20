from pathlib import Path
import json,base64,os
os.chdir(Path(__file__).resolve().parent.parent)
t='pp-v155-C508'
p=Path('videos')/t
def load(f):return json.loads((p/f).read_text())
def uri(f,m='image/jpeg'):return 'data:'+m+';base64,'+base64.b64encode((p/f).read_bytes()).decode()
tasks=list(map(json.loads,open('tasks_200.jsonl')))
data=dict(task=next(x for x in tasks if x['task_id']==t),local=load('task.json'),plan=load('video_plan.json'),normalized=load('video_plan.normalized.json'),theme=(p/'src/theme.ts').read_text(),summary=load('run_summary.json'),steps=[],rows=[],video=uri('out/final.mp4','video/mp4'),gate=load('out/quality_gate.json'))
for n,a in enumerate(load('trace/turns.json'),1):
 op,=a['ops'];d=load(f'trace/decisions/{n:04}.json')
 for m in d['messages']+[d['target']]:m.pop('reasoning_content',None)
 data['steps'].append(dict(d=d,op=op,images=[uri('trace/'+i['snap']) for i in op.get('images',[])]))
for mode in ['agent','pipeline']:
 rows=[json.loads(l) for l in open('retrain_v2/data/'+mode+'_train.jsonl') if json.loads(l)['task']==t]
 data['rows']+=rows
assert len(data['rows'])==8
data['poster']=data['steps'][3]['images'][2]
html=Path('guide/template.html').read_text().replace('DATA_HERE',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))
Path('DeepSeek-Motion200.html').write_text(html)
