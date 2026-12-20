import sys,json,statistics as st,html,subprocess,os,random
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path[:0]=['../..','../../../eval']
from harness.context import resources
from run_eval import validity
tok,_=resources()
tasks=list(map(json.loads,open('tasks.jsonl')))
names={'A':'原提示','B':'简洁提示','C':'分阶段预算'}
rows={}
dump=lambda f,x:Path(f).write_text(json.dumps(x,ensure_ascii=False,indent=2))
for g in names:
 for task in tasks:
  t=task['task_id'];d=Path(g)/t;p=d/'run_summary.json';movie=d/'out/final.mp4'
  if not p.exists():continue
  s=json.loads(p.read_text())
  assert s['settings']['reasoning_effort']=='low' and s['settings']['thinking']
  cache=d/'effort.json'
  if cache.exists() and cache.stat().st_mtime>p.stat().st_mtime:
   rows[g,t]=json.loads(cache.read_text());continue
  if not movie.exists():movie=d/'out/review.mp4'
  v=validity(task,movie if movie.exists() else None)
  calls=list(map(json.loads,(d/'trace/calls.jsonl').read_text().splitlines()))
  turns=json.loads((d/'trace/turns.json').read_text()) if (d/'trace/turns.json').exists() else []
  trace=[]
  for c in calls:
   reply=c.get('reply') or {};reason=reply.get('reasoning_content') or ''
   n=len(tok.encode(reason,add_special_tokens=False).ids)
   kind='invalid'
   if 'format_error' not in c and 0<c['step']<=len(turns):
    ops=turns[c['step']-1]['ops']
    paths=[x.get('path','') for o in ops if o['tool']=='write' for x in o['args'].get('items',[]) if isinstance(x,dict)]
    kind='segment' if any('Segment_' in x for x in paths) else 'shared' if 'src/Shared.tsx' in paths else 'plan' if paths else ops[0]['tool'] if ops else 'invalid'
   trace.append(dict(step=c['step'],kind=kind,think=n,out=c['completion_tokens']))
  if v['valid']:
   subprocess.run(['ffmpeg','-loglevel','error','-threads','2','-i',str(movie),'-vf',f"fps={6/v['duration']},scale=260:180:force_original_aspect_ratio=decrease,pad=260:180:(ow-iw)/2:(oh-ih)/2,tile=3x2",'-frames:v','1','-q:v','2','-y',str(d/'strip.jpg')],check=True)
  row=dict(group=g,id=t,validity=v,accepted=s['accepted'],ok=bool(v['valid'] and s['accepted'] and s['final_verdict']=='accept'),verdict=s['final_verdict'],stop=s['stop'],steps=s['steps'],calls=len(calls),errors=s['format_errors'],tool_errors=s['tool_errors'],think=sum(z['think'] for z in trace),out=s['llm_usage']['completion_tokens'],input=s['llm_usage']['prompt_tokens'],elapsed=s['elapsed_s'],trace=trace)
  dump(cache,row);rows[g,t]=row
dump('metrics.json',list(rows.values()))
allids=[x['task_id'] for x in tasks]
common=[t for t in allids if all(rows.get((g,t),{}).get('ok') for g in names)]
def avg(a):return round(st.mean(a)) if a else 0
def score(g,ids):
 xs=[rows[g,t] for t in ids if (g,t) in rows]
 if not xs:return []
 ws=[z['think'] for r in xs for z in r['trace'] if z['kind'] in ['plan','shared','segment']]
 return [len(xs),sum(x['ok'] for x in xs),sum(x['validity']['valid'] for x in xs),avg([x['think'] for x in xs]),avg(ws),avg([x['out'] for x in xs]),avg([x['input'] for x in xs]),sum(x['errors'] for x in xs),sum(x['calls'] for x in xs),avg([x['elapsed'] for x in xs])]
h=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeepSeek · 短思考实验</title><style>body{margin:auto;padding:24px;max-width:1260px;background:#f7f6f0;color:#232c25;font:16px/1.7 system-ui}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}td,th{border-bottom:1px solid #cfcfc4;padding:8px}th{font-weight:500;background:#eae8de}a{color:#923f29}section{border-top:1px solid #bbb;margin-top:32px}article{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}video{width:100%;height:265px;background:#161616;border-radius:6px}img{width:100%}pre{white-space:pre-wrap;font-size:14px}small{display:block}summary,button{cursor:pointer}button{padding:8px 14px} @media(max-width:750px){article{grid-template-columns:1fr}}</style><h1>简洁提示能让 DeepSeek 少想多久？</h1><p>DeepSeek Flash · low · 原计划每组 20 题，已提前停止，表格只统计已完成的 8 条视频，最多 15 步。A 使用当前默认系统提示，B 追加简洁要求，C 再追加分阶段软预算。计入失败与格式重试。耗时含并发排队。思考量按 Qwen 分词估算，输入和输出取 API 计数，单位均为 token。</p>''']
for title,ids in [('全部已结束任务',allids),('三组都严格通过的同题对比',common)]:
 h.append('<h2>'+title+'</h2><div style="overflow:auto"><table><tr>'+''.join('<th>'+x+'</th>' for x in '组别 已结束 严格通过 有效视频 每题思考 每次write思考 每题输出 每题输入 格式错误总数 调用总数 平均秒'.split())+'</tr>')
 for g,name in names.items():
  a=score(g,ids);print(title,g,a)
  h.append('<tr><td>'+g+' '+name+'</td>'+''.join(f'<td>{x:,}</td>' for x in a)+'</tr>')
 h.append('</table></div>')
h.append('<p>有效视频需通过解码、画幅、时长、非空白与非静止检查。严格通过还需交付成功且审核为 ACCEPT。每次 write 按含写入的已执行回复统计，包括规划。自动检查不评审美。</p>')
for g in names:h.append(f'<details><summary>{g} · 查看完整系统提示</summary><pre>'+html.escape(Path(g+'.txt').read_text())+'</pre></details>')
h.append('<p>'+ '　'.join(f'<a href="#{t}">{i+1:02d}</a>' for i,t in enumerate(allids))+'</p>')
for i,task in enumerate(tasks):
 t=task['task_id']
 h.append(f'<section id="{t}"><h2>{i+1:02d}　{t}　<button onclick="this.closest(\'section\').querySelectorAll(\'video\').forEach(v=>{{v.currentTime=0;v.play()}})">同步播放</button></h2><p>'+html.escape(task['prompt'])+'</p><article>')
 for g,name in names.items():
  h.append(f'<div><b>{g} · {name}</b>')
  if (g,t) in rows:
   r=rows[g,t];p=f'{g}/{t}'
   h.append(f'''<small>{'通过' if r['ok'] else r['verdict']+' / '+r['stop']} · {r['steps']} 步 · {r['think']:,} 思考 · {r['out']:,} 输出</small>''')
   video='final.mp4' if Path(p+'/out/final.mp4').exists() else 'review.mp4'
   if Path(p+'/out/'+video).exists():h.append(f'<video muted controls playsinline preload="none" src="{p}/out/{video}"></video>')
   if Path(p+'/strip.jpg').exists():h.append(f'<a href="{p}/strip.jpg"><img loading="lazy" src="{p}/strip.jpg"></a>')
   h.append(f'<a href="{p}/effort.json">逐步用量</a>　<a href="{p}/run_summary.json">验收记录</a>')
  else:h.append('<p>已停止，未计入成片对比</p>')
  h.append('</div>')
 h.append('</article></section>')
Path('index.html').write_text(''.join(h)+'</html>')
