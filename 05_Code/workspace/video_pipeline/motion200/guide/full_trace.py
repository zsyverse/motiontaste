import os,json,html
from pathlib import Path
os.chdir(Path(__file__).resolve().parent.parent)
name='pp-v155-C508'
root=Path('videos')/name
def load(f):return json.loads((root/f).read_text())
def esc(o):return html.escape(o if isinstance(o,str) else json.dumps(o,ensure_ascii=False,indent=2))
page=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>好事将近 · 完整轨迹 · pp-v155-C508</title><style>
body{margin:auto;max-width:1120px;padding:0 4% 70px;background:#f8f6ef;color:#242922;font:16px/1.7 system-ui}nav{position:sticky;top:0;background:#f8f6effa;padding:15px 0;overflow:auto;white-space:nowrap;border-bottom:1px solid #ccc}a,h2{color:#983621}a{margin-right:18px}h2,h3{scroll-margin-top:75px}h2{border-top:2px solid;padding-top:20px;margin-top:44px}pre{padding:18px;background:white;white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.65 Menlo,monospace;border-radius:9px;border:1px solid #dedcd4}pre.code{background:#202922;color:#f0f3ed}pre.result{background:#ebe8d6}video{width:min(100%,420px)}.shots{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}img{width:100%}small{color:#786e5d}h1{line-height:1.3}</style>
<nav><a href="#start">任务与工具</a>''']
def add(s):page.append(s)
def block(title,v,cls=''):add(f'<h4>{esc(title)}</h4><pre class="{cls}">{esc(v)}</pre>')
def link(file,title):return f'<a href="{root}/{file}">{title}</a>'
turns=load('trace/turns.json');calls=list(map(json.loads,(root/'trace/calls.jsonl').read_text().splitlines()))
assert len(calls)==len(turns)==5
for i,t in enumerate(turns,1):add(f'<a href="#r{i}">{i} · {t["ops"][0]["tool"]}</a>')
add('<a href="#end">复验与成片</a></nav><h1 id="start">好事将近 · 完整轨迹</h1><small>pp-v155-C508　 /　DeepSeek Flash Low　 /　5 次调用　 /　16 张历史截图</small><p>按实际执行顺序展开。各轮输入包含当时保留的历史，会与前文重复。所有图片引用均相对 trace 目录，每轮反馈下方可查看对应原图。代码与参数已解码换行，原始文件可直接打开。</p>')
for f in ['calls.jsonl','turns.json','agent.json','steps.jsonl']:add(link('trace/'+f,f))
block('原始题目',next(x for x in map(json.loads,open('tasks_200.jsonl')) if x['task_id']==name))
block('运行任务',load('task.json'));block('上下文设置',load('trace/context.json'));block('工具定义',load('trace/agent.json')['tools'])
for i,(t,c) in enumerate(zip(turns,calls),1):
 f=f'trace/decisions/{i:04}.json';d=load(f);op=t['ops'][0]; assert i==c['step']==d['step']
 add(f'<h2 id="r{i}">第 {i} 轮 · {op["tool"]}　{["REJECT","REVIEW","ACCEPT","ACCEPT","FINISHED"][i-1]}</h2>')
 add(link(f,'本轮原始决策 JSON')+f'<a href="#a{i}">跳到模型回复</a><a href="#o{i}">跳到执行反馈</a>')
 block('调用统计',{k:v for k,v in c.items() if k!='reply'})
 add('<h3>01　动作前的完整输入</h3>')
 for j,m in enumerate(d['messages'],1):
  block(str(j)+' · '+m['role'],m['content'] if isinstance(m['content'],str) else m['content'])
  extra={k:v for k,v in m.items() if k not in ('role','content')}
  if extra:block('消息附加字段',extra)
 add(f'<h3 id="a{i}">02　模型回复与完整工具参数</h3>')
 for k,v in c['reply'].items():
  if k!='tool_calls':block(k,v)
 for tc in c['reply']['tool_calls']:
  fn=tc['function'];args=fn['arguments'];args=json.loads(args) if isinstance(args,str) else args
  assert args==op['args']
  block('调用标识',{**{k:v for k,v in tc.items() if k!='function'},'name':fn['name']})
  if 'items' in args:
   for j,item in enumerate(args['items'],1):
    for key,v in item.items():
     if key!='path':block(f"{j} / {len(args['items'])}　{item['path']}　·　{key}",v,'code')
  else:block('参数',args)
 add(f'<h3 id="o{i}">03　执行反馈</h3>')
 block('工具返回值',{k:v for k,v in op.items() if k not in ('tool','args')},'result')
 if op.get('images'):
  add('<div class="shots">')
  for im in op['images']:
   path=root/'trace'/im['snap'];assert path.is_file()
   add(f'<div><a href="{path}"><img src="{path}"></a><small>{Path(im["path"]).name}</small></div>')
  add('</div>')
add(f'<h2 id="end">最终复验与成片</h2><video controls preload="metadata" src="{root}/out/final.mp4"></video>')
for f in ['run_summary.json','out/quality_gate.json','video_plan.json','src/Shared.tsx','src/Segment_1.tsx']:block(f,(root/f).read_text())
add('</html>')
out=Path('trajectory-full.html');out.write_text('\n'.join(page));print(out.resolve(),out.stat().st_size)
