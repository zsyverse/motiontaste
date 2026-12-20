from pathlib import Path
from html import escape
import json,os
os.chdir(Path(__file__).resolve().parent)
tasks=[json.loads(x) for x in Path('eval_tasks.jsonl').read_text().splitlines()]
data=json.loads(Path('benchmark_base_lora.json').read_text())
lookup={(r['task'],r['mode'],r['variant']):r for r in data}
assert len(lookup)==16
notes=json.loads(Path('notes.json').read_text())
out=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Motion 200 · Qwen3.5-9B 双模式实验</title>
<style>
body{background:#101619;color:#ecefe8;font:16px/1.65 system-ui;margin:5vw auto;width:91%;max-width:1200px}
h1{font-size:clamp(36px,6vw,72px);letter-spacing:-.04em;line-height:1.1;margin:18px 0}h2{margin:2em 0 0}small,p{color:#b2c0c4}
a,em,header{color:#8de7c3;font-style:normal}a{text-underline-offset:4px;margin-right:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(250px,100%),1fr));gap:12px}
article{padding:18px;border:1px solid #354347;border-radius:14px;background:#172124;overflow-wrap:anywhere}
b{font-size:24px;display:block}strong{color:#ffb592}video{display:block;width:100%;max-height:340px;margin:14px auto;background:black}
section{padding-top:20px;margin-top:32px;border-top:1px solid #354347}footer{margin:54px 0}
</style><header>MOTION 200　 /　 QWEN3.5-9B　 /　 2026.12.18</header>
<h1>从代码到成片</h1><p>两套 LoRA · 三张 RTX 3090 · 177 道训练题 · 20 道验证题 · 4 道独立文生视频题</p>
<nav><a href="gallery.html">浏览 200 条教师视频 ↗</a><a href="Motion200-data.zip">训练数据包</a><a href="DATA.md">数据说明</a><a href="benchmark_base_lora.json">评测明细</a></nav>
<h2>端到端通过数</h2><p>左侧为原始模型，右侧为对应模式的 LoRA。每道题各跑一次，关闭思考。</p><div class="grid">''']
modes={'agent':'Agent','pipeline':'Pipeline'}
for m,label in modes.items():
 a,b=[sum(r['success'] for r in data if r['mode']==m and r['variant']==v) for v in ('base','lora')]
 d=json.loads(Path(f'results/{m}/metrics.json').read_text())
 x,y=d['base_nll'],d['lora_nll']
 out.append(f'''<article><header>{label}</header><b>{a} / 4　→　{b} / 4</b>
 验证损失 {x:.3f} → {y:.3f}　<em>↓ {100*(1-y/x):.1f}%</em><br>
 <small>{d["training_rows"]} 条训练样本 · {d["eval_rows"]} 条验证样本</small><p><a href="Qwen3.5-9B-{m}-LoRA.zip">下载 {label} 权重</a><a href="results/{m}/metrics.json">指标</a></p></article>''')
out.append('''</div><p>验证损失衡量给定正确历史时预测目标文本的能力。Agent 学习下一步工具操作，Pipeline 学习规划、公共组件和分段代码，损失只适合在各自模式内比较。训练使用 NF4 量化基座，LoRA 秩 16，单轮训练。生成使用 BF16 基座。</p>
<h2>为什么没有交付成片？</h2>
<p>Agent 微调后 4 题中 3 题缺少分段文件。达到单次输出上限的调用从 11/60 增至 27/57，累计输出从 259,426 增到 482,802 tokens。原始模型触顶集中在印刷展题。建议先针对重复生成、分段写入和错误恢复补数据，再扩大训练规模。</p>
<p>Pipeline 微调后 3 题有检查帧，均因关键文字未达标被拒，另 1 题插值报错。建议在训练样本中加入文字出现时间、清晰度和数字终值的修复示例。</p>
<h2>逐题复核</h2><p>Agent 最多 15 步，按框架验收记录计分。Pipeline 最多两轮修改，按最终渲染成功计分。通过只代表技术检查结果。四道短题不足以判断整体画面质量。</p>''')
for t,title in zip(tasks,['Orbit Leads 雷达面板','数据通道扩容','自行车赛倒计时','印刷展倒计时海报']):
 k=t['task_id']
 out.append(f'<section><small>{k}　/　{t["canvas"]["durationInFrames"]//30} 秒</small><h3>{title}</h3><p>{escape(t["prompt"])}</p><div class="grid">')
 for m,label in modes.items():
  for v,name in [('base','基座'),('lora','LoRA')]:
   r=lookup[k,m,v]
   p=Path('benchmark')/m/v/k
   s='<em>通过</em>' if r['success'] else '<strong>未通过</strong>'
   out.append(f'<article>{label} · {name}<b>{s}</b>')
   if r['rendered']:
    file,=p.rglob('*.mp4')
    out.append(f'<video controls playsinline preload="metadata" src="{file}"></video>')
   out.append(f'<p>{escape(notes[m+"/"+v+"/"+k])}</p>')
   frames=sorted((p/'out/audit').glob('frame_*.jpeg'))
   if frames and not r["rendered"]:
    out.append('<small>检查帧 · 点击放大</small><div style="display:flex;gap:2%;align-items:center">'+''.join(f'<a style="width:32%;margin:0" href="{f}"><img width="100%" src="{f}" alt="{f.stem}"></a>' for f in [frames[round((len(frames)-1)*i)] for i in (.2,.55,.9)])+'</div>')
   if r['usage']:
    out.append(f'<p><small>累计输入 {r["usage"]["prompt_tokens"]:,}<br>累计输出 {r["usage"]["completion_tokens"]:,} tokens</small></p>')
   if m=='agent':
    calls=[json.loads(l) for l in (p/'trace/calls.jsonl').read_text().splitlines()]
    hits=sum(c['completion_tokens']>=16384 for c in calls)
    out.append(f'<small>{hits} / {len(calls)} 次调用输出达到 16,384 tokens</small><br>')
   if r['steps']:out.append(f'<small>{r["steps"]} 步</small>　')
   out.append(f'<a href="{p}/run_summary.json">详情</a><a href="{p}/log.txt">日志</a></article>')
 out.append('</div></section>')
Path('report.html').write_text(''.join(out)+'<footer>教师视频中 199 条自动通过，1 条待复核。因字号、帧数和训练长度各排除 1 题。其余按题号划分，两组共享相同题目。</footer></html>')
