import json,html,statistics,time
from pathlib import Path
import csv
labels={t['task_id']:t['video_type_name'] for t in csv.DictReader(open('../../dataset/split_index.tsv'),delimiter='\t')}
tasks=list(map(json.loads,open('../../work/pilot200/tasks_200.jsonl')))
def make():
    rows=[]
    for i,t in enumerate(tasks):
        d=Path('videos')/t['task_id']
        f=d/'run_summary.json'
        if f.exists() and (d/'out/final.mp4').exists():
            s=json.loads(f.read_text())
            if s['accepted']: rows.append((f.stat().st_mtime,i,t,d,s))
    if not rows:return
    avg=statistics.mean(s['steps'] for *_,s in rows)
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Motion 200 · 教师视频</title>
    <style>body{{margin:4vw auto;width:92%;max-width:1450px;background:#111518;color:#f1eee6;font:16px system-ui}}h1{{font-size:clamp(36px,6vw,74px);margin:.22em 0}}main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr));gap:22px}}video{{width:100%;background:#090b0c;aspect-ratio:4/3;object-fit:contain}}a,summary,p{{color:#abdbb6}}select{{background:#223332;color:white;border:0;padding:12px;font-size:16px;margin:12px 0 26px}}details{{line-height:1.65}}article{{margin-bottom:16px}}summary{{cursor:pointer}}h3{{margin:.6em 0}}small{{color:#b6b7b8}}</style>
    <header><p>REMOTION　/　DEEPSEEK FLASH　/　LOW</p><h1>教师视频　{len(rows)} / 200</h1>每条平均 {avg:.1f} 步　·　仅展示已通过成片验收的任务　·　{time.strftime('%m-%d %H:%M')} 更新</header>
    <select onchange="document.querySelectorAll('article').forEach(a=>a.hidden=!!this.value&&a.dataset.group!==this.value)"><option value="">所有类别</option>'''+''.join('<option>'+n+'</option>' for n in sorted({labels[t['task_id']] for _,_,t,_,_ in rows}))+'</select><main>'
    for _,i,t,d,s in sorted(rows,reverse=True):
        label=labels[t['task_id']]
        pics=sorted((d/'out/audit').glob('frame_*.jpeg'))
        poster=f'poster="{pics[len(pics)//2]}"' if pics else ''
        page+=f'''<article data-group="{label}"><video controls playsinline preload="none" {poster} src="{d}/out/final.mp4"></video><h3>{i+1:03}　{label}</h3><small>{s['duration_s']} 秒　·　{s['steps']} 步　·　{s['model_calls']} 次调用　·　{s['final_verdict']}</small><details><summary>原题与记录</summary>{html.escape(t['prompt'])}<p><a href="{d}/out/final.mp4">成片</a>　<a href="{d}/run_summary.json">验收报告</a></p></details></article>'''
    page+='''</main><script>for(const v of document.querySelectorAll('video'))v.onplay=()=>document.querySelectorAll('video').forEach(u=>{if(u!==v)u.pause()})</script></html>'''
    Path('gallery.tmp').write_text(page)
    Path('gallery.tmp').replace('gallery.html')
while True:
    try:make()
    except (ValueError,FileNotFoundError):pass
    if Path('launched').exists():break
    time.sleep(90)
