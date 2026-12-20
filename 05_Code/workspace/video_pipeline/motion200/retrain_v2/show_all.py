"""All finished Agent movies side by side. Original local MP4s, without transcoding."""
from pathlib import Path
import json,html,os,hashlib
from review import LABELS,ROOT,collect
import svg_evidence
os.chdir(ROOT)
data=collect()
names={'base':'基座','v1':'第一轮 LoRA','v2':'重训 LoRA','rep110':'重训 + 抑制重复'}
names['short']='精简提示复测'
e=html.escape
items=sorted([r for r in data['runs'] if r['mp4']],key=lambda r:(r['index'],r['variant']))
head="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Agent 原片对照 · Motion 200</title>
<style>
:root{font:15px/1.55 system-ui,"PingFang SC",sans-serif;color:#162b2a;background:#eff1ed}*{box-sizing:border-box}
body{margin:0}main{width:min(96%,1680px);margin:0 auto;padding:18px 0 36px}header,.title,nav,.row{display:flex;align-items:center;justify-content:space-between;gap:10px}header{flex-wrap:wrap;margin-bottom:14px}h1{font-size:clamp(22px,2vw,32px);margin:0;line-height:1.3;letter-spacing:-.02em}p{margin:4px 0 0;color:#55675f}a,summary{color:#04604e;text-underline-offset:4px;cursor:pointer}button{border:1px solid #aac4b8;border-radius:22px;font:inherit;padding:7px 17px;background:#ffffff;color:#18584a;cursor:pointer}button:first-child{background:#135846;color:white}nav{flex-wrap:wrap}nav a{margin-left:8px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.card{overflow:hidden;background:white;border:1px solid #dce1db;border-radius:13px;display:flex;flex-direction:column}h2{font-size:15px;line-height:1.35;margin:0}.title{padding:12px;gap:4px;flex-wrap:wrap}.title span{color:#4b655e;font-size:13px;font-weight:530}video{display:block;background:#0b0d14;width:100%;height:clamp(245px,calc(100vh - 340px),610px);object-fit:contain}
article p{font-size:14px;line-height:1.5;padding:0 12px 14px}.row{padding:10px 12px 2px;font-size:13px}.row b{color:#9d412b}.row b.ok{color:#076046}small{color:#52645f;font-size:13px}details{border-top:1px solid #ced9d2;margin-top:20px;padding:14px 0}details p{font-size:14px}footer{margin-top:15px;display:flex;justify-content:space-between;gap:16px}summary{font-weight:550}
@media(max-width:980px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}video{height:clamp(240px,45vh,520px)}}@media(max-width:590px){main{width:94%}.grid{grid-template-columns:1fr}header{align-items:flex-start}button{padding:6px 12px}nav{gap:8px}video{height:52vh}}
@media(min-width:591px) and (max-width:980px){
main{padding-top:10px}header{margin-bottom:8px;gap:7px}h1{font-size:20px}.grid{gap:8px}video{height:clamp(160px,calc(50vh - 150px),360px)}.title{padding:6px 9px}.row{padding:5px 10px 2px}article p{padding:0 9px 7px;font-size:13px;line-height:1.35}header p,nav{font-size:13px}button{padding:6px 12px}footer{margin-top:9px}
}
.separate{grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr))}.separate article{max-width:650px}.separate video{height:clamp(280px,52vh,590px)}#short{scroll-margin-top:14px}#diagnostic{margin-top:24px;padding-top:16px;border-top:1px solid #ced9d2}
#diagnostic h2{font-size:23px}#diagnostic>p{max-width:67em;margin:12px 0 20px}.proofs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.proof{padding:15px;border-radius:14px;border:1px solid #dce1db;background:white}.proof h3{margin:0 0 5px}.proof p{margin:10px 0 5px}.proof img{display:block;width:100%;height:auto}.proof .row{padding:10px 0 0}@media(max-width:810px){.proofs{grid-template-columns:1fr}}
</style></head><body><main>"""
total=len(items)
n_pass=sum(r['usable'] for r in items)
extra=data['diagnostic']['runs']
extra_clips=[r for r in extra if r['mp4']]
out=head+f"""<header><div><h1>Agent 原片对照　<small>Qwen3.5-9B</small></h1><p>正式对照 {len(data['runs'])} / 32 次　·　导出 {total} 条　·　按题成片 {n_pass} 条　｜　另有 {len(extra_clips)} 条复测原片</p></div>
<nav><button onclick="restartAll()">从头同播</button><button id="pause" onclick="toggleAll()">全部暂停</button><a href="agent_report.html">查看逐题报告 ↗</a></nav></header>
<div class="grid">"""
for r in items+extra_clips:
    if extra_clips and r is extra_clips[0]:
        out+='</div><h2 id="short" style="margin:20px 0 6px">单独复测 · 精简提示</h2><p style="margin:0 0 12px">同一权重和三个工具，每题一次。下列输出不计入上方成绩。<a href="agent_report.html#short">两题复测详情</a></p><div class="grid separate">'
    d=Path(r['workspace'])/'out'
    f=d/'final.mp4';m=r['media']
    status={'pass':'按题成片','partial':'部分完成','fail':'未达要求','pending':'待复核'}[r['outcome']]
    if m['unique_frames']==1:status='全片静止'
    out+=f"""<article class="card"><div class="title"><h2>{r['title']}</h2><span>{names[r['variant']]} · {float(m['duration']):g} 秒</span></div>
<video src="{f}" aria-label="{r['title']} {names[r['variant']]}" playsinline preload="auto" muted autoplay loop controls></video>
<div class="row"><b class="{'ok' if r['usable'] else ''}">{status}</b><a href="{f}">原片</a><a href="{d/'sheet.jpg'}">抽帧</a></div><p>{e(r['note'])}</p></article>"""
if extra_clips and Path('diagnostic/bead_color/sample.jpg').exists():
    out+="""
<article class="card" id="beads"><div class="title"><h2>串珠加载动画</h2><span>未导出 · 仅展示排错用静帧</span></div>
<a href="diagnostic/bead_color/sample.jpg"><img src="diagnostic/bead_color/sample.jpg" alt="取自修改副本的四帧。金色珠子挤成一团，进度条逐渐变长。" loading="lazy" style="display:block;width:100%"></a>
<div class="row"><b>副本只改颜色插值函数</b><a href="diagnostic/bead_color/results.json">实测数据</a><a href="diagnostic/bead_color/diff.patch">改动</a></div>
<p>原代码处理颜色时报错。副本的四帧取自 0.2 秒、1 秒、2 秒和最后一帧。珠子直径 76 像素，相邻圆心仅相距约 12 像素，12 颗珠子挤成一团。测量 10 帧，珠子上下移动最多 0.7 像素，连接线长度为 0。能明显看到的是顶端进度条。</p>
</article>"""
out+='</div>'
if extra_clips:
    out=out.replace('<nav><button','<nav><a href="agent_reel.html">全部同屏逐帧看</a><a href="#short">精简提示复测 ↓</a><button',1)
out+='<footer><small>直接播放原片，保留黑屏和静帧。</small><a href="agent_report.html#matrix">未导出原因</a><a href="#diagnostic">查看画面缺失的原因 ↓</a></footer>'
out+=svg_evidence.html()
incomplete=[f for folder in ['benchmark/agent','sampling/v2'] for f in Path(folder).glob('**/interrupted/*/final.mp4')]
if incomplete:
    out+='<details><summary>网络中断时的临时导出，单独保留，不计入结果</summary>'
    for f in incomplete:
        model='基座' if 'base' in f.parts else '重训 + 抑制重复' if 'sampling' in f.parts else f.parts[-5]
        ident=f.parts[-4]
        sha=hashlib.sha256(f.read_bytes()).hexdigest()
        same='　·　与最终文件完全相同' if any(r['media']['sha256']==sha for r in items) else ''
        out+=f'<p><a href="{f}">{model}　{ident}</a>{same}</p>'
    out+='</details>'
out+="""<script>
const players=[...document.querySelectorAll('video')],btn=document.querySelector('#pause');
function restartAll(){players.forEach(p=>{p.currentTime=0;p.play().catch(()=>{});});btn.innerText='全部暂停'}
function toggleAll(){let stop=players.some(p=>!p.paused);players.forEach(p=>stop?p.pause():p.play().catch(()=>{}));btn.innerText=stop?'全部播放':'全部暂停'}
</script></main></body></html>"""
Path('agent_videos.html').write_text(out)
print('players',len(items),'interim',len(incomplete),'prompt diagnostic',len(extra_clips))
