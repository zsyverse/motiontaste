"""Copy the verified MP4 bitstreams into a portable, local-only synchronized comparison page."""
import html, json, re, hashlib, base64, sys
from pathlib import Path
from review import ROOT,TASKS,TITLES,LABELS
from html.parser import HTMLParser
q=json.loads((ROOT/'film_results.json').read_text())
assert q['diagnostic']['complete']
if '--final' in sys.argv:assert q['complete']
names=dict(LABELS,short='精简提示复测')
order=list(names)
clips=[r for r in q['runs']+q['diagnostic']['runs'] if r['mp4']]
clips.sort(key=lambda r:(r['index'],order.index(r['variant'])))
assert all(r['outcome']!='pending' for r in clips)
e=html.escape
body=[]
index={}
def uri(path,mime):
    return 'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()
for i,r in enumerate(clips,1):
    d=Path(r['workspace'])/'out'; raw=d/'final.mp4'; meta=r['media']
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==meta['sha256']
    index[r['variant'],r['index']]=i
    status={'pass':'按题成片','partial':'部分完成','fail':'未按题完成'}[r['outcome']]
    if meta['unique_frames']==1:status='全片静止'
    note=e(r['note'])
    title=e(r['title'])
    cut=float(meta['duration'])
    body.append(f'''<article id="v{i}" class="{'separate' if r['variant']=='short' else ''}" data-moves="{int(r['motion'])}">
<header><b>{title}</b><span>{e(names[r['variant']])}</span></header>
<video muted preload="auto" playsinline aria-label="{e(names[r['variant']])} {title}" poster="{uri(d/'poster.jpg','image/jpeg')}" src="{uri(raw,'video/mp4')}" data-end="{cut:.3f}"></video>
<section><div class="line"><strong>{status}</strong><span>{cut:g} 秒　·　{meta['nb_frames']} 帧</span></div>
<p>{note}</p></section><footer><button type="button" data-zoom="{i}">全屏</button><a data-save="{i}" download="{r['task']}-{r['variant']}.mp4">保存原片</a></footer></article>''')
summary=q['diagnostic']['summary']
passed=sum(r['usable'] for r in q['runs'])
count=sum(r['mp4'] for r in q['runs'])
status=f"正式对照已结束 {len(q['runs'])} / 32 次，导出 {count} 条，按题成片 {passed} 条。单独复测 2 次，导出 {summary['exported']} 条，按题成片 {summary['usable']} 条。"
text="""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Agent 全部原片 · 同步看画面</title><style>
:root{font:15px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#172e2c;background:#f1f3ef;font-variant-numeric:tabular-nums}
*{box-sizing:border-box}body{margin:0 auto;padding:20px clamp(12px,2vw,48px) 36px;max-width:1980px}
h1,h2,p{margin:0}h1{font-size:clamp(21px,2vw,32px);font-weight:670;letter-spacing:-.02em}
h1 small{font-size:14px;font-weight:500;color:#52685e}h2{font-size:21px;margin:16px 0 6px}
.top,.line,nav,article header,footer,aside{display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:space-between}
p{color:#465c53}button,a{font:inherit;cursor:pointer;border-radius:8px;border:1px solid #c6d5cb;background:#fcfffd;color:#09503f;line-height:1.2;padding:9px 14px;text-decoration:none}
button:hover,a:hover{background:#e0efe7}button:focus-visible,a:focus-visible{outline:3px solid #c89a51}
button#toggle{background:#105746;color:white}button[aria-pressed=true]{background:#d5ecdb;border-color:#17735d}
nav{gap:8px}aside{flex-wrap:nowrap;margin:12px 0;gap:10px}aside button{font-size:13px;padding:5px 10px;white-space:nowrap}input{flex:1;min-width:40px;accent-color:#0f614e;cursor:pointer}output{width:9em;font-size:13px;text-align:right;color:#304e46;white-space:nowrap}
main{display:grid;grid-template-columns:repeat(var(--columns),minmax(0,1fr));align-items:stretch;gap:12px}
article{background:#fff;border:1px solid #dae2da;border-radius:13px;display:flex;flex-direction:column;overflow:hidden}
article.separate{border-color:#c2a374}article.separate header{background:#fbf1df}article[hidden]{display:none}
article header{align-items:flex-start;gap:1px;flex-direction:column;padding:9px 13px}
article header span,.line span{font-size:13px;color:#596f65}article strong{font-size:14px;color:#923620}
article .line{gap:3px}video{display:block;width:100%;background:#080d17;object-fit:contain;cursor:pointer;height:clamp(225px,min(33vw,calc(100vh - 393px)),620px)}
video:fullscreen{height:100%;width:100%;object-fit:contain}
article section{padding:10px 13px 0;flex:1}article p{font-size:14px;line-height:1.52;margin:6px 0}
footer{gap:4px;padding:0 10px 8px}footer a,footer button{border:0;padding:5px 3px;color:#00614a;font-size:13px;text-decoration:underline;text-underline-offset:3px}
details{margin-top:14px;border-top:1px solid #cbd6cf;padding-top:12px}summary{cursor:pointer;color:#0a5a48;font-weight:600}summary:hover{text-decoration:underline}
li{margin:7px 0}ul{margin:6px 0 12px;padding-left:1.6em}details p{max-width:74em;margin:5px 0 12px}
.sub{font-size:13px;margin:12px 0;color:#596e62}small{color:#476353}
table{border-collapse:collapse;width:100%;min-width:710px;font-size:14px;text-align:left}
td,th{border-block-end:1px solid #d1d9d2;padding:9px 8px;vertical-align:top}th{color:#476050}td:first-child{width:15%;font-weight:590}td:not(:first-child){width:21.25%}
table a{border:none;text-decoration:underline;background:none;padding:0}
.wide{overflow-x:auto}summary::marker{color:#477467}
@media(max-width:1100px){main{grid-template-columns:repeat(3,minmax(0,1fr))}.top{gap:8px}video{height:clamp(270px,40vh,480px)}}
@media(max-width:740px){main{grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}body{padding:12px 10px}aside{gap:4px}aside button{padding:6px}aside output{width:7.5em;font-size:12px}nav button{padding:8px 10px;font-size:14px}article header{padding:7px 8px}article section{padding:8px 9px}article p{font-size:13px}video{height:clamp(210px,74vw,440px)}footer{padding-inline:7px}.line span{font-size:12px}}
@media(max-width:375px){main{grid-template-columns:1fr}aside{flex-wrap:wrap}h1 small{display:block}}
</style></head><body>"""
text+=f"""<div class="top"><div><h1>全部原片 · {len(clips)} 条　<small>Qwen3.5-9B　/　Agent</small></h1><p>{status}</p></div><nav>
<button type="button" id="toggle">全部播放</button><button id="start">从头同播</button><button aria-pressed="false" id="moving">只看有动作</button></nav></div>
<aside><button id="prev" aria-label="上一帧">− 1 帧</button><input id="pos" aria-label="播放时点" type="range" value="0" min="0" step="1" max="{max(int(r['media']['nb_frames']) for r in clips)-1}"><button id="next" aria-label="下一帧">+ 1 帧</button><output></output></aside>
<main style="--columns:{min(len(clips),5)}">"""+''.join(body)+"""</main>
<p class="sub">全部按原始 MP4 同步播放，短片到末尾会停在最后一帧等待重播。拖动进度条或用左右方向键逐帧检查。点画面可暂停或继续。黄色卡片是精简提示复测。</p>"""
text+='<details><summary>8 道题逐次结果与未导出原因</summary><p>每种设置都单独按 8 道题计分。主体看得清、动作按要求发生、必要的文字完整可读才算成片。部分完成单独标注。每题最多 15 步，只提供 write、edit 和 finish。</p><div class="wide"><table><thead><tr><th>题目</th>'+''.join('<th>'+e(label)+'</th>' for label in LABELS.values())+'</tr></thead><tbody>'
bykey={(r['variant'],r['index']):r for r in q['runs']}
for i,title in enumerate(TITLES):
    text+='<tr><td>'+e(title)+'</td>'
    for v in LABELS:
        r=bykey.get((v,i))
        z='进行中' if not r else e(r['note'])
        if (v,i) in index:z='<a href="#v'+str(index[v,i])+'">查看原片</a>　'+z
        text+='<td>'+z+'</td>'
    text+='</tr>'
text+='</tbody></table></div></details>'
text+='<details><summary>为什么视频能够导出，画面仍不合格？</summary>'
text+='<p>自动复检可以在模型没有调用 finish 时导出视频。文字存在或文件能播放也无法说明指定的动作发生了。以下是代码副本的排查记录，均未改动上方原片。</p>'
from svg_evidence import LABELS as NAMES, NOTES
for idx,name in enumerate(NAMES,1):
    p=Path('diagnostic/svg_root')/f'{idx:02}'/'comparison.jpg'
    text+=f'<h2>{e(name)}</h2><p>{e(NOTES[idx-1])}</p><small>上排为原始代码，下排仅补 SVG 容器。采样时点相同。</small><br><img loading="lazy" style="max-width:100%;height:auto" alt="容器修改前后" src="{uri(p,"image/jpeg")}">'
text+='<h2>串珠动画 · 精简提示复测</h2><p>原始版本处理颜色时发生错误，无法导出。以下是副本只修正颜色函数后的静帧。珠子直径 76 像素，圆心相距约 12 像素，重叠严重。10 个采样时点的最大上下位移仅 0.7 像素，连线长度为 0。</p>'
text+=f'<img loading="lazy" style="max-width:100%;height:auto" alt="在副本中修正颜色函数后的四张静帧" src="{uri(Path("diagnostic/bead_color/sample.jpg"),"image/jpeg")}"></details>'
text+="""<script>
const $=x=>document.querySelector(x), cards=[...document.querySelectorAll("article")], clips=cards.map(c=>c.querySelector("video")), pos=$("#pos"), toggle=$("#toggle"), out=$("output"), moving=$("#moving")
let total=Number(pos.max)+1, playing=false, current=0, raf=0, timeBase=0
function label(){pos.value=Math.max(0,Math.min(total-1,current));out.textContent=(current/30).toFixed(2)+' / '+(total/30).toFixed(2)+' 秒'}
function setFrame(n,force=true){current=Math.max(0,Math.min(total-1,Math.round(n)));for(const v of clips){const t=Math.min(current/30,+v.dataset.end-1/30);if(force||Math.abs(v.currentTime-t)>.17)v.currentTime=t}label()}
function pauseAll(){playing=false;cancelAnimationFrame(raf);clips.forEach(v=>v.pause());toggle.textContent='全部播放'}
function step(delta){pauseAll();setFrame(current+delta)}
function tick(){if(!playing)return;const t=Math.floor((performance.now()-timeBase)*.03);if(t>=total){replay();return}if(t!==current){current=t;label();for(const v of clips){if(!v.ended&&v.readyState>=2&&t/30<+v.dataset.end&&Math.abs(t/30-v.currentTime)>.18)v.currentTime=t/30}}raf=requestAnimationFrame(tick)}
function go(){
 if(playing)return
 if(current>=total-1)setFrame(0)
 playing=true;timeBase=performance.now()-1000*current/30;toggle.textContent='全部暂停'
 for (const v of clips) if(current/30<+v.dataset.end)v.play().catch(err=>{if(err.name==='NotAllowedError'||err.name==='NotSupportedError')pauseAll()})
 raf=requestAnimationFrame(tick)
}
function replay(){pauseAll();setFrame(0);go()}
function switchPlay(){if(playing)pauseAll();else go()}
toggle.onclick=switchPlay;$("#start").onclick=replay;$("#prev").onclick=()=>step(-1);$("#next").onclick=()=>step(1)
pos.oninput=()=>{pauseAll();setFrame(+pos.value)}
for (const [idx,video] of clips.entries()){
 video.muted=true; video.onclick=switchPlay
 const card=cards[idx];card.querySelector('[data-save]').href=video.src
 card.querySelector('[data-zoom]').onclick=()=>{if(video.requestFullscreen)video.requestFullscreen().catch(()=>{});else if(video.webkitEnterFullscreen)video.webkitEnterFullscreen()}
}
moving.onclick=()=>{const focus=moving.getAttribute('aria-pressed')==='false'; moving.setAttribute('aria-pressed',String(focus));moving.textContent=focus?'显示所有原片':'只看有动作';for(const card of cards)card.hidden=focus&&card.dataset.moves==='0';$('main').style.setProperty('--columns',String(Math.min(5,cards.filter(c=>!c.hidden).length)))}
document.addEventListener('keydown',e=>{if(e.target.closest('button,a,input,summary'))return;if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}if(e.code==='Space'){e.preventDefault();switchPlay()}})
window.addEventListener('hashchange',()=>{if(location.hash.startsWith('#v')&&moving.getAttribute('aria-pressed')==='true')moving.click()})
document.addEventListener('visibilitychange',()=>{if(document.hidden)pauseAll()})
label()
if(!matchMedia('(prefers-reduced-motion: reduce)').matches&&!document.hidden){Promise.all(clips.map(v=>v.readyState>=2?Promise.resolve():new Promise(resolve=>v.addEventListener("loadeddata",resolve,{once:true})))).then(()=>{if(!document.hidden&&!playing&&current===0)go()})}
</script></body></html>"""
class Verify(HTMLParser):
    def __init__(self):
        super().__init__()
        self.anchors=set();self.hrefs=[];self.movies=[]
    def handle_starttag(self,tag,attributes):
        a=dict(attributes)
        if 'id' in a:assert a['id'] not in self.anchors;self.anchors.add(a['id'])
        if 'href' in a:self.hrefs.append(a['href'])
        if tag=='video':
            blob=base64.b64decode(a['src'].split(',',1)[1],validate=True)
            self.movies.append(hashlib.sha256(blob).hexdigest())
        for k in ['poster','src']:
            if k in a:assert a[k].startswith('data:')
check=Verify();check.feed(text);check.close()
assert all(x.startswith('#') and x[1:] in check.anchors for x in check.hrefs)
assert check.movies==[r['media']['sha256'] for r in clips]
dest=ROOT/'agent_reel.html'
temp=dest.with_suffix('.tmp');temp.write_text(text);temp.replace(dest)
print(dest, len(clips), dest.stat().st_size, 'all videos and evidence embedded and verified')
