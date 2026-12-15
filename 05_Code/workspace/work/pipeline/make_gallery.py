"""扫描 video_pipeline 下所有成片，生成本地网页 video_pipeline/gallery.html，并可在网页上做人工标注。

用法：
  python3 /Users/zhoushengyao/data/work/pipeline/make_gallery.py          # 只生成网页（标注存在浏览器里）
  python3 /Users/zhoushengyao/data/work/pipeline/make_gallery.py serve    # 生成并起本地服务，打开 http://127.0.0.1:8765/
标注（整条 要/待定/不要 + 逐镜头 好/坏 + 备注）通过本地服务写入 video_pipeline/human_labels.json。
有新成片后重跑即可。网页用相对路径引用视频，不复制文件。
"""
import json
import subprocess
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path("/Users/zhoushengyao/data/video_pipeline")
OUT = ROOT / "gallery.html"
LABELS = ROOT / "human_labels.json"
PORT = 8765


def load(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def probe(mp4):
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=width,height",
             "-of", "json", str(mp4)], capture_output=True, text=True, timeout=20)
        j = json.loads(r.stdout)
        st = next(s for s in j["streams"] if "width" in s)
        return float(j["format"]["duration"]), st["width"], st["height"]
    except Exception:
        return None, None, None


# 已知批次/项目的用途（只写确定的；其余只显示从运行记录里读出的事实）
NOTES = {
    "batch_codex_cmp_20261210": "对比实验 D：Codex 不走流水线，自己构思并写完整条视频，可自己渲染静帧检查",
    "batch_mcode_cmp_20261210": "对比实验 E：MiniMax Code（MiniMax-M4）不走流水线，做法同 D",
    "batch_codex_pipeline_20261210": "对比实验 C：流水线不变（新规划），所有模型调用换成 Codex",
    "batch_loose_planner_20261210": "对比实验 B：MiniMax 走流水线，规划改为新规则（不给数值位置框）",
    "batch_pilot3_en_simplified_20261210": "精简流水线代码后，重跑 3 条英文任务（行为应与改前相同）",
    "batch_pilot3_en_pershot_20261210": "改成逐镜头写代码后的第一次 3 条英文任务试跑",
    "project_qwen9b_e2e_hashtable_30s": "9B 自己规划 + 9B 写代码（全程开源小模型）",
    "project_qwen9b_coder_teacherplan_hashtable_30s": "沿用 MiniMax 的规划，只由 9B 写代码",
    "project_qwen9b_coder_teacherplan_hashtable_30s_judgefix": "同上，修了审片提示词后重跑",
    "project_qwen9b_coder_teacherplan_floods_portrait_15s_textfit": "沿用 MiniMax 的规划，只由 9B 写代码；竖屏，加了文字字号估算",
    "project_minimax_coder_fixedheader_hashtable_30s": "沿用已有规划，MiniMax 逐镜头写代码（文件头改为流水线生成之后）",
}


def describe(run_dir, rel_parts, summ, plan):
    """从运行记录里读出这条片子是怎么做的，返回 (一句话用途或空, 事实列表)。"""
    name = run_dir.name
    note = NOTES.get(name) or (NOTES.get(rel_parts[0]) if len(rel_parts) > 1 else "") or ""
    facts = []
    if rel_parts[0] in ("batch_codex_cmp_20261210", "batch_mcode_cmp_20261210"):
        facts.append("不走流水线：模型自由写整条视频")
        return note, facts
    layout = [it for seg in plan.get("segments") or [] for sh in seg.get("shots") or [] for it in sh.get("layout") or []]
    ps = summ.get("planSource") or ""
    if ps and ps != "planner":
        facts.append(f"规划：沿用 {ps.split('/')[0]} 的规划")
    elif "teacherplan" in name:
        facts.append("规划：沿用 MiniMax 的规划")
    if any("box" in it for it in layout):
        facts.append("规划形式：每个元素给数值位置框（旧规则）")
    elif layout:
        facts.append("规划形式：文字描述位置，模型自己排版（新规则）")
    elif plan:
        facts.append("规划形式：早期版本（没有逐元素布局）")
    n_shot = len(list((run_dir / "src").glob("Shot_*.tsx")))
    n_seg = len(list((run_dir / "src").glob("Segment_*.tsx")))
    if n_shot:
        facts.append(f"写代码：逐镜头（{n_shot} 个镜头，{n_seg} 段）")
    elif n_seg:
        facts.append(f"写代码：按章节段整段写（{n_seg} 段，早期做法）")
    rv = summ.get("review") or {}
    if rv:
        facts.append("检查修复：编译检查 + 看帧修复（审片 → 修改）")
    elif summ:
        facts.append("检查修复：只有编译检查，没有看帧修复")
    else:
        facts.append("没有运行记录（早期手工样例）")
    return note, facts


def collect():
    items = []
    for mp4 in sorted(ROOT.rglob("*.mp4")):
        rel = mp4.relative_to(ROOT)
        if rel.parts[0] in ("node_modules", ".cache") or "副本" in mp4.name:
            continue
        run_dir = mp4.parent.parent  # .../<run>/out/x.mp4
        summ = load(run_dir / "run_summary.json") or {}
        gate = load(run_dir / "quality_gate.json") or {}
        plan = load(run_dir / "video_plan_v1.json") or {}
        dur, w, h = probe(mp4)
        usage = summ.get("llmUsage") or {}
        review = summ.get("review") or {}
        outcomes = [v.get("outcome") for v in review.values() if isinstance(v, dict)]
        batch = rel.parts[0] if rel.parts[0].startswith("batch_") else ""
        model = summ.get("model") or ("MiniMax-M4" if not summ else "")
        name = run_dir.name
        plan_src = summ.get("planSource") or ""
        if "teacherplan" in name:
            plan_src = "教师规划"
        elif plan_src == "planner":
            plan_src = f"{'9B' if 'qwen' in model else '教师'}规划"
        gate_shots = gate.get("shots") or {}
        rec_out = {}
        for rf in run_dir.glob("trajectory/Shot_*/record.json"):
            r = load(rf) or {}
            rec_out[r.get("shot_id")] = (r.get("review") or {}).get("outcome")
        shots = []
        for seg in plan.get("segments") or []:
            for sh in seg.get("shots") or []:
                sid = sh.get("shot_id")
                st = (seg.get("start_s") or 0) + (sh.get("local_start_s") or 0)
                en = (seg.get("start_s") or 0) + (sh.get("local_end_s") or 0)
                g = gate_shots.get(sid) or {}
                shots.append({"id": sid, "s": round(st, 2), "e": round(en, 2),
                              "gate": g.get("verdict") or "", "why": g.get("reasons") or [],
                              "review": rec_out.get(sid) or g.get("reviewOutcome") or ""})
        note, facts = describe(run_dir, rel.parts, summ, plan)
        items.append({
            "note": note,
            "facts": facts,
            "src": str(rel),
            "name": name + ("" if mp4.stem in ("final",) else f" · {mp4.stem}"),
            "batch": batch,
            "model": model or "未知",
            "is9b": "qwen" in (model or "").lower(),
            "plan": plan_src,
            "prompt": summ.get("prompt") or "",
            "dur": dur,
            "w": w, "h": h,
            "elapsed": summ.get("elapsedSec"),
            "tokens": (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0),
            "calls": usage.get("calls"),
            "layoutWarn": len(summ.get("layoutWarnings") or []),
            "okShots": sum(1 for o in outcomes if o == "ok"),
            "shots": len(outcomes),
            "verdict": gate.get("verdict") or "",
            "reasons": gate.get("reasons") or [],
            "mtime": mp4.stat().st_mtime,
            "shots_list": shots,
            "mode": (plan.get("meta_canvas") or {}).get("task_mode") or summ.get("taskMode") or "",
        })
    items.sort(key=lambda x: -x["mtime"])
    return items


PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>video_pipeline 成片总览</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#eef2f4,#05080b);--panel:light-dark(#fff,#0d1318);--ink:light-dark(#0e1a22,#e6f1f5);--mute:light-dark(#5a6b75,#8299a4);--line:light-dark(#d5dde2,#1b2730);--acc:light-dark(#0a8fae,#22d3ee)}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "PingFang SC","Noto Sans SC",system-ui,sans-serif}
header{padding:24px max(3vw,16px) 8px;max-width:1600px;margin:0 auto}
h1{font-size:30px;line-height:1.1;margin:0 0 6px}
.sub{color:var(--mute);margin:0 0 14px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.bar button{font:inherit;min-height:38px;padding:0 14px;border-radius:999px;border:1px solid var(--line);background:var(--panel);color:var(--ink);cursor:pointer}
.bar button.on{background:var(--acc);border-color:var(--acc);color:#04141a}
.bar .sep{width:1px;height:24px;background:var(--line);margin:0 4px}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,440px),1fr));gap:16px;padding:16px max(3vw,16px) 40px;max-width:1600px;margin:0 auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}
.vbox{background:#000;display:flex;justify-content:center;aspect-ratio:16/9}
.vbox video{height:100%;max-width:100%;display:block}
.meta{padding:12px 14px 14px;display:flex;flex-direction:column;gap:6px}
.top{display:flex;gap:8px;align-items:baseline;justify-content:space-between}
.nm{font-weight:600;font-size:15px;overflow-wrap:anywhere}
.tags{display:flex;flex-wrap:wrap;gap:6px}
.tag{font-size:12.5px;padding:1px 8px;border-radius:999px;border:1px solid var(--line);color:var(--mute);white-space:nowrap}
.tag.m9{border-color:#a78bfa;color:#a78bfa}.tag.mt{border-color:var(--acc);color:var(--acc)}
.v{font-size:12.5px;font-weight:600;padding:1px 8px;border-radius:999px;white-space:nowrap}
.v.accept{background:#16a34a;color:#fff}.v.review{background:#d97706;color:#fff}.v.reject{background:#dc2626;color:#fff}
.pr{color:var(--mute);font-size:13.5px;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;cursor:pointer}
.pr.open{-webkit-line-clamp:unset}
.nums{font-size:13px;color:var(--mute);display:flex;flex-wrap:wrap;gap:4px 14px}
.nums b{color:var(--ink);font-weight:600}
.rs{font-size:12.5px;color:var(--mute);margin:0;padding-left:1.1em}
.path{font-size:12px;color:var(--mute);font-family:ui-monospace,Menlo,monospace;overflow-wrap:anywhere}
.empty{color:var(--mute);padding:40px}
.note{font-size:14px;font-weight:600;color:var(--acc)}
.facts{margin:0;padding-left:1.1em;font-size:13px}
.facts li{margin:1px 0}
.lab{border-top:1px solid var(--line);padding:10px 14px 14px;display:flex;flex-direction:column;gap:8px}
.row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.lab .l{font-size:13px;color:var(--mute);margin-right:4px}
.pick{font:inherit;font-size:14px;min-height:34px;padding:0 12px;border-radius:8px;border:1px solid var(--line);background:transparent;color:var(--ink);cursor:pointer}
.pick.on[data-v=keep],.sb.on[data-v=good]{background:#16a34a;border-color:#16a34a;color:#fff}
.pick.on[data-v=unsure]{background:#d97706;border-color:#d97706;color:#fff}
.pick.on[data-v=drop],.sb.on[data-v=bad]{background:#dc2626;border-color:#dc2626;color:#fff}
.shots{display:grid;gap:4px}
.sh{display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:6px;align-items:center;font-size:13px}
.sh .go{all:unset;cursor:pointer;color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sh .go:hover{color:var(--acc)}
.sh .mg{font-size:12px;color:var(--mute)}
.sh .mg.accept{color:#16a34a}.sh .mg.review{color:#d97706}.sh .mg.reject{color:#dc2626}
.sb{font:inherit;font-size:13px;min-height:28px;padding:0 10px;border-radius:6px;border:1px solid var(--line);background:transparent;color:var(--ink);cursor:pointer}
.sh.playing .go{color:var(--acc);font-weight:600}
textarea{font:inherit;font-size:14px;width:100%;min-height:52px;padding:6px 8px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);resize:vertical}
.st{font-size:13px;color:var(--mute)}
.card.done{outline:2px solid var(--acc);outline-offset:-2px}
</style>
</head>
<body>
<header>
<h1>video_pipeline 成片总览</h1>
<p class="sub">共 <b id="n"></b> 条成片，按生成时间从新到旧。生成于 __NOW__；有新成片后重跑 work/pipeline/make_gallery.py。点提示词可展开全文。<a href="compare.html" style="color:var(--acc)">→ 看 5 个版本的对比页</a></p>
<p class="sub">标注：每条选「要 / 待定 / 不要」，可逐镜头点「好 / 坏」（点镜头名跳到该镜头），右侧灰字是机器判定。<span id="mode"></span></p>
<div class="bar" id="bar">
<button data-f="all" class="on">全部</button>
<button data-f="t">MiniMax-M4</button>
<button data-f="9b">Qwen3.5-9B</button>
<span class="sep"></span>
<button data-f="batch">批量试跑</button>
<button data-f="proj">单条项目</button>
<button data-f="todo">未标注</button>
<span class="st" id="save"></span>
</div>
</header>
<main id="grid"></main>
<script>
{
const D=__DATA__;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmtT=s=>s==null?'':(s>=60?Math.floor(s/60)+' 分 '+Math.round(s%60)+' 秒':Math.round(s)+' 秒');
const card=x=>{
  const vt={accept:'入选',review:'待复核',reject:'淘汰'}[x.verdict]||'';
  const nums=[
    x.dur!=null&&`时长 <b>${x.dur.toFixed(1)}s</b>`,
    x.w&&`<b>${x.w}×${x.h}</b>`,
    x.elapsed!=null&&`耗时 <b>${fmtT(x.elapsed)}</b>`,
    x.tokens&&`token <b>${(x.tokens/1e4).toFixed(1)} 万</b>${x.calls?`（${x.calls} 次调用）`:''}`,
    x.shots&&`审片通过 <b>${x.okShots}/${x.shots}</b>`,
    x.layoutWarn&&`排版警告 <b>${x.layoutWarn}</b>`
  ].filter(Boolean).map(s=>`<span>${s}</span>`).join('');
  return `<article class="card" data-9b="${x.is9b}" data-batch="${!!x.batch}">
  <div class="vbox"><video src="${esc(x.src)}#t=0.5" controls preload="metadata" playsinline></video></div>
  <div class="meta">
    <div class="top"><span class="nm">${esc(x.name)}</span>${vt?`<span class="v ${esc(x.verdict)}">${vt}</span>`:''}</div>
    <div class="tags"><span class="tag ${x.is9b?'m9':'mt'}">${esc(x.model)}</span>${x.plan?`<span class="tag">${esc(x.plan)}</span>`:''}${x.batch?`<span class="tag">${esc(x.batch)}</span>`:''}${x.mode?`<span class="tag">${esc(x.mode)}</span>`:''}</div>
    ${x.note?`<div class="note">${esc(x.note)}</div>`:''}
    ${x.facts.length?`<ul class="facts">${x.facts.map(f=>`<li>${esc(f)}</li>`).join('')}</ul>`:''}
    ${x.prompt?`<div class="pr" title="点击展开">${esc(x.prompt)}</div>`:''}
    <div class="nums">${nums}</div>
    ${x.reasons.length?`<ul class="rs">${x.reasons.map(r=>`<li>${esc(r)}</li>`).join('')}</ul>`:''}
    <div class="path">${esc(x.src)}</div>
  </div>
  <div class="lab" data-src="${esc(x.src)}">
    <div class="row"><span class="l">整条</span>${[['keep','要'],['unsure','待定'],['drop','不要']].map(([v,t])=>`<button class="pick" data-v="${v}">${t}</button>`).join('')}</div>
    ${x.shots_list.length?`<div class="shots">${x.shots_list.map(sh=>`<div class="sh" data-id="${esc(sh.id)}" data-s="${sh.s}" data-e="${sh.e}"><button class="go" title="跳到 ${sh.s}s">${esc(sh.id)} · ${sh.s.toFixed(1)}–${sh.e.toFixed(1)}s</button><span class="mg ${esc(sh.gate)}" title="${esc(sh.why.join('；'))}">${esc({accept:'机:入选',review:'机:待复核',reject:'机:淘汰'}[sh.gate]||(sh.review?'审片:'+sh.review:''))}</span><span class="row"><button class="sb" data-v="good">好</button><button class="sb" data-v="bad">坏</button></span></div>`).join('')}</div>`:''}
    <textarea placeholder="备注（可选）：哪里不行、为什么"></textarea>
  </div></article>`;
};
const g=document.getElementById('grid');
g.innerHTML=D.map(card).join('');
document.getElementById('n').textContent=D.length;
const cards=[...g.children];
document.getElementById('bar').addEventListener('click',e=>{
  const b=e.target.closest('button');if(!b)return;
  for(const o of b.parentElement.querySelectorAll('button'))o.classList.toggle('on',o===b);
  const f=b.dataset.f;
  cards.forEach(c=>{
    if(f==='todo')return;
    const ok=f==='all'||(f==='9b'&&c.dataset['9b']==='true')||(f==='t'&&c.dataset['9b']==='false')||(f==='batch'&&c.dataset.batch==='true')||(f==='proj'&&c.dataset.batch==='false');
    c.hidden=!ok;
  });
});
g.addEventListener('click',e=>{const p=e.target.closest('.pr');if(p)p.classList.toggle('open')});
g.addEventListener('play',e=>{for(const v of g.querySelectorAll('video'))if(v!==e.target)v.pause()},true);
const served=location.protocol.startsWith('http');
document.getElementById('mode').textContent=served?'标注自动保存到 video_pipeline/human_labels.json。':'当前是直接打开的文件，标注只存在本浏览器；要存到项目里请用 make_gallery.py serve 打开。';
let L={};
const saveEl=document.getElementById('save');
const paint=()=>{for(const lab of g.querySelectorAll('.lab')){
  const x=L[lab.dataset.src]||{};
  for(const b of lab.querySelectorAll('.pick'))b.classList.toggle('on',b.dataset.v===x.verdict);
  for(const r of lab.querySelectorAll('.sh'))for(const b of r.querySelectorAll('.sb'))b.classList.toggle('on',b.dataset.v===(x.shots||{})[r.dataset.id]);
  const ta=lab.querySelector('textarea');if(document.activeElement!==ta)ta.value=x.note||'';
  lab.closest('.card').classList.toggle('done',!!x.verdict);
}};
let timer=null;
const persist=()=>{
  try{localStorage.setItem('gallery_labels',JSON.stringify(L))}catch(e){}
  if(!served){saveEl.textContent='已存到浏览器';return}
  clearTimeout(timer);saveEl.textContent='保存中…';
  timer=setTimeout(()=>fetch('/labels',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(L)})
    .then(r=>{if(!r.ok)throw 0;saveEl.textContent='已保存 '+new Date().toLocaleTimeString()})
    .catch(()=>{saveEl.textContent='保存失败（服务没开？）'}),300);
};
const upd=(src,f)=>{const x=L[src]||(L[src]={});f(x);x.ts=Date.now()/1000;paint();persist()};
g.addEventListener('click',e=>{
  const lab=e.target.closest('.lab');if(!lab)return;const src=lab.dataset.src;
  const p=e.target.closest('.pick');
  if(p){upd(src,x=>{x.verdict=x.verdict===p.dataset.v?undefined:p.dataset.v});return}
  const sb=e.target.closest('.sb');
  if(sb){const id=sb.closest('.sh').dataset.id;upd(src,x=>{x.shots=x.shots||{};x.shots[id]=x.shots[id]===sb.dataset.v?undefined:sb.dataset.v});return}
  const go=e.target.closest('.go');
  if(go){const v=lab.closest('.card').querySelector('video');v.currentTime=+go.parentElement.dataset.s+0.05;v.play().catch(()=>{})}
});
g.addEventListener('input',e=>{if(e.target.tagName==='TEXTAREA'){const src=e.target.closest('.lab').dataset.src;upd(src,x=>{x.note=e.target.value})}});
g.addEventListener('timeupdate',e=>{const v=e.target;const c=v.closest('.card');for(const r of c.querySelectorAll('.sh'))r.classList.toggle('playing',v.currentTime>=+r.dataset.s&&v.currentTime<+r.dataset.e)},true);
document.getElementById('bar').addEventListener('click',e=>{const b=e.target.closest('button');if(b&&b.dataset.f==='todo')cards.forEach(c=>{c.hidden=!!(L[c.querySelector('.lab').dataset.src]||{}).verdict})});
(served?fetch('/labels').then(r=>r.json()):Promise.reject()).catch(()=>{try{return JSON.parse(localStorage.getItem('gallery_labels')||'{}')}catch(e){return {}}}).then(d=>{L=d||{};paint()});
}
</script>
</body>
</html>
"""


def main():
    items = collect()
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace("__DATA__", data).replace("__NOW__", time.strftime("%Y-%m-%d %H:%M"))
    OUT.write_text(page)
    print(f"{len(items)} 条成片 → {OUT}")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.path = "/gallery.html"
        if self.path == "/labels":
            body = LABELS.read_bytes() if LABELS.exists() else b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        rng = self.headers.get("Range")
        path = Path(self.translate_path(self.path.split("?")[0].split("#")[0]))
        if rng and rng.startswith("bytes=") and path.is_file():
            size = path.stat().st_size
            a, _, b = rng[6:].split(",")[0].partition("-")
            start = int(a) if a else max(0, size - int(b))
            end = min(int(b), size - 1) if a and b else size - 1
            if start >= size:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(str(path)))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        chunk = f.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/labels":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(n))
            assert isinstance(data, dict)
        except Exception:
            self.send_error(400)
            return
        tmp = LABELS.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        tmp.replace(LABELS)
        self.send_response(204)
        self.end_headers()


if __name__ == "__main__":
    main()
    if sys.argv[1:] == ["serve"]:
        print(f"打开 http://127.0.0.1:{PORT}/  （Ctrl+C 停止）")
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
