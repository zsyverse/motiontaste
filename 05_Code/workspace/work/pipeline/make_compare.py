"""生成对比页 video_pipeline/compare.html：同一条提示词，5 个版本并排。

用法：python3 /Users/zhoushengyao/data/work/pipeline/make_compare.py
用 make_gallery.py serve 起的服务打开 http://127.0.0.1:8765/compare.html （也可直接双击打开文件）。
还没跑完的版本显示为“未完成”，跑完后重跑本脚本即可。
"""
import json
import re
import time
from pathlib import Path

ROOT = Path("/Users/zhoushengyao/data/video_pipeline")
OUT = ROOT / "compare.html"

TASKS = [
    ("hashtable_30s", "哈希表教学 · 30 秒 · 横屏 · 中文",
     "用约 30 秒、深色高质感动态图形讲清「哈希表（Hash Table）」为什么查找是 O(1)：先展示在数组里逐个查找的慢，再演示哈希函数把键直接映射到桶位，最后说明冲突时用链表解决并收尾。"),
    ("pp-v140-0012", "音乐节舞台预告 · 20 秒 · 横屏 · 英文", None),
    ("pp-v92c-0260r", "英国进口额数据图 · 20 秒 · 竖屏 · 英文", None),
]

# 每个版本：代号、名称、在各任务下的目录、做了什么
VERSIONS = [
    {
        "key": "A", "name": "MiniMax · 旧规划 · 走流水线", "model": "MiniMax-M4",
        "dirs": {"hashtable_30s": "project_minimax_coder_fixedheader_hashtable_30s",
                 "pp-v140-0012": "batch_pilot3_en_simplified_20261210/pp-v140-0012",
                 "pp-v92c-0260r": "batch_pilot3_en_simplified_20261210/pp-v92c-0260r"},
        "steps": [
            "规划：MiniMax 一次写出整片规划。<b>旧规则</b>：每个元素给数值位置框，所有元素要铺满画布 70% 宽、60% 高，主体至少占 55% 宽，编译器会自动挪框、撑框",
            "写代码：MiniMax 一个镜头一个镜头地写，元素必须放进规划给的位置框",
            "检查修复：编译检查（tsc）+ 看帧修复（另一次调用审片 → 有问题再改，最多改 3 次）",
        ],
        "notes": {"hashtable_30s": "这一条的规划沿用了更早一次 MiniMax 跑出的规划，所以耗时和 token 不含规划这一步。"},
        "when": "12-10 白天（改规划之前）",
    },
    {
        "key": "B", "name": "MiniMax · 新规划 · 走流水线", "model": "MiniMax-M4",
        "dirs": {t: f"batch_loose_planner_20261210/{t}" for t, *_ in TASKS},
        "steps": [
            "规划：MiniMax 一次写出整片规划。<b>新规则</b>：不给数值位置框，只用文字写每个元素大致在哪、多大；去掉铺满画面的硬性要求；画面描述上限从 60 词放宽到 150 词，要求写出这个题材自己的视觉想法",
            "写代码：MiniMax 逐镜头写，<b>位置和大小由它自己排</b>（按文字位置和画布尺寸）",
            "检查修复：同 A（编译检查 + 看帧修复，最多改 3 次）",
        ],
        "when": "12-10 晚上",
    },
    {
        "key": "C", "name": "Codex · 新规划 · 走流水线", "model": "gpt-6.2-sol（high）",
        "dirs": {t: f"batch_codex_pipeline_20261210/{t}" for t, *_ in TASKS},
        "steps": [
            "流程与 B 完全相同（新规划 → 逐镜头写代码 → 编译检查 → 看帧修复）",
            "区别只有模型：规划、写代码、审片、修改的每一次调用都换成 Codex（gpt-6.2-sol）",
        ],
        "when": "12-10 晚上",
    },
    {
        "key": "D", "name": "Codex · 不走流水线（自由写）", "model": "gpt-6.2-sol（high）",
        "dirs": {t: f"batch_codex_cmp_20261210/{t}" for t, *_ in TASKS},
        "steps": [
            "没有规划、没有逐镜头拆分：Codex 拿到原始需求和一个空的 Remotion 工程，自己构思、写整条视频",
            "可以随时渲染任意帧的静帧来看效果，自己决定改什么、改几次，最后渲染成片",
        ],
        "when": "12-10 晚上",
    },
    {
        "key": "E", "name": "MiniMax Code · 不走流水线（自由写）", "model": "MiniMax-M4（经 MiniMax Code）",
        "dirs": {t: f"batch_mcode_cmp_20261210/{t}" for t, *_ in TASKS},
        "steps": [
            "做法与 D 完全相同（同样的任务说明和空工程，自己渲染静帧自查）",
            "区别只有模型：用 MiniMax 自己的编程助手 MiniMax Code，指定 MiniMax-M4",
        ],
        "when": "12-10 晚上（排在 B 之后跑）",
        "missing": {"hashtable_30s": "失败，没有成片", "pp-v140-0012": "没跑（第一条超预算后停了）", "pp-v92c-0260r": "没跑（第一条超预算后停了）"},
        "notes": {"hashtable_30s": "失败：MiniMax Code 非交互运行时执行命令需要人工确认，所有命令被拒，没能渲染自查；代码第一帧就报错，没有成片。花了 349 万 token（其中缓存读取 315 万）。另外两条按预算规则没跑。"},
    },
    {
        "key": "F", "name": "Codex · 自由写 · 按数据格式交", "model": "gpt-6.2-sol（high）",
        "dirs": {t: f"batch_codex_contract2_20261211/{t}" for t, *_ in TASKS},
        "steps": [
            "像 D 一样自己构思、自己渲染静帧自查、改几次自己定",
            "但必须按训练数据格式交：先写整片规划 video_plan.json（与流水线新规则同一格式），再<b>每个章节段一个代码文件</b>，每段只能用规划、主题、共享组件和上一段",
            "规划要和成片一致；交付前用验收脚本检查格式、导入规则",
        ],
        "when": "12-11 凌晨（修好验收和文字条数限制之后）",
    },
]


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def metrics(d: Path, key: str) -> dict:
    m = {"done": (d / "out/final.mp4").exists(), "elapsed": None, "tokens": None, "tok_note": ""}
    s = load(d / "run_summary.json") or {}
    if key in "ABC":
        u = s.get("llmUsage") or {}
        m["elapsed"] = s.get("elapsedSec")
        tot = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
        m["tokens"] = tot or None
        m["calls"] = u.get("calls")
        rv = s.get("review") or {}
        outs = [v.get("outcome") for v in rv.values() if isinstance(v, dict)]
        m["review"] = outs
        m["warn"] = len(s.get("layoutWarnings") or [])
        if key == "C":
            m["tok_note"] = "Codex 只报总数（不分输入输出）"
    elif key in "DF":
        m["elapsed"] = s.get("elapsedSec")
        log = (d / "codex.log").read_text() if (d / "codex.log").exists() else ""
        mm = re.search(r"tokens used\s*\n\s*([\d,]+)", log)
        m["tokens"] = int(mm.group(1).replace(",", "")) if mm else None
        m["tok_note"] = "Codex 只报总数"
    elif key == "E":
        r = load(d / "mcode_result.json") or {}
        u = r.get("usage") or {}
        m["elapsed"] = (r.get("durationMs") or 0) / 1000 or None
        m["tokens"] = u.get("totalTokens")
        if u:
            m["tok_note"] = f"含缓存读取 {u.get('cacheReadTokens', 0) / 1e4:.0f} 万"
    return m


def fmt_t(s):
    if not s:
        return "—"
    s = float(s)
    return f"{int(s // 60)} 分 {int(s % 60)} 秒" if s >= 60 else f"{int(s)} 秒"


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def main():
    rows = []
    for tid, title, prompt in TASKS:
        if prompt is None:
            prompt = (load(ROOT / "batch_pilot3_en_simplified_20261210" / tid / "run_summary.json") or {}).get("prompt", "")
        cards = []
        for v in VERSIONS:
            d = ROOT / v["dirs"][tid]
            m = metrics(d, v["key"])
            src = f"{v['dirs'][tid]}/out/final.mp4"
            stats = [f"耗时 <b>{fmt_t(m['elapsed'])}</b>",
                     f"token <b>{m['tokens'] / 1e4:.1f} 万</b>" + (f"<small>（{m['tok_note']}）</small>" if m["tok_note"] else "") if m["tokens"] else "token —"]
            if v["key"] in "ABC" and m.get("review"):
                ok = sum(1 for o in m["review"] if o == "ok")
                stats.append(f"审片通过 <b>{ok}/{len(m['review'])}</b> 段")
                stats.append(f"排版警告 <b>{m['warn']}</b> 条")
            note = (v.get("notes") or {}).get(tid, "")
            video = (f'<video src="{esc(src)}#t=0.5" controls preload="metadata" playsinline></video>' if m["done"]
                     else f'<div class="pending">{esc((v.get("missing") or {}).get(tid, "还没跑完"))}</div>')
            cards.append(f'''<article class="card v{v["key"]}">
  <div class="vh"><span class="k">{v["key"]}</span><div><div class="vn">{esc(v["name"])}</div><div class="vm">模型：{esc(v["model"])}</div></div></div>
  <div class="vbox">{video}</div>
  <div class="st">{"".join(f"<span>{x}</span>" for x in stats)}</div>
  {f'<p class="note">注：{esc(note)}</p>' if note else ''}
  <div class="path">{esc(v["dirs"][tid])}</div>
</article>''')
        rows.append(f'''<section class="task">
  <h2>{esc(title)}</h2>
  <details><summary>任务原文（每个版本拿到的都是这一段）</summary><p class="prompt">{esc(prompt)}</p></details>
  <div class="row"><button class="sync">全部一起从头播放</button><button class="stop ghost">全部暂停</button></div>
  <div class="cards">{"".join(cards)}</div>
</section>''')

    legend = "".join(f'''<div class="lg v{v["key"]}"><div class="vh"><span class="k">{v["key"]}</span><div class="vn">{esc(v["name"])}</div></div>
<ul>{"".join(f"<li>{s}</li>" for s in v["steps"])}</ul><div class="vm">模型：{esc(v["model"])} · 运行时间：{esc(v["when"])}</div></div>''' for v in VERSIONS)

    page = PAGE.replace("__LEGEND__", legend).replace("__ROWS__", "\n".join(rows)).replace("__NOW__", time.strftime("%Y-%m-%d %H:%M"))
    OUT.write_text(page)
    print(f"→ {OUT}")


PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>6 个版本对比：模型 × 流水线 × 数据格式</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#eef2f4,#05080b);--panel:light-dark(#fff,#0d1318);--ink:light-dark(#0e1a22,#e6f1f5);--mute:light-dark(#5a6b75,#8299a4);--line:light-dark(#d5dde2,#1b2730);--acc:light-dark(#0a8fae,#22d3ee)}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "PingFang SC","Noto Sans SC",system-ui,sans-serif}
.wrap{max-width:1800px;margin:0 auto;padding:24px max(2.5vw,14px) 60px}
h1{font-size:30px;line-height:1.15;margin:0 0 6px}
h2{font-size:22px;margin:0 0 8px}
.sub{color:var(--mute);margin:0 0 6px}
a{color:var(--acc)}
.box{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:16px 0}
.box h3{margin:0 0 8px;font-size:17px}
.legend{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px}
.lg{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px;border-top:4px solid var(--c)}
.lg ul{margin:6px 0;padding-left:1.1em;font-size:14px}.lg li{margin:3px 0}
.vA{--c:#64748b}.vB{--c:#f59e0b}.vC{--c:#22c55e}.vD{--c:#3b82f6}.vE{--c:#e11d48}.vF{--c:#a855f7}
.vh{display:flex;gap:10px;align-items:center}
.k{flex:none;width:30px;height:30px;border-radius:8px;background:var(--c);color:#fff;font-weight:700;display:grid;place-items:center}
.vn{font-weight:650}
.vm{font-size:12.5px;color:var(--mute)}
.pairs{margin:0;padding-left:1.2em}.pairs li{margin:4px 0}
.task{margin-top:34px}
details{margin:0 0 10px}summary{cursor:pointer;color:var(--acc)}
.prompt{white-space:pre-wrap;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px;font-size:14px;margin:8px 0 0}
.row{display:flex;gap:8px;margin:0 0 10px}
button{font:inherit;min-height:38px;padding:0 14px;border-radius:8px;border:1px solid var(--acc);background:var(--acc);color:#04141a;cursor:pointer}
button.ghost{background:transparent;color:var(--acc)}
.cards{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px}
@media(max-width:1500px){.cards{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:800px){.cards{grid-template-columns:minmax(0,1fr)}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden;border-top:4px solid var(--c);display:flex;flex-direction:column}
.card .vh{padding:10px 12px}
.vbox{background:#000;aspect-ratio:16/9;display:flex;justify-content:center}
.vbox video{height:100%;max-width:100%}
.pending{color:#8299a4;display:grid;place-items:center;text-align:center;width:100%;font-size:14px}
.st{display:flex;flex-wrap:wrap;gap:2px 12px;padding:10px 12px 4px;font-size:13px;color:var(--mute)}
.st b{color:var(--ink)}.st small{font-size:11.5px}
.note{font-size:12.5px;color:#d97706;margin:4px 12px}
.path{font:11.5px ui-monospace,Menlo,monospace;color:var(--mute);padding:4px 12px 10px;overflow-wrap:anywhere}
</style></head><body><div class="wrap">
<h1>同一条需求，6 个版本对比</h1>
<p class="sub">目的：分清画面好坏主要取决于<b>模型</b>（MiniMax 还是 Codex），还是取决于<b>流水线</b>（先规划再逐镜头写代码，还是让模型自由写）。生成于 __NOW__ · <a href="gallery.html">回到全部成片总览</a></p>

<div class="box"><h3>6 个版本分别做了什么</h3><div class="legend">__LEGEND__</div></div>

<div class="box"><h3>怎么看：每两个版本之间只差一个因素</h3>
<ul class="pairs">
<li><b>A → B</b>：同是 MiniMax、同走流水线，只差<b>规划规则</b>（旧：数值位置框 + 铺满画面；新：文字描述位置，模型自己排版）→ 看放宽规划有没有用</li>
<li><b>B → C</b>：同走新流水线，只差<b>模型</b>（MiniMax → Codex）→ 看模型差距有多大</li>
<li><b>C → D</b>：同是 Codex，只差<b>走不走流水线</b> → 看流水线本身是帮忙还是拖累</li>
<li><b>D → E</b>：同是自由写，只差<b>模型</b>（Codex → MiniMax Code）→ 不受流水线影响时的模型差距</li>
<li><b>D → F</b>：同是 Codex 自由写，只差<b>要不要按训练数据格式交</b>（规划 + 每段一个文件）→ 看格式要求会不会拉低画面；F 就是准备用来造训练数据的方式</li>
</ul>
<p class="sub">token 口径不完全一致：MiniMax 流水线 = 输入 + 输出；Codex 只报一个总数；MiniMax Code 的总数含缓存读取。耗时只供参考（服务快慢、是否并行跑都有影响）。</p>
</div>

__ROWS__
</div>
<script>
{
for(const t of document.querySelectorAll('.task')){
  const vids=()=>[...t.querySelectorAll('video')];
  t.querySelector('.sync').addEventListener('click',()=>vids().forEach(v=>{v.currentTime=0;v.play().catch(()=>{})}));
  t.querySelector('.stop').addEventListener('click',()=>vids().forEach(v=>v.pause()));
}
}
</script></body></html>
"""

if __name__ == "__main__":
    main()
