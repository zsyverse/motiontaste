"""Regenerate the film-first local report. Require 32 paired runs and 2 prompt checks with --final."""
from review import collect,TASKS,TITLES,LABELS,ROOT,Path,sys
import html, re, subprocess, json
from html.parser import HTMLParser
esc=lambda value:html.escape(str(value),quote=True)
data=collect('--final' in sys.argv)
rows=data['runs']
extra=data['diagnostic']['runs']
all_labels=dict(LABELS,short='重训 + 重复惩罚 + 精简提示')
by_key={(r['variant'],r['index']):r for r in rows}
assert len(by_key)==len(rows)
stats={v:q['all'] for v,q in data['summary'].items()}
def link(url,label):
    return f'<a href="{esc(url)}">{esc(label)}</a>'
def tag(r,anchor=False):
    status={'pass':('good','按题成片'),'partial':('partial','部分完成'),'fail':('no','未达要求'),'pending':('waiting','待核看'),'no_video':('waiting','未导出')}
    if not r:return '<span class="waiting">未完成</span>'
    color,name=status[r['outcome']]
    if r.get('media',{}).get('unique_frames')==1:name='全片静止'
    if anchor and r['mp4']:return f'<a class="{color}" href="#clip-{r["variant"]}-{r["index"]}">{name} ↗</a>'
    return f'<span class="{color}">{name}</span>'
def stat_card(v):
    s=stats[v];n=s['completed']
    total=f'{n} 题已测' if n!=8 else '8 题已测'
    return f"""<article><small>{LABELS[v]}　/　{total}</small><strong>{s['usable']} <span> / {n or '—'}</span><em>按题成片</em></strong>
    <p>导出 {s['exported']} 条　·　有可见动作 {s['visible_motion']} 条　·　主动提交并成片 {s['submitted_usable']} 条</p></article>"""
def render_clip(r):
    w=Path(r['workspace']);d=w/'out';m=r['media']
    video=d/'final.mp4'
    poster=d/'poster.jpg'
    if not poster.is_file() or poster.stat().st_mtime<video.stat().st_mtime:
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-ss',str(float(m['duration'])*0.56),'-i',str(video),'-vf','scale=720:-2','-frames:v','1','-q:v','3',str(poster)],check=True)
    links=[link(video,'打开原片'),link(d/'sheet.jpg','每半秒抽帧'),link(d/'video_check.txt','解码检查'),link(w/'src/Segment_1.tsx','动画代码')]
    tech=f"{m['width']} × {m['height']}　·　{float(m['duration']):g} 秒　·　{m['nb_frames']} 帧"
    source='主动提交' if r['submitted'] else '结束时自动导出'
    sign='检查给出 '+r['gate'].upper()+'　·　'+str(m['unique_frames'])+' 种不同帧'
    if r['final_ts_location']:sign+='　·　最后一次类型检查仍有报错'
    return f"""<article class="clip" id="clip-{r['variant']}-{r['index']}"><div class="media"><video controls playsinline preload="metadata" poster="{esc(poster)}" src="{esc(video)}" aria-label="{r['title']} {all_labels[r['variant']]}"></video></div>
<div class="review"><div class="row"><small>{all_labels[r['variant']]}　·　{source}</small>{tag(r)}</div>
<h3>{r['title']}</h3><small>{tech}</small><small>{esc(sign)}</small><p>{esc(r['note'])}</p>
<nav>{''.join(links)}</nav></div></article>"""
def inspect_question(i,t):
    c=t['canvas']
    h=f"""<details id="q{i}"><summary>{i+1:02}　{TITLES[i]} <span>{t['task_id']}　·　{c['width']} × {c['height']}　·　{c['durationInFrames']//c['fps']} 秒</span></summary>
    <p>{esc(t['prompt'])}</p><ol>"""
    for check in t['meta']['checks']:h+=f'<li>{esc(check)}</li>'
    h+='</ol><div class="detail">'
    for v,label in LABELS.items():
        r=by_key.get((v,i))
        if not r:continue
        w=Path(r['workspace'])
        links=[link(w/'run_summary.json','检查记录'),link(w/'log.txt','运行日志')]
        if r['has_segment']:links.append(link(w/'src/Segment_1.tsx','动画代码'))
        if r['mp4']:links.append(link(w/'out/final.mp4','原片'))
        bullets=''
        if r.get('checks'):
            bullets='　·　'+'　'.join(str(k+1)+(' ✓' if passed else ' ×') for k,passed in enumerate(r['checks']))
        stop={'finished':'已提交','step_limit':'达到步数上限','repeated_failure':'相同操作多次失败','bad_format':'连续格式错误','context_limit':'上下文已满'}.get(r['stop'],r['stop'])
        code_error=('<details><summary>最近一次类型报错</summary><p style="overflow-wrap:anywhere">'+esc(r['last_typescript_error'])+'</p></details>') if r.get('last_typescript_error') and (not r['mp4'] or r['final_ts_location']) else ''
        h+=f"""<article><div><b>{label}</b>{tag(r,True)}</div><p>{esc(r['note'])}</p>
<small>{r['steps']} 步　·　{esc(stop)}{bullets}</small>{code_error}<nav>{''.join(links)}</nav></article>"""
    return h+'</div></details>'
h='<h1>Agent 能完成几道视频题？</h1>'
if data['complete']:
    h+='<p>对同一组 8 道独立视频题，每种设置各试一次。按最终画面逐条核对，静帧、缺少核心动作和关键文字看不清的作品都不算成片。</p>'
else:h+=f'<p>评测进行中。已完成 {len(rows)} / 32 次，分母仅含已结束的题目，尚未结束的任务不计入失败。</p>'
h+='<p><a href="agent_reel.html">全部原片同步播放</a>　<a href="agent_videos.html">原片与抽帧</a>　<a href="agent_videos.html#diagnostic">画面缺失的同帧对照</a></p>'
h+='<div class="hero">'+stat_card('v2')+stat_card('rep110')+'</div>'
h+='<nav class="menu"><a href="#sums">成片率</a><a href="#clips">播放原片</a><a href="#matrix">逐题结果</a><a href="#short">两题复测</a><a href="#method">评测方法</a><small>三工具　/　write · edit · finish</small></nav>'
h+='<section id="sums"><h2>从导出视频到按题完成</h2><div class="scroll"><table><thead><tr><th>设置</th><th>测完</th><th>导出 MP4</th><th>有可见动作</th><th>原 4 题成片</th><th>新增 4 题成片</th><th>总成片</th></tr></thead><tbody>'
for v,label in LABELS.items():
    s=stats[v]
    parts=data['summary'][v]
    def ratio(g):return f"{g['usable']} / {g['completed']}" if g['completed'] else '—'
    h+='<tr'+(' class="primary"' if v=='v2' else '')+'>'+''.join(f'<td>{esc(z)}</td>' for z in [label,s['completed'],s['exported'],s['visible_motion'],ratio(parts['original']),ratio(parts['extra']),ratio(s)])+'</tr>'
h+='</tbody></table></div><p>前三行对比权重，最后一行单独测试重复惩罚。只看同一组内的结果，不把多次尝试拼成一组。</p></section>'
if data['complete']:
    v2=stats['v2'];rep=stats['rep110']
    train=json.load(open('diagnostic/training_audit.json'))['full']
    replay=json.load(open('diagnostic/rep110_stats.json'))
    shared=sum(r['variant']=='rep110' and r['last_read_streak'] and (r['final_ts_location'] or {}).get('source')=='Shared.tsx' for r in rows)
    exported=[r for r in rows if r['mp4']]
    fallback=sum(not r['submitted'] for r in exported)
    typefail=sum(bool(r['final_ts_location']) for r in exported)
    h+=f'''<h3 style="margin-top:26px">生成卡在哪里</h3><ol>
    <li><b>代码没写完。</b>重训组 {v2['cut_off_trials']} / 8 题出现过输出达到上限、文件参数不完整的情况，共 {v2['cut_off_calls']} 次。{8-v2['first_segment']} 道题最终没有写出首段动画。雷达题的一次输出里，同一行函数定义重复了 {replay['original']['most_repeated'][0][1]} 遍。用同一输入加重复惩罚回放，只出现了 {replay['test']['clamp_count']} 次。<a href="diagnostic/rep110_stats.json">单次回放记录</a></li>
    <li><b>报错后没修好。</b>加入重复惩罚后，{rep['first_segment']} / 8 题写出了首段文件。有 {rep['halted_by_read']} 题因连续调用不存在的 read 工具而中止，其中 {shared} 题最后一次检查首先报错的是公共组件 Shared.tsx。</li>
    <li><b>导出后看不到要求的动作。</b>正式对照导出的 {len(exported)} 条里，{fallback} 条来自结束后的自动复检，{typefail} 条在最后一次编辑或写入后仍有类型错误。最早导出的四条都有图形被浏览器当成普通 HTML 元素的问题。补上 SVG 容器后能显示部分内容，形状、坐标和动作依然有误。<a href="agent_videos.html#diagnostic">查看同帧对照</a></li></ol>
    <details><summary>训练示范、工具提示与输出长度</summary>
    <p>{train['rows']:,} 条训练输入中，有 {train['mixed_instructions']:,} 条同时出现“没有 read 工具”和“需要时读取当前文件”。示范答案调用 read 共 {train['attempted_read_in_targets']} 次。这个冲突可能影响模型的修错选择，两题复测同时改变了多处提示，无法确定单一因素的作用。</p>
    <p>重训数据里，单条示范答案最长 {train['max_answer']:,} 个 token，95% 不超过 {train['p95_answer']:,} 个。推理每次允许输出 16,384 个。这里按答案单独分词，与第一轮训练时按输入和答案总长过滤样本的标准不同。<a href="diagnostic/training_audit.json">核查数据</a></p></details>'''
if Path('diagnostic/loop_check.json').is_file():
    loops=json.load(open('diagnostic/loop_check.json'))
    matches=all(loops[k]['summary']['n']==stats[k]['completed'] for k in LABELS)
    if '--final' in sys.argv:assert matches
    if matches:
        hits=sum(loops[k]['summary']['loop_tasks'] for k in LABELS)
        teachers=loops['teacher']['summary']
        h+=f'''<details id="repeated-edits"><summary>为什么改了十几步还没修好？　{hits} / {len(rows)} 次出现重复修改</summary>
        <p>根据已保存的操作逐步还原文件，逐字核对最终代码。统计两种现象。第一种是文件连续四次保存后在两个版本间来回切换。第二种是连续三次执行相同修改，第一条类型报错也相同。两种现象在 {teachers['n']} 道训练示范中共命中 {teachers['loop_tasks']} 道。</p>
        <ul><li>重训的天鹅题第 10 至 15 步一直在切换文字对齐设置 middle 和 central。每步都报告翅膀组件不支持传入的参数，画面没有得到改善。</li>
        <li>重训的数据通道题第 7 至 15 步重复执行同一段修改，反复插入图形。每次都留下 pathGap 未定义的错误。</li>
        <li>加重复惩罚的月亮城题在第 3 步就得到自动检查通过的结果，又花了多步将片名位移从 −10 改为 +10 再改回去，没修复月牙和星星。</li></ul>
        <p>写入工具先返回“已保存”，后面才是检查失败的原因。当前框架用反馈开头判断操作是否失败，容易漏掉这种情况。可以在现有工具里比较文件和第一条报错，重现上述现象时立即提醒模型换个修法。此处仅做离线回放，未改变本轮生成过程。<a href="diagnostic/loop_check.json">查看逐步证据</a></p></details>'''
clips=sorted([r for r in rows if r['mp4']],key=lambda r:(not r['usable'],not r['motion'],r['variant']!='v2',r['index']))
h+=f'<section id="clips"><h2>播放原片　<small>共 {len(clips)} 条，含未通过的输出</small></h2><div class="clips">'+''.join(render_clip(r) for r in clips)+'</div></section>'
h+='<section id="short"><h2>单独复测两道失败题</h2><p>《月亮城片头》和《串珠加载动画》在抑制重复后仍未按题完成。为了定位问题，沿用同样的模型、采样参数与三个工具，移除要求读取文件的矛盾提示，提示模型仅写一个分段，明确绘图容器和坐标规则。每题各一次，不计入上面的 8 题成绩。</p>'
di=data['diagnostic']['summary']
if data['diagnostic']['complete']:
    h+=f'<p><b>按题成片 {di["usable"]} / 2</b>　·　主动提交并导出 {di["automatic"]} 条　·　调用 read {di["invalid_read_calls"]} 次。　{link("agent_videos.html#beads","查看串珠代码的排错对照图")}</p>'
for r in extra:
    w=Path(r['workspace'])
    h+=f'<p><b>{r["title"]}</b>　{tag(r,True)}　{esc(r["note"])}　{link(w/"run_summary.json","运行记录")}</p>'
h+='<div class="clips">'+''.join(render_clip(r) for r in extra if r['mp4'])+'</div></section>'
h+='<section id="matrix"><h2>逐题结果</h2><div class="scroll"><table><thead><tr><th>题目</th>'+''.join('<th>'+label+'</th>' for label in LABELS.values())+'</tr></thead><tbody>'
for i,title in enumerate(TITLES):
    h+=f'<tr><td>{link("#q"+str(i),title)}</td>'+''.join('<td>'+tag(by_key.get((v,i)),True)+'</td>' for v in LABELS)+'</tr>'
h+='</tbody></table></div><p>展开题目查看原始要求、每组结果和失败位置。勾叉按原题检查项的顺序标注。</p>'
h+=''.join(inspect_question(i,t) for i,t in enumerate(TASKS))+'</section>'
h+='<script>function openDetail(){const d=document.getElementById(location.hash.slice(1));if(d&&d.tagName==="DETAILS"){d.open=true;d.scrollIntoView();}}window.addEventListener("hashchange",openDetail);openDetail();</script>'
page=Path('template_agent.html').read_text().replace('<!--RESULTS-->',h)
class VerifyLinks(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids=set(); self.links=[]; self.videos=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:assert a['id'] not in self.ids; self.ids.add(a['id'])
        for k in ('href','src','poster'):
            if k in a:self.links.append(a[k])
        if tag=='video':self.videos.append(a['src'])
test=VerifyLinks();test.feed(page);test.close()
assert len(test.videos)==len(clips)+sum(r["mp4"] for r in extra)
for url in test.links:
    if url.startswith('#'):assert url[1:] in test.ids,url
    else:
        name,_,fragment=url.partition('#')
        assert Path(name).is_file() and Path(name).stat().st_size>0,url
        if fragment:assert 'id="'+fragment+'"' in Path(name).read_text(),url
assert '损失' not in page and 'nll' not in page.lower()
out=Path('agent_report.html')
tmp=out.with_suffix('.tmp')
tmp.write_text(page);tmp.replace(out)
print('checked',len(test.links),'links,',len(test.videos),'videos;',out.resolve())
