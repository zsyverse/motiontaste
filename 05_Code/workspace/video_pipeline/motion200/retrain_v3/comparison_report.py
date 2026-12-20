"""Offline training and video report built only from recorded files."""
import json,os,math,statistics,re
from pathlib import Path
from html import escape
from datetime import datetime
from zoneinfo import ZoneInfo

here=Path(__file__).resolve().parent
root=here.parent
old=root/'archive_cot_trial'
models={'qwen-base':'原始基座','qwen-archive':'旧数据 LoRA','qwen-short':'新数据 LoRA'}
names=['Orbit Leads 仪表盘','处理器与数据队列','ROLL OUT! 竖屏倒计时','Ink Press Fair 倒计时']
briefs=['三块面板、雷达扫过地图并点亮标记，线索数递增至 1,240。','展示处理器提速后两端仍然排队，出入口同时扩宽后数据恢复流动。','5 到 1 依次倒计时，随后出现 ROLL OUT! 和 CRANKLINE CRITERIUM。','3、2、1 以印章动效出现，结尾展示 PRESS LIVE 和 INK PRESS FAIR，并核对指定颜色、字体与套准标记。']
tasks=[json.loads(s) for s in (root/'eval_tasks.jsonl').read_text().splitlines()]
ids=[t['task_id'] for t in tasks]
def get(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}
def fmt(v):return f'{v:,.0f}'
def table(header,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{k}</th>' for k in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def duration(seconds):
    m,s=divmod(seconds,60)
    return f'{m} 分 {s:02d} 秒'
def training_plot(data):
    limits=[i for k in ('archive','short') for i in data[k]['loss_20']]
    lo,hi=math.floor(min(limits)*10)/10,math.ceil(max(limits)*10)/10
    def y(v):return 132-(v-lo)/(hi-lo)*106
    svgs=['<div class="pair">']
    for q,k,color in [('archive','qwen-archive','#aa611d'),('short','qwen-short','#007e75')]:
        history=data[q]['loss_20']
        points=' '.join(f'{45+389*i/(len(history)-1):.1f},{y(v):.1f}' for i,v in enumerate(history))
        svgs.append(f'<article>{label(k)}<svg role="img" aria-label="{models[k]}训练损失的 20 步移动平均" viewBox="0 0 450 162" width="100%" style="display:block"><g fill="#556d75" font-size="12">')
        for v in (lo,(hi+lo)/2,hi):
            svgs.append(f'<text x="3" y="{y(v)+4}">{v:.2f}</text><path stroke="#dbe6e4" d="M45 {y(v)}H434"/>')
        svgs.append(f'<text x="45" y="153">第 20 步</text><text text-anchor="end" x="434" y="153">第 {data[q]["updates"]} 步</text></g><polyline points="{points}" fill="none" stroke="{color}" stroke-linejoin="round" stroke-width="2.1"/></svg></article>')
    svgs.append('</div>')
    return ''.join(svgs)
def label(m):return f'<span class="tag {m}">{models[m]}</span>'
def change(v):
    return f'{v["base"]:.3f} → {v["trained"]:.3f} <span class="delta">{-v["reduction_pct"]:+.1f}%</span>'
def previews(path):
    history=get(path/'trace/turns.json')
    if not isinstance(history,list):return ''
    groups=[]
    for n in range(len(history),0,-1):
        for op in reversed(history[n-1]['ops']):
            frames=[]
            for item in op.get('images',[]):
                pic=(path/'trace'/item['snap']).resolve()
                if not pic.is_relative_to((path/'trace').resolve()) or not pic.is_file():continue
                src=escape(str(pic.relative_to(root)))
                key=Path(item['path']).stem
                seconds=int(key.split('_')[-1])/30 if key.split('_')[-1].isdigit() else None
                t=f'{seconds:.1f} 秒' if seconds is not None else '预览'
                frames.append(f'<a href="{src}" target="_blank"><img loading="lazy" src="{src}" alt="第 {n} 步预览，{t}"><small>{t}</small></a>')
            if not frames:continue
            feedback=op.get('result','')
            issue=next((s for s in feedback.splitlines() if '[must fix]' in s),'')
            missing=re.search(r'required text "([^"]+)"',issue)
            if missing:note='抽帧未检出指定文字「'+missing[1]+'」'
            elif '[text_overlap]' in issue:note='文字重叠'
            elif '[text_bounds]' in issue:note='文字超出画面'
            else:note='未通过检查'
            group=f'<div class="still-stage"><p><small>第 {n} 步预览 · {escape(note)}</small></p><div class="stills">'+''.join(frames)+'</div></div>'
            groups.append((n,group))
    if not groups:return ''
    groups.reverse()
    buttons=''
    if len(groups)>1:
        buttons='<div class="stages" aria-label="按步骤切换预览">'+''.join(f'<button type="button" aria-pressed="false">第 {n} 步</button>' for n,g in groups)+'</div>'
    return '<div class="gallery"><p><small>检查预览 · 未提交成片 · 点击图片可放大</small></p>'+buttons+''.join(g for n,g in groups)+'</div>'
def read_eval(model,tid,comp):
    if tid in comp.get(model,{}).get('tasks',{}):return comp[model]['tasks'][tid]
    path=here/'paired'/model/tid
    p=get(path/'run_summary.json')
    if not p or p.get('model')!=model:return None
    return dict(p,model_error=p['stop'].startswith('model_error'),reasoning_tokens=None)
def build():
    prog=get(root/'progress.json')
    state=prog.get('phase','')
    audit=get(here/'validation_audit.json')
    extra=get(here/'cross_scores.json')
    balanced=get(here/'balanced_scores.json')
    measurements=get(here/'video_audit.json')
    comp=get(here/'comparison.json')
    weights=get(here/'adapter_manifest.json')
    schedule=get(here/'training_audit.json')
    review=get(here/'visual_review.json')
    ledger=get(here/'action_ledger.json')
    repairs=get(here/'repair_probe.json')
    edits=get(here/'edit_audit.json')
    loops=get(here/'repetition_audit.json')
    planning=get(here/'planning_audit.json')
    status={'eval_waiting_for_login':'等待 SSH 登录','opening_tunnel':'正在连接评测服务','error':'评测中断','evaluating':'评测准备中','paired_eval':'正在生成成片','finished':'评测已完成','collecting_adapters':'核对权重','trained':'训练完成','eval_RUNNING':'评测运行中'}
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%m 月 %d 日 %H:%M')
    groups=[('archive','qwen-archive'),('short','qwen-short')]
    results={k:{t:read_eval(k,t,comp) for t in ids} for k in models}
    total=sum(bool(r and not r['model_error']) for rows in results.values() for r in rows.values())
    page=['''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Motion200 · LoRA 训练与成片对照</title><style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:#172f38;background:#f3f6f6;font:15px/1.7 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}a,b,.delta{color:#006b61}a{text-decoration:none}a:hover{text-decoration:underline}main{width:min(1200px,94vw);margin:0 auto;padding:32px 0 54px}header{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;border-bottom:1px solid #cddada;padding-bottom:12px}header b,.id{font-size:12px;letter-spacing:.11em}nav{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}h1{font-size:clamp(28px,3.5vw,43px);line-height:1.3;letter-spacing:-.03em;margin:34px 0 10px}h2{font-size:25px;margin:34px 0 8px;line-height:1.45}h3{font-size:18px;margin:14px 0 6px}p{margin:6px 0 16px;color:#455f68}small,.note{color:#556d75;font-size:13px}.grid,.pair{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.pair{grid-template-columns:1fr 1fr}article,.scroll,details,.sheet{border:1px solid #d8e1e2;border-radius:14px;background:white;overflow:hidden}article,.sheet{padding:18px 20px}article p{margin-bottom:0}article strong{display:block;font-size:28px;line-height:1.35;margin:8px 0}article.emph{background:#103b42;color:#f6fafb;border-color:#103b42}.emph small,.emph p{color:#c0dddd}em{font-style:normal}details{padding:12px 18px;margin:12px 0}summary{cursor:pointer;font-weight:600}details p{margin-bottom:6px}.scroll{overflow-x:auto;margin:12px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:left}td,th{padding:12px 16px;border-bottom:1px solid #e4ecec}th{background:#e5eeed;font-size:13px;color:#425f66}tr:last-child td{border:0}.delta{display:inline-block;font-size:13px;padding:1px 6px;background:#e3f5ed;border-radius:6px;margin-left:4px}.tag{font-weight:650}.tag:before{content:'';display:inline-block;width:9px;height:9px;vertical-align:1px;margin-right:7px;border-radius:3px;background:#768695}.qwen-archive:before,.bar.archive span{background:#aa611d}.qwen-short:before,.bar.short span{background:#007e75}.bar{background:#eaf0f0;border-radius:6px;height:12px;overflow:hidden}.bar span{display:block;height:100%;border-radius:6px}.legend{display:flex;justify-content:space-between;gap:6px;margin:8px 0 4px}.row{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px}.sheet{margin:16px 0}.sheet article{padding:12px;background:#f6f8f8}.stills{display:grid;grid-template-columns:1fr 1fr;gap:6px;text-align:center;margin:8px 0}.stills img{display:block;background:#e8efef;object-fit:contain;width:100%;height:122px;border-radius:6px}.stills a:hover img{outline:2px solid #007e75}video{background:#152e35;width:100%;height:240px;display:block;margin:10px 0;border-radius:8px;object-fit:contain}button{background:#006b61;color:white;border:none;font:inherit;border-radius:8px;padding:6px 14px;cursor:pointer}button:hover{background:#004e49}.notice{border-left:4px solid #bd762e;padding:10px 16px;background:#fff6e9;border-radius:5px;color:#6c451c}.blank{padding:18px 2px;color:#637880}.links{display:flex;flex-wrap:wrap;gap:16px;margin-top:18px}footer{border-top:1px solid #cddada;margin-top:32px;padding-top:15px}code{font-size:.9em}section{scroll-margin-top:12px}@media(max-width:780px){.pair,.grid{grid-template-columns:1fr}header{align-items:flex-start}nav{gap:12px}article,.sheet{padding:14px}h2{font-size:21px}td,th{padding:10px}main{width:92vw;padding-top:20px}.legend{font-size:14px}.scroll{background:linear-gradient(to left,#eaf3f388,transparent 15px),white}}@media print{button,nav{display:none}article,table,.sheet{break-inside:avoid}}
.stages{display:none;gap:5px;flex-wrap:wrap;margin:9px 0}.stages button{color:#28454e;background:#e1e9ea;font-size:13px;padding:4px 9px}.stages button[aria-pressed=true]{background:#0b6e66;color:white}.stages button:focus-visible{outline:2px solid #a65b12}.sheet{scroll-margin-top:12px}.jump{margin:16px 0 22px;gap:10px}.jump a{background:#e0ecea;padding:5px 11px;border-radius:7px}
</style></head><body><main>''']
    page.append(f'<header><b>MOTION200　 /　QWEN3.5-9B</b><nav><a href="#loss">验证损失</a><a href="#data">思考长度</a><a href="#films">成片对照</a><a href="#examples">逐题预览</a><a href="#weights">模型权重</a><a href="#source">数据下载</a></nav><small>北京时间 {stamp}</small></header>')
    page.append('<h1>带思考的 LoRA 训练对照</h1><p>同一 Qwen3.5-9B 基座独立训练两次。BF16 · LoRA rank 16 · 三张 A100 · 各 1 轮。训练目标包括当步思考正文和工具调用。</p>')
    if audit:
        page.append('<div class="grid">')
        for q,k in groups:
            v=audit[q];d=v['training'];x=v['weighted']['nll']
            page.append(f'<article>{label(k)}<strong>损失降低 {x["reduction_pct"]:.1f}%</strong><small>{d["videos"]} 道训练题 · {d["rows"]:,} 条样本 · {d["updates"]} 步更新</small><p>{v["macro"]["nll"]["improved"]} / {len(v["tasks"])} 道验证题整体损失下降</p></article>')
        passed=sum(bool(r and not r['model_error'] and r['accepted'] and r['final_verdict']=='accept') for row in results.values() for r in row.values())
        rendered=sum(bool(r and not r['model_error'] and r['rendered']) for row in results.values() for r in row.values())
        title=f'{passed} / 12 通过验收' if total==12 else f'已评 {total} / 12'
        comment=f'已评完 12 次，渲染出 {rendered} 条最终视频。' if total==12 else escape(status.get(state,"等待成片对照"))+f'，已有 {passed} 次通过验收。'
        page.append(f'<article class="emph"><small>独立成片评测 · 3 组 × 4 题</small><strong>{title}</strong><p>{comment}</p></article></div>')
        if review.get('headline'):
            page.append('<article style="margin-top:16px"><h3>'+escape(review['headline'])+'</h3><p>'+escape(review['takeaway'])+'</p></article>')
        page.append('<section id="loss"><h2>01　对教师答案的预测</h2><p>表中为同一验证集上训练前后的负对数似然（NLL），按目标 Token 加权，越低越好。后半段包括工具调用、可选说明与结束符。两批教师答案不同，只在每一行内比较训练前后。</p>')
        page.append(table(['模型','验证题数','整体 NLL','思考段 NLL','后半段 NLL'],[[label(k),len(audit[q]['tasks'])]+[change(audit[q]['weighted'][v]) for v in ('nll','cot_nll','post_cot_nll')] for q,k in groups]))
        if extra:
            page.append('<h3>交叉打分 · 三套模型预测完全相同的答案</h3><p>两套适配器交换验证轨迹，按相同的目标 Token 比较两模型。每行粗体为较低的损失。</p>')
            data=[]
            for q,title in [('archive','旧轨迹'),('short','新轨迹')]:
                if q not in extra:continue
                r=extra[q]
                for metric,subtitle in [('nll','整体'),('cot_nll','思考'),('post_cot_nll','后半段')]:
                    values=[r['scores'][name][metric] for name in ('base','archive','short')]
                    data.append([title,subtitle]+[(f'<b>{v:.4f}</b>' if v==min(values) else f'{v:.4f}') for v in values])
            page.append(table(['验证集','部分','基座','旧数据 LoRA','新数据 LoRA'],data))
            if balanced:
                v=balanced['nll']['mean']
                w=balanced['post_cot_nll']['mean']
                page.append(f'<div class="notice"><b>把参考答案的长短因素分开看</b><br>两套模型在两个验证集上都优于基座。旧模型在旧答案上优势更明显。新模型在新答案的后半段有 {extra["short"]["comparison"]["post_cot_nll"]["short_wins"]} / {len(extra["short"]["tasks"])} 题更低。<br>只保留共同的 19 题，每题的两种答案各占一半，再让每题等权。整体 NLL 为基座 {v["base"]:.4f}、旧模型 {v["archive"]:.4f}、新模型 {v["short"]:.4f}。后半段两套 LoRA 很接近，分别为 {w["archive"]:.4f} 和 {w["short"]:.4f}。</div>')
            paired=[]
            for q,title in [('archive','旧轨迹'),('short','新轨迹')]:
                if q not in extra or not extra[q].get('comparison'):continue
                for metric,subtitle in [('nll','整体'),('cot_nll','思考'),('post_cot_nll','后半段')]:
                    stats=extra[q]['comparison'][metric]
                    lo,hi=stats['paired_interval95']
                    paired.append([title,subtitle,stats['archive_wins'],stats['short_wins'],f'{stats["mean_short_minus_archive"]:+.4f}',f'[{lo:+.4f}, {hi:+.4f}]'])
            if paired:
                page.append('<details><summary>比较两套 LoRA · 逐题胜负和不确定性</summary><p>先在每题内按目标 Token 加权，再让每题等权。差值为新模型减旧模型，负值表示新模型损失更低。95% 区间按题配对重采样 5,000 次。两批验证题有重叠，不能直接相加计为独立题数。</p>')
                page.append(table(['验证集','部分','旧模型胜','新模型胜','平均差值','95% 区间'],paired)+'</details>')
        if schedule:
            page.append('<details><summary>训练损失曲线与实际耗时</summary><p>折线为每 20 步的移动平均训练损失，两图纵轴相同。每个点来自不同样本，训练损失的变化要结合固定验证集判断。</p>')
            page.append(training_plot(schedule))
            page.append(table(['模型','参数更新时间','含前后验证','训练输入与目标 Token','最长序列','单卡峰值分配'],[[label(k),duration(v['steps_seconds']),duration(v['baseline_to_finish_seconds']),fmt(v['model_tokens']),fmt(v['max_length']),f'{v["max_gpu_allocated_gib"]:.2f} GiB'] for q,k in groups for v in [schedule[q]]]))
            page.append(f'<p>新批次参数更新时间减少 {schedule["update_time_reduction"]:.1%}。两批样本数、目标长度和更新步数均有变化。时长按训练日志计算，不含排队、数据生成和预加载等待时间。两次均使用 AdamW、有效批量 3、峰值学习率 8 × 10⁻⁵。</p></details>')
        page.append('<details><summary>按动作查看 · 写入、修改和提交</summary>')
        rows=[]
        for q,k in groups:
            for t,title in [('write','写入'),('edit','修改'),('finish','提交')]:
                d=audit[q]['by_action'][t]
                rows.append([label(k),title,d['n'],change(d['cot_nll']),change(d['post_cot_nll']),f"{d['improved']['post_cot_nll']} / {d['n']}"])
        page.append(table(['模型','动作','样本','思考段 NLL','后半段 NLL','后半段改善'],rows))
        page.append('<p>两批各有 3 个步骤的后半段损失上升，均为修改操作。带写入的组合调用归入写入组。对教师答案预测得更准，仍需结合自主成片来判断任务能力。</p></details>')
        page.append('<details><summary>按题查看 · 每道验证题的损失变化</summary><p>同一题号两批的参考答案可能不同。每行以本批教师轨迹计算。</p>')
        page.append(table(['模型','题号','整体 NLL','思考段 NLL','后半段 NLL'],[[label(k),escape(t),change(r['nll']),change(r['cot_nll']),change(r['post_cot_nll'])] for q,k in groups for t,r in audit[q]['tasks'].items()]))
        page.append('</details></section><section id="data"><h2>02　训练样本的思考长度</h2>')
        v=audit['paired_training']
        page.append(f'<p>对齐两批共同入训的 {v["tasks"]} 道题，{v["shorter"]} 道的思考总量减少，合计少了 <b>{v["reduction_pct"]:.1f}%</b>。这里统计筛选后入训的思考正文。实际推理开销请看成片对照。</p><div class="pair">')
        for title,field in [('每题思考 Token 中位数','median'),('每题思考 Token 第 90 百分位','p90')]:
            page.append(f'<article><b>{title}</b>')
            scale=max(v['old'][field],v['new'][field])
            for (q,k),batch in zip(groups,['old','new']):
                val=v[batch][field]
                page.append(f'<div class="legend">{label(k)}<span>{fmt(val)}</span></div><div class="bar {q}"><span style="width:{val/scale*100:.2f}%"></span></div>')
            page.append('</article>')
        page.append('</div>')
        page.append(table(['完整训练集','思考监督 Token','后半段监督 Token','思考占比','超过 1 万思考 Token 的步骤'],[[label(k),fmt(d['cot_tokens']),fmt(d['post_cot_tokens']),f"{d['cot_share']:.1%}",f"{d['per_step']['over_10k']} / {fmt(d['rows'])}"] for q,k in groups for d in [audit[q]['training']]]))
        if all(audit[q]['training'].get('stages') for q,k in groups):
            page.append('<details><summary>拆开看 · 思考主要花在哪一步</summary><p>按各批入训的步骤分组。计数按步骤，分位数单位为思考 Token。两批步骤数不同，个别题也可能重写规划。新提示的规划预算是 4,096，属于软提示，仍会出现超长输出。</p>')
            breakdown=[]
            for stage,title in [('plan_only','单独写规划'),('plan_with_code','规划和代码一起写'),('shared','共享组件'),('segment','动画片段'),('repair','修改'),('finish','提交')]:
                pair=[audit[q]['training']['stages'][stage] for q,k in groups]
                breakdown.append([title]+[f'{v["n"]:,}' for v in pair]+[fmt(v['median']) for v in pair]+[fmt(v['p90']) for v in pair])
            page.append(table(['阶段','旧样本数','新样本数','旧中位数','新中位数','旧 P90','新 P90'],breakdown))
            page.append('<p>单写规划时的中位数从 22,668 降到 2,986。但新数据仍有 41 / 136 个单写规划的步骤超过 1 万 Token。共享组件的中位数反而更高，不能概括为所有步骤都缩短了。</p></details>')
        page.append(f'<p class="note">新批次共生成 {prog.get("ended",200)} 题，{prog.get("accepted",185)} 题通过技术验收。按题隔离训练与验证，训练规模、内容与提示均有差异，不能单独归因于思考预算。</p></section>')
    page.append('<section id="films"><h2>03　同题成片对照</h2><p>4 道题的题号、原文及来源标识均与两批数据无重叠。三组统一开启思考，使用短思考提示、种子 1217、温度 0.4、重复惩罚 1.10 和最多 15 步。技术验收检查可交付性，画面按题目要求另行复核。</p>')
    if state in ('eval_waiting_for_login','error'):
        page.append('<p class="notice">两次训练与独立验证均已完成。'+('等待恢复 Lovelace 登录后运行成片评测。' if state=='eval_waiting_for_login' else '成片评测中断，未生成的结果不计为模型失败。')+'</p>')
    versus=[]
    for k in models:
        rows=[r for r in results[k].values() if r and not r['model_error']]
        if rows:
            tokens=[r['reasoning_tokens'] for r in rows if r['reasoning_tokens'] is not None]
            versus.append([label(k),f'{len(rows)} / 4',sum(r['rendered'] for r in rows),sum(r['accepted'] and r['final_verdict']=='accept' for r in rows),f"{statistics.mean(r['steps'] for r in rows):.1f}",fmt(statistics.median(tokens)) if tokens else '统计中',f"{sum(r['format_errors'] for r in rows)} / {sum(r['tool_errors'] for r in rows)}"])
        else:versus.append([label(k),'0 / 4','—','—','—','—','—'])
    page.append(table(['模型','有效题','已渲染','通过验收','平均步数','思考 Token 中位数','格式 / 工具错误'],versus))
    page.append('<p class="note">思考量按 Qwen 分词器统计模型服务标为推理的字段，包含触发格式重试的回复。任务提前失败也会减少 Token，不能直接视为效率提升。每组只有 4 题，仅作小样本试验。</p>')
    if planning:
        a,b=[planning[m] for m in ('qwen-archive','qwen-short')]
        page.append('<h3>同一个终点 · 写出第一份能编译的规划</h3>')
        page.append(f'<p>两套 LoRA 都在 4 题上做到了这一步。到编译器首次生成主题和根组件为止，实际思考总量从 {fmt(a["totals"]["thought"])} 降到 {fmt(b["totals"]["thought"])}，减少 <b>{planning["reduction"]["thought"]:.1%}</b>。{planning["shorter"]} / 4 题减少。规划阶段总输出减少 {planning["reduction"]["response"]:.1%}。</p>')
        entries=[]
        for i,t in enumerate(ids):
            x,y=a['tasks'][t],b['tasks'][t]
            entries.append([names[i],x['calls'],y['calls'],fmt(x['thought']),fmt(y['thought']),f'{1-y["thought"]/x["thought"]:.1%}'])
        page.append(table(['题目','旧调用数','新调用数','旧思考 Token','新思考 Token','降幅'],entries))
        page.append('<p class="note">计入从第一条回复开始的所有格式重试与规划重写，两套模型到此时都只写过规划文件。编译通过只说明字段及结构满足要求。样本很少，合计变化主要来自两道倒计时题。</p>')
    if measurements:
        totals=measurements['models']
        page.append('<h3>每组 4 题分别走到了哪一步</h3>')
        page.append(table(['模型','写出片段代码','产生检查预览','预览曾通过','调用提交','成片通过'],[[label(m)]+[str(totals[m][field])+' / 4' for field in ('wrote_segment','previewed','preview_accepted','called_finish','technical_pass')] for m in models]))
        page.append('<p class="note">写出片段代码按工作区内有非空的 Segment 文件统计。检查器返回预览帧说明代码能运行到检查环节。图中标为检查预览的静帧不计入成片。</p>')
        rows=[]
        for m in models:
            v=measurements['models'][m]
            rows.append([label(m),v['calls'],v['thought_calls'],fmt(v['thought_tokens']),fmt(v['completion_tokens']),fmt(v['median_output'])])
        page.append('<details><summary>展开查看 · 三套模型的实际生成开销</summary>'+table(['模型','模型调用','带思考的调用','思考合计','总输出 Token','每题总输出中位数'],rows)+'<p>总输出来自服务返回的用量。重试造成的额外输出计入统计。推理分段经本地重新分词，两者的切分可能略有差异。</p></details>')
        parsing=[[label(m),f'{v["valid_format_calls"]} / {v["calls"]}',f'{v["format_valid_rate"]:.1%}',v["missing_call"],v["inside_thought"],fmt(v['parsed_thought_per_call'])] for m in models for v in [measurements['models'][m]]]
        page.append('<details><summary>模型输出能否被工具执行</summary>'+table(['模型','格式有效调用','格式有效率','缺少调用','调用标记在思考字段','格式有效时每次平均思考 Token'],parsing))
        page.append('<p>格式有效指回复能被解析为协议允许的动作，与代码能否编译是两件事。若未得到工具调用而推理字段里出现工具标记，原评测仍按缺少调用计。这里没有把推理字段中的内容当作命令执行。</p></details>')
    if loops:
        total_checks=sum(value['items_arguments'] for exp in loops['reference'].values() for value in exp.values())
        total_hits=sum(len(value['hits']) for exp in loops['reference'].values() for value in exp.values())
        total_shapes=sum(len(value.get('shape_hits',[])) for exp in loops['reference'].values() for value in exp.values())
        repeats=[]
        for m in models:
            for kind in ['hits','shape_hits']:
                for item in loops['evaluation'][m].get(kind,[]):
                    matched=(fmt(item['consecutive_copies'])+' 次相同片段' if kind=='hits' else fmt(item['consecutive_lines'])+' 行同式计算')
                    repeats.append([label(m),names[ids.index(item['task'])],item['action'],fmt(item['reply_tokens']),fmt(item['thought_tokens']),matched,fmt(item['detected_by_item_tokens'])])
        if repeats:
            page.append('<details open><summary>输出为什么这么长 · 重复代码和重复修改</summary>')
            page.append(table(['模型','题目','调用','整次输出','其中思考','连续重复','发现时的参数 Token'],repeats))
            page.append('<p>仪表盘题中，旧模型重复写 SVG 路径，新模型在一次修改中重复列出相同的替换目标。竖屏倒计时中，旧模型连续写了大量乘加运算，每行只改变量名和数字。三次都触及单次输出上限，大部分 Token 用在工具参数里。</p>')
            page.append(f'<p>离线回放时分别检查两种情况。第一种要求同一组 items 内的相同片段连续重复至少 8 次，覆盖至少 1,024 个字符。第二种要求连续至少 32 行简单的 const 赋值表达式，略去变量名、数字和空格后结构相同。两批训练及验证共检查 {total_checks:,} 组参数，分别命中 {total_hits} 组和 {total_shapes} 组。</p>')
            page.append('<p class="note">最后一列按已保存的参数从开头分词，计到首次满足条件为止。两条规则针对已知失败事后设计，可能误报或漏报。此次推理没有提前中断，也没有据此重算验收成绩。</p></details>')
    elif ledger:
        repeats=[(m,names[ids.index(t)],e) for m in models for t,events in ledger[m]['tasks'].items() for e in events if e.get('svg_path_tags')]
        if repeats:
            page.append('<details><summary>超长回复 · 分清思考和重复代码</summary>')
            for m,title,e in repeats:
                page.append(f'<p>{models[m]} 在「{title}」的第 {e["call"]} 次回复中产生 {fmt(e["output"])} 个输出 Token，推理字段只有 {fmt(e["thought"])} 个 Token。工具参数里出现 {fmt(e["svg_path_tags"])} 次 <code>&lt;path</code>。这类开销需要在生成代码时处理，单独缩短思考无法解决。</p>')
            page.append('</details>')
    if edits:
        page.append('<details open><summary>修改代码时，哪些操作没有真正写入</summary><p>按原顺序在内存中还原每次写入后的文件，并核对内容哈希。每次 edit 可以包含多处替换。原文必须在指定文件里恰好出现一次，任何一处失败，整次修改都会回滚。</p>')
        stats={k:edits['models'][k]['totals'] for k in models}
        rows=[]
        for k,s in stats.items():
            a=s['outcomes']
            groups_by_size=[]
            for bucket in s['by_batch_size'].values():
                groups_by_size.append(f'{bucket["saved"]} / {bucket["edits"]}' if bucket['edits'] else '—')
            rows.append([label(k),f'{a.get("saved",0)} / {s["edits"]}',a.get('missing',0),a.get('ambiguous',0),a.get('unchanged',0)+a.get('other',0),*groups_by_size])
        page.append(table(['模型','已写入 / 总修改','找不到原文','多处匹配','其他未写入','只改 1 处','改 2–3 处','改 4 处以上'],rows))
        s=stats['qwen-short']
        x=s['missing_details']
        page.append(f'<p>新模型的 {s["outcomes"]["missing"]} 次零匹配中，{x.get("older_version",0)} 次能在文件的旧版本找到原文，{x.get("earlier_item_in_batch",0)} 次在同一批的前序替换之前仍能找到。另有 {x.get("only_after_removing_space",0)} 次删掉所有空白后才匹配，剩下 {x.get("other",0)} 次未定位。仅统计每次修改最先出错的一处。</p>')
        page.append('<p class="note">后三列为按替换数量分组后的写入次数与尝试次数。已写入的代码仍可能有类型或画面问题。每组的题目难度和执行阶段不同，不能据此断定少改几处一定更好。回放没有修改原始文件，也没有放宽匹配条件。</p></details>')
    if repairs:
        page.append('<details><summary>单步修复小测 · 三套模型面对同一份报错</summary><p>从基座最后失败的步骤中挑出 3 个纯文本状态，各复制一份相同的代码、历史与检查反馈。每个模型只允许一次回复，上限 4,096 个输出 Token。只检查能否通过当时的检查环节，结果单列。3 个状态均来自基座已知失败，存在选择偏差，不能外推为总体修复率。两套 LoRA 均发出可执行动作。旧模型有 2 次通过当前环节，新模型为 0 次。</p>')
        cases=['pp-v40-0097','pp-v4-0247r','pp-v150-G307']
        def diag(item):
            if item['passed_stage'] and item['issue']=='segment':return '<b>类型通过</b>，预览拒收' if 'REJECT' in item.get('feedback','') else '<b>类型通过</b>'
            if item['passed_stage']:return '<b>通过当前检查</b>'
            if item['error']:return {'missing_call':'缺少工具调用','truncated':'达到输出上限','schema':'字段格式错误','invalid_json':'工具参数无效'}.get(item['error'],escape(item['error']))
            return escape(item.get('feedback') or '未修复')
        page.append(table(['固定的报错位置','基座','旧 LoRA','新 LoRA'],[[title]+[diag(next(x for x in repairs['results'] if x['task']==t and x['model']==m)) for m in models] for t,title in zip(cases,['仪表盘 · 共享组件','数据队列 · 片段类型','印刷倒计时 · 调色板'])]))
        page.append('</details>')
    if (here/'boundary_literal.json').is_file() and (here/'boundary_probe.json').is_file():
        page.append('<details><summary>排查基座的工具调用为何落入思考字段</summary><p>选取 3 个不含图片的终止步骤，固定当时的上下文和基座写出的工具标记之前的文本。保留原有两个换行时，基座 3 次都把 <code>&lt;tool_call&gt;</code> 排在下一个 Token 的首位，思考尚未闭合。两套 LoRA 均没有把这个标记排入前 20。换成训练格式里的单个换行后，三组都把 <code>&lt;/think&gt;</code> 排到首位。</p><p>这是事后挑选失败位置的单 Token 预测检查，未执行任何工具，也没有修改实际评分。不能由此推断只改换行就能交片。</p></details>')
    if review.get('summary'):page.append('<p>'+escape(review['summary'])+'</p>')
    if review.get('next'):
        page.append('<div class="notice"><b>下一轮怎么验证</b><br>'+escape(review['next'])+'</div>')
    page.append('<h3 id="examples">逐题查看预览和轨迹</h3><nav class="jump">'+''.join(f'<a href="#case-{i+1}">{i+1:02}　{title}</a>' for i,title in enumerate(names))+'</nav>')
    for i,(tid,title) in enumerate(zip(ids,names)):
        page.append(f'<div class="sheet" id="case-{i+1}"><div class="row"><h3>{i+1:02}　{title}</h3><small>{escape(tid)}</small></div><p>{briefs[i]}</p><div class="grid">')
        for key in models:
            path=here/'paired'/key/tid
            r=results[key][tid]
            page.append(f'<article>{label(key)}')
            if r:
                result='服务异常' if r['model_error'] else '通过验收' if r['accepted'] and r['final_verdict']=='accept' else '已渲染，未通过' if r['rendered'] else '未成片'
                video=path/'out/final.mp4'
                if not video.is_file():
                    artifact=get(path/'run_summary.json').get('artifact')
                    if artifact and isinstance(artifact,str):
                        candidate=(path/artifact).resolve()
                        if candidate.is_relative_to(path.resolve()) and candidate.suffix=='.mp4':video=candidate
                if video.is_file():page.append(f'<video controls muted playsinline preload="metadata" src="{video.relative_to(root)}"></video>')
                elif not r['rendered']:page.append(previews(path))
                tok=r.get('reasoning_tokens')
                page.append(f'<p>{result} · {r["steps"]} 步</p><small>思考 {fmt(tok) if tok is not None else "统计中"} Token</small>')
                if r.get('llm_usage'):
                    page.append(f'<br><small>总输出 {fmt(r["llm_usage"]["completion_tokens"])} Token · 格式错误 {r["format_errors"]} 次 · 工具错误 {r["tool_errors"]} 次</small>')
                if not r['rendered']:
                    stop=r.get('stop','')
                    why={'bad_format':'连续三次格式错误','step_limit':'达到 15 步上限','repeated_failure':'重复报错，未推进','context_limit':'上下文达到上限','verification_failed':'最终检查未通过'}.get(stop,stop)
                    page.append(f'<p class="note">停止原因　{escape(str(why)[:95])}</p>')
                if video.is_file():page.append(f'<p><a href="{escape(str(video.relative_to(root)))}" target="_blank">单独查看 MP4 ↗</a></p>')
                comment=review.get('tasks',{}).get(tid,{}).get(key)
                if comment:page.append(f'<p>{escape(comment)}</p>')
                refs=[]
                for fn,title0 in [('run_summary.json','运行摘要'),('trace/turns.json','动作轨迹'),('trace/calls.jsonl','全部回复')]:
                    f0=path/fn
                    if f0.is_file():refs.append(f'<a href="{escape(str(f0.relative_to(root)))}">{title0}</a>')
                if refs:page.append('<div class="links"><small>'+'　'.join(refs)+'</small></div>')
            else:
                stats=path/'trace/calls.jsonl'
                info='等待成片结果'
                if stats.exists():
                    calls=[v for v in stats.read_text().splitlines() if v.rstrip().endswith('}')]
                    info=f'已返回 {len(calls)} 次模型调用，任务进行中'
                elif (path/'trace/context.json').exists():info='正在生成第一步'
                page.append(f'<div class="blank">{info}</div>')
            page.append('</article>')
        page.append(f'</div><details><summary>查看原题</summary><p>{escape(tasks[i]["prompt"])}</p></details>')
        if any(ledger.get(m,{}).get('tasks',{}).get(tid) for m in models):
            page.append('<details><summary>逐步排查 · 模型调用、工具和检查反馈</summary><p>同一步可能因格式问题重试多次。思考列按推理字段分词，输出列按请求用量计。</p>')
            for m in models:
                events=ledger.get(m,{}).get('tasks',{}).get(tid,[])
                if not events:continue
                page.append(label(m))
                page.append(table(['调用','步骤','动作','文件','反馈','思考','输出'],[[e['call'],e['step'],escape(e['action']),'<br>'.join(map(escape,e['files'])) or '—',escape(e['feedback']),fmt(e['thought']),fmt(e['output'])] for e in events]))
            page.append('</details>')
        page.append('</div>')
    page.append('</section>')
    links=[]
    if weights:
        page.append('<section id="weights"><h2>04　独立 LoRA 权重</h2><p>两个 ZIP 各含一套 PEFT 适配器、训练指标和校验清单，均需另配 Qwen/Qwen3.5-9B 原始基座。使用 BF16 基座训练，适配器矩阵以 FP32 保存。每套 40,108,032 个参数，400 个张量均已核对。</p><div class="pair">')
        for q,k in groups:
            w=weights[q]
            if not (root/w['file']).is_file():continue
            page.append(f'<article>{label(k)}<p><a href="{escape(w["file"])}" download>下载适配器 ZIP · {w["size"]/2**20:.1f} MiB</a></p><small>权重 SHA-256　<code>{w["weights_sha256"][:16]}…</code></small></article>')
        page.append('</div>')
        if (here/'serving_audit.json').is_file():
            page.append('<details><summary>评测时的加载校验</summary><p>vLLM 0.18.0 为 Qwen3.5 的线性注意力层分配了四段基础输出。训练时该层的 LoRA 按 QKV 和 Z 分为两组。推理入口只调整了对应缓冲区的分组方式，未修改基座、适配器或公共环境。三个推理进程均核验了两套适配器各 200 个非零投影。三卡上同一模型的单 Token 探测首选相同，但部分候选概率随批次浮动，固定种子无法保证逐 Token 一致。</p></details>')
        page.append('</section>')
    for path,caption in [('adapter_manifest.json','权重校验值'),('training_steps.csv','训练步骤 CSV'),('planning_audit.json','同题规划用量'),('cross_scores.json','交叉评分'),('cross_per_video.csv','逐题交叉评分 CSV'),('balanced_scores.json','共同题等权结果'),('comparison.json','成片指标'),('video_audit.json','成片文件核验'),('replica_check.json','推理一致性探测'),('serving_audit.json','权重加载与脚本校验'),('video_runs.csv','逐题成片 CSV'),('visual_review.json','画面复核记录'),('action_ledger.json','逐步动作记录'),('boundary_literal.json','原始换行检查'),('boundary_probe.json','单换行检查'),('repair_probe.json','独立修复小测'),('repetition_audit.json','参数重复检查'),('edit_audit.json','修改回放核验')]:
        if (here/path).is_file():links.append(f'<a href="retrain_v3/{path}">{caption}</a>')
    page.append('''<footer id="source"><b>核对原始记录</b><div class="links"><a href="retrain_v3/per_video_validation.csv">逐题验证 CSV</a><a href="retrain_v3/validation_audit.json">统计详情</a><a href="archive_cot_trial/results/agent/metrics.json">旧模型训练指标</a><a href="retrain_v3/results/agent/metrics.json">新模型训练指标</a><a href="progress.json">运行状态</a>'''+''.join(links)+'''</div></footer>
<script>
for(const gallery of document.querySelectorAll('.gallery')){
 const buttons=Array.from(gallery.querySelectorAll('button'))
 const stages=Array.from(gallery.querySelectorAll('.still-stage'))
 if(buttons.length!==stages.length)continue
 const show=i=>stages.forEach((stage,j)=>{stage.hidden=j!==i;buttons[j].setAttribute('aria-pressed',i===j?'true':'false')})
 buttons.forEach((b,i)=>b.onclick=()=>show(i))
 gallery.querySelector('.stages').style.display='flex'
 show(stages.length-1)
}
for(const row of document.querySelectorAll('.sheet')){const videos=[...row.querySelectorAll('video')];if(videos.length<2)continue;const b=document.createElement('button');b.textContent='从头同步播放';b.onclick=()=>{for(const v of document.querySelectorAll('video'))v.pause();for(const v of videos){v.currentTime=0;v.muted=true;v.play().catch(()=>{})}};row.querySelector('.row').appendChild(b)}</script></main></body></html>''')
    tmp=root/f'.report-{os.getpid()}.tmp'
    tmp.write_text(''.join(page))
    tmp.replace(root/'comparison.html')
if __name__=='__main__':build()
