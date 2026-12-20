"""Render the local report, checked for complete paired runs before final publication."""
from pathlib import Path
import os,html,json,re,sys,urllib.parse
os.chdir(Path(__file__).resolve().parent)
load=lambda name:json.loads(Path(name).read_text())
esc=html.escape
tasks={r['task_id']:r for r in map(json.loads,open('eval_tasks.jsonl'))}
names=dict(zip(tasks,['雷达与线索面板','数据通道扩容','自行车赛倒计时','印刷展倒计时','月亮城片头','串珠加载动画','天鹅队像素标志','中文早鸟票提醒']))
modes=['agent','pipeline']
versions=['base','v1','v2']
labels=dict(base='基座',v1='第一轮',v2='第二轮')
stats=load('data/stats.json')
summary=load('benchmark_summary.json')
runs=summary['runs']
detail={(r['task'],r['mode'],r['variant']):r for r in runs}
assert len(detail)==48==len(runs)
links=set()
def link(p,label):
    links.add(str(p))
    return '<a href="'+esc(str(p),quote=True)+'">'+esc(label)+'</a>'
def path(p):
    links.add(str(p))
    return esc(str(p),quote=True)
def verdict(r):
    if r['success']:return '通过' if r['verdict']=='accept' else '成片 · 待复核'
    if r['rendered']:return '成片 · 未提交'
    return '未通过'
def explain(r):
    s=r.get('issue','')
    if r['success']:return '已通过完整解码。'+('尺寸和帧数与题目一致。' if r['media']['exact'] else '尺寸或帧数有偏差，请核对。')
    if r['rendered']:return '检查时可生成视频，Agent 在预算内没有成功提交。'
    if r['stop']=='plan':return '三次规划均未通过检查。'
    if not r['has_segment']:return '没有生成第一段动画代码。'
    if 'inputRange' in s:return '动画插值区间不符合要求。'
    if 'required_text_missing' in s:return '检查帧中缺少要求的文字或数字。'
    if 'required_text_faint' in s:return '指定文字未通过清晰度检查。'
    if 'overlap' in s:return '检查帧中内容发生重叠。'
    if 'empty_frame' in s:return '检查时出现空帧。'
    if 'SegmentScene' in s and 'export' in s:return '分段组件的导出方式不符合要求。'
    if 'is not defined' in s:return '使用了未定义的变量。'
    if 'Math.random' in s:return '使用了不允许的随机函数。'
    if 'Cannot read properties' in s:return '渲染时读取了不存在的属性。'
    if 'render failed' in s:return '渲染时发生错误。'
    if r['stop']=='step_limit':return '达到 15 步上限，未完成提交。'
    return '仍有未解决的审核问题。' if r['frames'] else '未完成编译或画面审核。'
def example(r):
    ws=Path(r['workspace'])
    content=''
    if r['rendered']:
        f=ws/'out/final.mp4'
        content=f'<video controls playsinline preload="metadata" src="{path(f)}#t=0.15"></video>'
    elif r['frames']:
        frames=sorted((ws/'out/audit').glob('frame_*.jpeg'))
        show=[frames[round(i*(len(frames)-1))] for i in (.21,.6,.85)]
        content='<div class="pics">'+''.join(f'<a href="{path(f)}"><img src="{path(f)}" loading="lazy" alt="检查帧 {f.stem}"></a>' for f in show)+'</div><small>部分检查帧 · 点击查看原图</small>'
    else:
        content='<div class="blank">'+('未生成检查帧' if r['has_segment'] else '缺少分段文件')+'</div>'
    small=[]
    if r['steps']:small.append(str(r['steps'])+' 步')
    if r['usage']:small.append(f"{r['usage']['completion_tokens']:,} 输出 tokens")
    extra=link(ws/'run_summary.json','详情')+' '+link(ws/'log.txt','日志')
    if r['rendered']:extra+=' '+link(ws/'out/final.mp4','视频')
    if r['has_segment']:extra+=' '+link(ws/'src/Segment_1.tsx','分段代码')
    return f"""<article class="case"><header>{labels[r['variant']]} <span class="{'ok' if r['success'] else 'bad'}">{verdict(r)}</span></header>{content}<p>{explain(r)}</p><small>{' · '.join(small)}</small><footer>{extra}</footer></article>"""
def render_mode(m):
    metr=load('results/'+m+'/metrics.json')
    verification=load('results/'+m+'/verified.json')
    vals=metr['validation']
    bench=summary['summary'][m]
    b={v:bench[v]['all'] for v in versions}
    assert all(z['trials']==8 for z in b.values())
    def change(k):
        return f"{100*(vals['v2'][k]/vals['v1'][k]-1):+.1f}%"
    r=stats[m+'_train']
    h=f"""<section id="{m}" class="mode">
    <div class="hero"><div><small>第二轮 · 技术验收</small><strong>{b['v2']['success']} <i>/ 8</i></strong><span>第一轮 {b['v1']['success']} / 8　基座 {b['base']['success']} / 8</span></div>
    <div><small>第二轮 · 验证损失</small><strong>{vals['v2']['nll']:.4f}</strong><span>比第一轮 {change('nll')}　{verification['task_wins_v1']} / 20 题下降</span></div>
    <div><small>覆盖全部必要文件的训练题</small><strong>{r['full']} <i>/ 177</i></strong><span>第一轮 {r['old_full']} 题　第二轮 {r['rows']:,} 条样本</span></div></div>
    <nav>{link(f'Qwen3.5-9B-{m}-LoRA-v2.zip','下载 '+m.capitalize()+' 权重')}{link('results/'+m+'/metrics.json','验证指标')}{link('results/'+m+'/verified.json','逐题损失与权重校验')}{link(m+'.log','训练日志')}</nav>
    <h2>从规划到成片</h2><p>8 道独立短题，每个组合每题生成一次。前 4 道沿用第一轮题目和已保存的基座、第一轮结果，后 4 道用三套权重重新生成。每次最多输出 16,384 tokens，关闭思考。</p>
    <div class="scroll"><table><thead><tr><th>权重</th><th>首轮规划成功</th><th>写出第一段</th><th>有检查帧</th><th>原 4 题通过</th><th>新增 4 题通过</th><th>总通过</th></tr></thead><tbody>"""
    for v in versions:
        x=b[v]
        h+=f"""<tr><td>{labels[v]}</td><td>{x['first_plan']}/8</td><td>{x['segment']}/8</td><td>{x['frame_preview']}/8</td><td>{bench[v]['original']['success']}/4</td><td>{bench[v]['extra']['success']}/4</td><td>{x['success']}/8</td></tr>"""
    h+='</tbody></table></div>'
    h+='<p>'+('Agent 最多 15 步。只有在预算内提交并通过独立复检、完整渲染，才计入通过。' if m=='agent' else 'Pipeline 规划及每个文件各有三次机会，最多两轮修改。审核结果允许渲染且渲染成功才计入通过。')+'两种模式都允许 REVIEW，表中计入被框架接受的待复核视频。检查帧可能来自中间版本。小样本结果无法代表全部题目或审美质量。</p>'
    if m=='agent':
        h+='<h3>工具调用</h3><div class="scroll"><table><thead><tr><th>权重</th><th>单次输出触顶 / 模型调用</th><th>成功写入 / 编辑尝试</th><th>累计输入 tokens</th><th>累计输出 tokens</th></tr></thead><tbody>'
        for v in versions:
            x=b[v]
            h+=f"""<tr><td>{labels[v]}</td><td>{x['agent_limit']} / {x['agent_calls']}</td><td>{x['edits_applied']} / {x['edits']}</td><td>{x['input_tokens']:,}</td><td>{x['output_tokens']:,}</td></tr>"""
        h+='</tbody></table></div>'
    h+='<h2>同一批验证样本</h2><div class="scroll"><table><thead><tr><th>验证范围</th><th>基座</th><th>第一轮</th><th>第二轮</th><th>相对第一轮</th></tr></thead><tbody>'
    for k,title in [('legacy_nll','旧版保留的样本'),('restored_nll','新恢复的样本'),('segment_nll','完整分段写入'),('nll','全部验证样本')]:
        h+=f'<tr><td>{title}</td>'+''.join(f'<td>{vals[v][k]:.4f}</td>' for v in versions)+f'<td>{change(k)}</td></tr>'
    h+=f"""</tbody></table></div><p>同一模式的三套权重都使用 {metr['eval_rows']} 条验证样本、{vals['v2']['targets']:,} 个答案 tokens。表中数字为按答案 token 加权的负对数似然，越低越好。分段写入与前两行存在交集。训练用了 {metr['steps']} 次同步更新，完整处理的最长训练序列为 {verification['max_length']:,} tokens。两种模式的任务不同，损失只在同一模式内对比。</p>
    <h2>逐题对照</h2><p>每行依次显示基座、第一轮和第二轮。视频可以直接播放。未生成视频的条目提供检查帧或诊断记录。</p>"""
    for i,(key,t) in enumerate(tasks.items()):
        h+=f'<div class="question"><small>0{i+1}　/　{"原题" if i<4 else "新增"}　/　{key}　/　{t["canvas"]["durationInFrames"]//30} 秒</small><h3>{names[key]}</h3><details><summary>查看原始题目</summary><p>{esc(t["prompt"])}</p></details><div class="examples">'
        h+=''.join(example(detail[key,m,v]) for v in versions)
        h+='</div></div>'
    return h+'</section>'
html=Path('template.html').read_text()
html=html.replace('<!--RESULTS-->',''.join(render_mode(m) for m in modes))
links.update(re.findall('(?:href|src)="([^"#]+)',html))
bad=[f for f in links if not Path(urllib.parse.unquote(f)).is_file()]
assert not bad,bad
Path('report.html').write_text(html)
print('Report verified',len(links),'local resources',len(detail),'runs')
