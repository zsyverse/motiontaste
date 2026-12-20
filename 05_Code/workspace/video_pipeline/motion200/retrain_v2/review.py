"""Score finished Agent clips. No inference, no rerendering and no model-generated scores."""
from pathlib import Path
import os, json, re, collections, math, sys, subprocess
from summary_agent import verify
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
read=lambda f: json.loads(Path(f).read_text())
write=lambda f,v: Path(f).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
TASKS=[json.loads(s) for s in Path('eval_tasks.jsonl').read_text().splitlines()]
TITLES=['雷达线索面板','数据通道扩容','自行车赛倒计时','印刷展倒计时','月亮城片头','串珠加载动画','天鹅队像素标志','手账市集早鸟票']
LABELS={'base':'基座','v1':'第一轮 LoRA','v2':'重训 LoRA','rep110':'重训 + 重复惩罚'}
MODELS={'base':'qwen-base','v1':'qwen-agent','v2':'qwen-agent-v2','rep110':'qwen-agent-v2'}
MODELS['short']='qwen-agent-v2'
CHECKS=read('visual_checks.json')
SCRIPTS=Path.home()/'.codex/skills/code-video/scripts'
def point(v,i):
    if v=='short':return Path('prompt_test')/TASKS[i]['task_id']
    if v=='rep110':return Path('sampling/v2')/TASKS[i]['task_id']
    if i<4 and v in ('base','v1'):
        return Path('../benchmark/agent')/('lora' if v=='v1' else v)/TASKS[i]['task_id']
    return Path('benchmark/agent')/v/TASKS[i]['task_id']

def inspect(f,c):
    info=verify(f,c)
    dur=c['durationInFrames']/c['fps']
    check=f.parent/'video_check.txt'
    sheet=f.parent/'sheet.jpg'
    prev=f.parent/'reviewed_sha256.txt'
    same=prev.exists() and prev.read_text().strip()==info['sha256']
    if not same or not check.exists():
        p=subprocess.run(['sh',str(SCRIPTS/'check_video.sh'),str(f),str(c['width']),str(c['height']),str(c['fps']),str(dur),str(dur)],capture_output=True,text=True)
        check.write_text(p.stdout+p.stderr)
        if p.returncode:print('CHECK FAILED',f,check)
    info['check_ok']='OK' in check.read_text().splitlines()
    info['warnings']=[s for s in check.read_text().splitlines() if s.startswith(('warn','FAIL'))]
    if not same or not sheet.exists():
        cols=6 if dur in (9,12) else 5 if dur==5 else 4
        w=196 if c['width']<c['height'] else 288
        p=subprocess.run(['sh',str(SCRIPTS/'contact_sheet.sh'),str(f),str(sheet),'0.5',str(cols),str(w)],capture_output=True,text=True)
        if p.returncode:
            subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(f),'-vf',f'fps=2,scale={w}:-2,tile={cols}x{math.ceil(2*dur/cols)}:padding=4:color=gray','-frames:v','1','-q:v','3',str(sheet)],check=True)
    prev.write_text(info['sha256']+'\n')
    return info

def failure(s,ws,hits,usage):
    msg=s.get('verification','') or ''
    if 'Non-numeric strings can only be interpolated' in msg:
        return f"把颜色值传给了数值插值函数。调用编辑工具 {s['tool_counts']['edit']} 次后，渲染仍然报错。"
    if s['stop']=='bad_format' and len(usage)>=3 and all("'name': 'read'" in c.get('format_error','') for c in usage[-3:]):
        return '代码没有通过检查。连续 3 次调用未提供的 read 工具，修复中止。'
    if not (ws/'src/Segment_1.tsx').exists():
        pre='有输出达到长度上限，' if hits else ''
        return pre+'没有写出第一段动画文件。'
    if ' is missing' in msg:return '缺少渲染所需的文件。'
    m=re.search(r'ReferenceError: ([\w.]+) is not defined',msg)
    if m:return '渲染时使用了未定义的 '+m[1]+'。'
    m=re.search(r"Cannot read properties of undefined \(reading '([^']+)'\)",msg)
    if m:return '渲染时读取不到 '+m[1]+' 属性。'
    cases=[('Math.random','使用了不允许的随机函数，未能通过检查。'),('inputRange','插值范围有误，无法计算动画。'),('required_text_missing','检查帧中缺少要求的文字或数字。'),('required_text_faint','指定文字在画面中看不清。'),('overlap','检查时发现元素重叠。'),('empty_frame','检查时出现空帧。'),('SegmentScene is not','没有正确导出分段组件。'),('module','项目打包或加载失败。'),('render failed','渲染出错，未导出视频。'),('FAILED','交付文件未通过检查。')]
    for pattern,text in cases:
        if pattern in msg:return text
    return '用完步骤，未能导出视频。' if s['stop']=='step_limit' else '未导出视频。'

def result(v,i):
    t=TASKS[i];ws=point(v,i)
    f=ws/'run_summary.json'
    if not f.is_file():return
    s=read(f)
    if s['stop'].startswith('model_error'):
        print('interrupted',ws);return
    assert s['prompt']==t['prompt'] and s['model']==MODELS[v],ws
    assert s['canvas']==[t['canvas']['width'],t['canvas']['height']] and s['duration_s']*30==t['canvas']['durationInFrames'],ws
    assert all(s['settings'][k]==val for k,val in dict(max_steps=15,temperature=0.4,thinking=False,max_tokens=16384).items()),ws
    if v in ('rep110','short'):assert 'repetition_penalty=1.10' in (ws/'log.txt').read_text()
    usage=[json.loads(line) for line in (ws/'trace/calls.jsonl').read_text().splitlines() if line.strip()]
    hit=sum(x.get('completion_tokens',0)>=16384 for x in usage)
    clipped_batches=0
    for call in usage:
        if call.get('completion_tokens',0)<16384:continue
        for tc in call['reply'].get('tool_calls') or []:
            try:
                batch=json.loads(tc['function']['arguments']).get('items')
                if isinstance(batch,str):
                    try:json.loads(batch)
                    except ValueError:
                        clipped_batches+=1
                        break
            except (ValueError,TypeError,KeyError,AttributeError):pass
    trace=read(ws/'trace/turns.json')
    errors=[op.get('result','') for t0 in trace for op in t0['ops'] if 'error TS' in op.get('result','')]
    last_ts=next((m[0] for e in reversed(errors) if (m:=re.search(r'src/[^\n]+?error TS[0-9]+: [^\n]+',e))),'')
    last_result=trace[-1]['ops'][-1].get('result','') if trace and trace[-1]['ops'] else ''
    errloc=re.search(r'src/([^\n(]+)\((\d+),\d+\): error (TS\d+)',last_result)
    wrong_read=sum("'name': 'read'" in c.get('format_error','') for c in usage)
    r=dict(variant=v,index=i,task=t['task_id'],title=TITLES[i],workspace=str(ws),sample='original' if i<4 else 'extra',
           model=s['model'],steps=s['steps'],calls=len(usage),limit=hit,stop=s['stop'],gate=s['final_verdict'],
           has_segment=(ws/'src/Segment_1.tsx').is_file(),submitted=bool(s['accepted']),mp4=bool(s.get('rendered')),
           wrong_read=wrong_read,cut_off_batch=clipped_batches,last_typescript_error=last_ts[:240],
           final_ts_location=({'source':errloc[1],'line':int(errloc[2]),'code':errloc[3]} if errloc else None),
           last_read_streak=bool(s['stop']=='bad_format' and len(usage)>=3 and all("'name': 'read'" in c.get('format_error','') for c in usage[-3:])),
           final_format_error=usage[-1].get('format_error','')[:240] if usage else '',
           motion=False,usable=False,outcome='no_video',note='',why=s.get('verification','')[:1200])
    clip=ws/'out/final.mp4'
    assert r['mp4']==clip.is_file(),ws
    if not r['mp4']:
        r['note']=failure(s,ws,hit,usage)
        if r['last_read_streak'] and r['final_ts_location']:
            loc=r['final_ts_location']
            r['note']=f"{loc['source']} 第 {loc['line']} 行仍有 {loc['code']} 错误。连续 3 次调用未提供的 read 工具，修复中止。"
        elif not r['has_segment'] and clipped_batches:
            r['note']=f'{clipped_batches} 次输出达到上限且文件参数不完整。第一段动画文件没有写入。'
        elif last_ts and r['note'].startswith(('项目打包','渲染出错','交付文件')):
            for phrase,meaning in [('TS2657','JSX 中多个相邻元素缺少外层容器。'),('TS2588','试图给只读常量重新赋值。'),('TS2307','引用的模块不存在。'),('TS2769','提供给组件的参数类型不匹配。'),('TS2339','代码引用了不存在的属性或组件。')]:
                if phrase in last_ts:r['note']=meaning+'最终未导出。';break
        return r
    info=inspect(clip,t['canvas'])
    r['media']=info
    verdict=CHECKS.get(info['sha256'])
    if not verdict:
        print('待核看',clip,info['unique_frames'],'/',info['nb_frames'],info['sha256'])
        r.update(outcome='pending',note='已导出，等待核看原片。');return r
    assert verdict['outcome'] in ('pass','partial','fail')
    assert isinstance(verdict['motion'],bool) and all(isinstance(z,bool) for z in verdict['checks'])
    assert len(verdict['checks'])==len(t['meta']['checks']),ws
    assert not verdict['motion'] or info['unique_frames']>1
    assert verdict['outcome']!='pass' or (info['check_ok'] and info['exact'] and verdict['motion'] and all(verdict['checks'])),ws
    r.update(verdict,usable=verdict['outcome']=='pass')
    return r

def summarize(rows):
    def n(k):return sum(bool(r[k]) for r in rows)
    return dict(completed=len(rows),first_segment=n('has_segment'),exported=n('mp4'),automatic=n('submitted'),
                visible_motion=n('motion'),usable=n('usable'),partial=sum(r['outcome']=='partial' for r in rows),
                static=sum(r.get('media',{}).get('unique_frames')==1 for r in rows),pending=sum(r['outcome']=='pending' for r in rows),
                invalid_read_trials=n('wrong_read'),invalid_read_calls=sum(r['wrong_read'] for r in rows),halted_by_read=n('last_read_streak'),cut_off_trials=n('cut_off_batch'),cut_off_calls=sum(r['cut_off_batch'] for r in rows),
                reached_limit=n('limit'),limit_calls=sum(r['limit'] for r in rows),calls=sum(r['calls'] for r in rows),
                submitted_usable=sum(r['submitted'] and r['usable'] for r in rows))
def collect(final=False):
    rows=[]; totals={}
    for v in LABELS:
        group=[r for i in range(len(TASKS)) if (r:=result(v,i))]
        rows+=group
        totals[v]={part:summarize([r for r in group if part=='all' or r['sample']==part]) for part in ('all','original','extra')}
        print(v,totals[v]['all'])
    done=len(rows)==len(TASKS)*len(LABELS) and all(r['outcome']!='pending' for r in rows)
    extra=[r for i in (4,5) if (r:=result('short',i))]
    extra_done=len(extra)==2 and all(r['outcome']!='pending' for r in extra)
    if final:assert done and extra_done
    bench=dict(complete=done,summary=totals,runs=rows,diagnostic=dict(complete=extra_done,summary=summarize(extra),runs=extra))
    if extra:print('separate diagnostic',bench['diagnostic']['summary'])
    write('film_results.json',bench)
    return bench
if __name__=='__main__':collect('--final' in sys.argv)
