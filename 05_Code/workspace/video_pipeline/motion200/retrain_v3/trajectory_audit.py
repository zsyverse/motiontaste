"""Small, content-free action ledger. Never run actions from the reasoning field."""
from video_audit import HERE,MODELS,resources,lines,read,tasks
from collections import Counter
from pathlib import Path
import json,re

def feedback(ops):
    labels=[]
    for op in ops:
        note=op.get('result','')
        if op['tool']=='finish':
            label='请求提交'
        elif note.startswith('error:'):
            if 'matches 0 times' in note:label='修改目标未找到'
            elif 'matches' in note and 'times' in note:label='修改目标不唯一'
            elif 'no changes' in note:label='没有生效的改动'
            else:label='工具调用失败'
        elif 'verdict: ' in note[:180]:
            label='预览 · '+note.split('verdict: ')[1].split()[0][:12]
        elif 'Missing files:' in note[:400]:
            label='检查通过，待补文件'
        elif 'FAILED' in note[:200] or 'error TS' in note[:500]:
            code=re.search(r'error (TS[0-9]+)',note[:500])
            if code:label='类型检查 · '+code.group(1)
            elif 'duration' in note[:350].lower():label='时长检查失败'
            elif 'palette' in note[:350].lower():label='调色板检查失败'
            elif 'must export' in note[:350]:label='组件导出不合规'
            elif 'valid JSON' in note[:350]:label='JSON 检查失败'
            else:label='检查未通过'
        elif 'images' in op:label='生成预览'
        else:label='已返回反馈'
        labels.append(label)
    return ' / '.join(dict.fromkeys(labels))

def ledger(d,tok):
    tr=d/'trace'
    if not (tr/'calls.jsonl').exists():return []
    turns=read(tr/'turns.json') if (tr/'turns.json').is_file() else []
    events=[]
    for line in (tr/'calls.jsonl').read_text().splitlines():
        if not line.strip() or not line.rstrip().endswith('}'):continue
        c=json.loads(line)
        thought=(c.get('reply') or {}).get('reasoning_content') or ''
        event=dict(call=c['call'],step=c['step'],prompt=c['prompt_tokens'],output=c['completion_tokens'],
            thought=len(tok.encode(thought,add_special_tokens=False).ids),format_error=c.get('error_kind'),files=[])
        if c['completion_tokens']>=10000:
            calls=(c.get('reply') or {}).get('tool_calls') or []
            payload=''.join(str(t.get('function',{}).get('arguments','')) for t in calls)
            path_count=payload.count('<path')
            if path_count>=100:event['svg_path_tags']=path_count
        err=event['format_error']
        if err:
            labels={'invalid_json':'工具参数 JSON 无效','schema':'字段格式错误','truncated':'输出达到上限','missing_call':'缺少工具调用'}
            msg=labels.get(err,err)
            if err=='missing_call' and '<tool_call>' in thought:msg='调用标记留在思考字段'
            event.update(action='未执行',feedback=msg)
        elif c['step']>len(turns):
            event.update(action='执行中',feedback='等待反馈')
        else:
            ops=turns[c['step']-1]['ops']
            files=[]
            for op in ops:
                value=op['args'].get('items',[])
                if isinstance(value,list):
                    for item in value:
                        if isinstance(item,dict) and item.get('path'):
                            files.append(Path(str(item['path'])).name[:58])
            event.update(action=' + '.join(o['tool'] for o in ops),feedback=feedback(ops),files=list(dict.fromkeys(files)))
        events.append(event)
    if (d/'run_summary.json').exists():
        s=read(d/'run_summary.json')
        assert len(events)==s['model_calls'] and sum(v['output'] for v in events)==s['llm_usage']['completion_tokens']
        assert len(turns)==s['steps']==sum(not e['format_error'] for e in events)
    return events
def main():
    tok,_=resources()
    report={}
    for model in MODELS:
        summary=Counter()
        videos={}
        for tid in tasks():
            d=HERE/'paired'/model/tid
            if not d.is_dir():continue
            events=ledger(d,tok)
            if not events:continue
            videos[tid]=events
            summary.update(e['feedback'] for e in events)
        report[model]=dict(feedback=dict(summary),tasks=videos)
        print(model,sum(summary.values()),summary.most_common(4))
    tmp=HERE/'action_ledger.tmp'
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(HERE/'action_ledger.json')
if __name__=='__main__':main()
