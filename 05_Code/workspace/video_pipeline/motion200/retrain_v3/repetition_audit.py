"""Offline checks for verbatim cycles and consecutive same-shape declarations in items."""
import json, re, math
from video_audit import HERE,MOTION,lines,read,resources,MODELS,tasks

def first_block(s):
    # Sample start offsets every 32 characters, confirm exact equality for at least 8 cycles / 1024 characters.
    # A missed cycle is possible; a reported cycle is always checked verbatim.
    for i in range(0,len(s)-1023,32):
        needle=s[i:i+64]
        j=s.find(needle,i+1,min(i+1088,len(s)))
        if j<0:continue
        period=j-i
        n=max(8,math.ceil(1024/period))
        if i+n*period>len(s):continue
        unit=s[i:j]
        if s[i:i+n*period]!=unit*n:continue
        count=n
        while s.startswith(unit,i+count*period):count+=1
        return dict(offset=i,period_chars=period,consecutive_copies=count,confirmed_chars=count*period,detected_by=i+n*period)
    return None

def first_shape(s):
    """Supplement the exact scan. Preserve operators, ignore names and numeric values.

    Work on saved JSON directly, even if a capped response lacks its final delimiters.
    Do not turn this offline diagnostic into a tool execution rule.
    """
    last=None
    streak=0
    start=0
    match=None
    for sep in re.finditer(r'\\n|\n|\Z',s):
        line=s[start:sep.start()].strip()
        shape=None
        if (line.startswith('const ') and len(line)<=300 and
                re.fullmatch(r'const\s+[A-Za-z_$][\w$]*\s*=\s*[\w$.*+/()|&^<>%~ -]+;?',line)):
            shape=re.sub(r'[A-Za-z_$][\w$]*|\d+(?:\.\d+)?',lambda m:'N' if m[0][0].isdigit() else 'V',line[6:])
            shape=re.sub(r'\s+','',shape).rstrip(';')
        if not shape or shape!=last:
            if match:return match
            streak=0
            offset=start
        if shape:
            streak+=1
            if streak==32:
                match=dict(offset=offset,shape=shape,detected_by=sep.start())
            if match:
                match.update(consecutive_lines=streak,confirmed_chars=sep.start()-offset)
        start=sep.end()
        last=shape
    return match

def normalized(it):return it if isinstance(it,str) else json.dumps(it,ensure_ascii=False)
def training_items(s):
    out=re.findall('<parameter=items>\\n(.*?)\\n</parameter>',s.split('</think>')[-1],re.S)
    for v in out:
        obj=json.loads(v)
        assert isinstance(obj,list)
        yield normalized(obj)
def reply_items(c):
    for call in (c.get('reply') or {}).get('tool_calls') or []:
        func=call.get('function') or {}
        args=func.get('arguments') or {}
        if isinstance(args,str):
            try:args=json.loads(args)
            except json.JSONDecodeError:continue
        if isinstance(args,dict) and 'items' in args:
            yield func.get('name'),normalized(args['items'])
def audit(partial=False):
    tok,_=resources()
    summary={}
    for kind,path in [('archive',MOTION/'archive_cot_trial'),('short',HERE)]:
        detail={}
        for split in ['train','val']:
            total=0;hits=[];shapes=[]
            for r in lines(path/'data'/f'agent_{split}.jsonl'):
                pieces=list(training_items(r['answer']))
                if r['kind']!='finish':
                    assert pieces,(r['task'],r['index'])
                for item in pieces:
                    total+=1
                    hit=first_block(item)
                    if hit:hits.append(dict(task=r['task'],idx=r['index'],**hit))
                    shape=first_shape(item)
                    if shape:shapes.append(dict(task=r['task'],idx=r['index'],**shape))
            detail[split]=dict(items_arguments=total,hits=hits,shape_hits=shapes)
            print(kind,split,total,'exact',len(hits),'shape',len(shapes))
        summary[kind]=detail
    observed={}
    for model in MODELS:
        total=0;hits=[];shapes=[]
        for t in tasks():
            file=HERE/'paired'/model/t/'trace/calls.jsonl'
            if not file.exists() and partial:continue
            for c in lines(file):
                for tool,item in reply_items(c):
                    total+=1
                    for hit,collection in [(first_block(item),hits),(first_shape(item),shapes)]:
                        if not hit:continue
                        thought=(c.get('reply') or {}).get('reasoning_content') or ''
                        row=dict(task=t,call=c['call'],action=tool,reply_tokens=c['completion_tokens'],
                            thought_tokens=len(tok.encode(thought,add_special_tokens=False).ids),
                            args_chars=len(item),detected_by_item_tokens=len(tok.encode(item[:hit['detected_by']],add_special_tokens=False).ids),
                            argument_path_fields=item.count('"path"'),svg_paths=item.count('<path'),**hit)
                        collection.append(row)
                        print(model,row)
        observed[model]=dict(items_arguments=total,hits=hits,shape_hits=shapes)
    if not partial:
        (HERE/'repetition_audit.json').write_text(json.dumps(dict(method='non-streaming retrospective scan, stride 32 chars, exact contiguous cycle up to 1024 chars, 8+ copies and 1024+ characters in one items argument',
            shape_method='Post hoc secondary scan. First 32+ consecutive single-line const expressions of the same form, ignoring identifiers, numbers, whitespace and optional semicolon. Only simple expressions <=300 characters. May flag valid code or miss repetition.',
            reference=summary,evaluation=observed),indent=2)+'\n')
if __name__=='__main__':audit()
