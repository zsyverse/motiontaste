"""Create paired action and code targets from the same verified workspaces."""
from pathlib import Path
import json,sys,hashlib,os
from PIL import Image
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pipeline.contract import build_shared_messages,build_segment_messages,workspace_media
from pipeline.planner_v1 import PLANNER_SYSTEM_PROMPT,build_planner_user_input
from harness.context import resources
from harness.three import TOOLS
from harness.run import _asset_snap
tok,fmt=resources()
out=ROOT/'pack'
(out/'images').mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text())
def wrap(messages,target,tools,d,kind):
    images=[]
    for m in messages+[target]:
        m.pop('reasoning_content',None)
        for c in m.get('tool_calls',[]):
            if 'function' not in c:
                c['function']={'name':c.pop('name'),'arguments':c.pop('arguments')}
                c['type']='function'
        if isinstance(m.get('content'),list):
            for part in m['content']:
                if part.get('type')=='image':
                    src=d/'trace'/part['file']
                    name=d.name+'_'+src.stem+'.jpg'
                    with Image.open(src) as im:
                        im.thumbnail((576,576))
                        im.convert('RGB').save(out/'images'/name,quality=92)
                    images.append(name)
    def render(ms,g):
        return fmt.render(messages=ms,tools=[{'type':'function','function':x} for x in tools],add_generation_prompt=g,enable_thinking=False)
    # Preserve the original task, state, most recent exchange and target verbatim.
    while tools and sum(m['role']=='assistant' for m in messages)>1:
        trial=render(messages+[target],False)
        if len(tok.encode(trial,add_special_tokens=False).ids)+324*len(images)<=13312:
            break
        j=next(i for i,m in enumerate(messages[3:],3) if m['role']=='assistant')
        cut=messages[2:j]
        ni=sum(p.get('type')=='image' for m in cut if isinstance(m.get('content'),list) for p in m['content'])
        first=sum(p.get('type')=='image' for p in messages[1]['content']) if isinstance(messages[1]['content'],list) else 0
        del images[first:first+ni]
        del messages[2:j]
        import re
        def fix(s):
            return re.sub(r'Last [0-9]+ complete exchanges follow', 'Last '+str(sum(m['role']=='assistant' for m in messages))+' complete exchanges follow',s)
        if isinstance(messages[1]['content'],list):
            for p in messages[1]['content']:
                if p.get('type')=='text':p['text']=fix(p['text'])
        else: messages[1]['content']=fix(messages[1]['content'])
    prompt=render(messages,True)
    full=render(messages+[target],False)
    assert full.startswith(prompt) and full.count('<|image_pad|>')==len(images)
    return dict(task=d.name,kind=kind,prompt=prompt,answer=full[len(prompt):],images=images,n=len(tok.encode(full,add_special_tokens=False).ids)+len(images)*324)
def pack(d):
    t=read(d/'task.json')
    p=read(d/'video_plan.json')
    theme=(d/'src/theme.ts').read_text()
    shared=(d/'src/Shared.tsx').read_text()
    norm=read(d/'video_plan.normalized.json')
    media=workspace_media(d)
    text=build_planner_user_input(t['prompt'],task_mode='I2V' if media else 'T2V',width=t['width'],height=t['height'],fps=30,target_duration_s=t['duration_s'],media_assets=media)
    user=[{'type':'text','text':text}]+[{'type':'image','file':_asset_snap(x)} for x in media] if media else text
    def code(ms,s,kind):return wrap(ms,{'role':'assistant','content':s},[],d,kind)
    pipe=[code([{'role':'system','content':PLANNER_SYSTEM_PROMPT},{'role':'user','content':user}],json.dumps(p,ensure_ascii=False),'plan'),code(build_shared_messages(p,theme),shared,'shared')]
    prev=''
    for i in range(len(norm['segments'])):
        src=(d/f'src/Segment_{i+1}.tsx').read_text()
        pipe.append(code(build_segment_messages(p,norm,i,theme,shared,prev),src,'segment'))
        prev=src
    agent=[]
    turns=read(d/'trace/turns.json')
    for i,turn in enumerate(turns,1):
        if any(str(o.get('result','')).startswith('error:') for o in turn['ops']):continue
        row=read(d/f'trace/decisions/{i:04}.json')
        ms=row['messages']
        if ms[-1]['role']=='user' and len(ms)>2:ms.pop()
        target=row['target']
        if not target['tool_calls']:continue
        agent.append(wrap(ms,target,TOOLS,d,'+'.join(c['name'] for c in target['tool_calls'])))
    return agent,pipe

if __name__=='__main__':
    for d in sorted((ROOT/'videos').iterdir()):
        f=out/(d.name+'.json')
        if (f.exists() and f.stat().st_mtime>Path(__file__).stat().st_mtime) or not (d/'run_summary.json').exists():continue
        s=read(d/'run_summary.json')
        if not (s['accepted'] and s['rendered'] and s['final_verdict'] in ('accept','review')):continue
        agent,pipe=pack(d)
        tmp=f.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(agent=agent,pipeline=pipe,verdict=s['final_verdict'],flags=s['exclusions']),ensure_ascii=False))
        tmp.replace(f)
        print(d.name,[x['n'] for x in agent],[x['n'] for x in pipe])
