"""A failure-focused, one-token diagnostic. No actions run, no generated text retained."""
from types import SimpleNamespace
from video_audit import HERE,tasks,read,lines,resources,MODELS
from harness import run,three,context
from eval_transport import evaluation_tunnel
import follow_short as f
import argparse,requests,hashlib,json,re,math

def cases(literal=False,only_request=False):
    tok,template=resources()
    for tid in tasks():
        d=HERE/'paired/qwen-base'/tid
        tr=d/'trace'
        turns=read(tr/'turns.json')
        c=next(r for r in lines(tr/'calls.jsonl') if r['step']==len(turns)+1)
        assert c['error_kind']=='missing_call'
        thought,sep,rest=c['reply']['reasoning_content'].partition('<tool_call>')
        assert sep and '</think>' not in thought and thought.strip()
        cfg=read(tr/'context.json')
        args=SimpleNamespace(context_budget=cfg['budget'],max_steps=cfg['max_steps'],model=cfg['model'],
              max_tokens=cfg['max_tokens'],max_images=cfg['max_images'],history_steps=cfg['history'],no_thinking=False)
        user=run.first_user(read(d/'task.json'))
        def snapshot(turns,user,max_images):
            inputs=run.snapshot(turns,user,max_images)
            inputs[0]['content']=run.AGENT_SYSTEM+run.SHORT_REASONING
            return inputs
        msgs,stats=context.select(turns,user,tr,args,snapshot,'')
        prompt=template.render(messages=msgs,tools=[{'type':'function','function':t} for t in run.AGENT_TOOLS],
             add_generation_prompt=True,enable_thinking=True)
        assert prompt.endswith('<think>\n')
        if not all(isinstance(m.get('content'),str) for m in msgs):
            print(tid,'not a text-only state, excluded');continue
        count=len(tok.encode(prompt,add_special_tokens=False).ids)
        print(tid,'call',c['call'],'prompt',count,'recorded',c['prompt_tokens'],'recorded local estimate',c['qwen_prompt_estimate'],'before tool tag',len(tok.encode(thought,add_special_tokens=False).ids),'newlines',len(thought)-len(thought.rstrip('\n')),flush=True)
        assert count==stats['qwen_prompt_estimate']==c['qwen_prompt_estimate']
        # Match the single newline directly before the </think> label in each training answer.
        if only_request:
            assert count==c['prompt_tokens']
            yield tid,c['call'],count,run.wire(msgs,tr)
            continue
        boundary=prompt+(thought if literal else thought.rstrip()+'\n')
        yield dict(task=tid,call=c['call'],original_prompt_tokens=c['prompt_tokens'],local_prompt_tokens=count,
            prefix_sha256=hashlib.sha256(boundary.encode()).hexdigest()),boundary

def main(step,literal=False):
    with three.profile():inputs=list(cases(literal))
    if not step:return
    assert re.fullmatch(r'\d+\.\d+',step)
    rec=f.cmd(f'cd {f.remote} && test "$(cat serving.step)" = "{step}" && cat endpoint-{step.split(".")[0]}')
    if rec.returncode:raise RuntimeError('Missing serving step')
    node,port,key=rec.stdout.split()
    scores=[]
    with evaluation_tunnel(node,port) as url,requests.Session() as client:
        client.trust_env=False
        for meta,prefix in inputs:
            item=dict(**meta,models={})
            for model in MODELS:
                resp=client.post(url+'/completions',headers={'Authorization':'Bearer '+key},json=dict(
                  model=model,prompt=prefix,temperature=0.,max_tokens=1,seed=1217,logprobs=20,skip_special_tokens=False),timeout=180)
                resp.raise_for_status()
                payload=resp.json()
                top=payload['choices'][0]['logprobs']['top_logprobs'][0]
                ranks=sorted(top,key=top.get,reverse=True)
                def rank(tag):return ranks.index(tag)+1 if tag in ranks else None
                def prob(tag):return math.exp(top[tag]) if tag in top else None
                item['models'][model]=dict(end_rank=rank('</think>'),end_prob=prob('</think>'),
                  tool_rank=rank('<tool_call>'),tool_prob=prob('<tool_call>'),input_count=payload['usage']['prompt_tokens'])
                print(meta['task'],model,'closing rank',rank('</think>'),'tool rank',rank('<tool_call>'),flush=True)
            assert len(set(a['input_count'] for a in item['models'].values()))==1
            scores.append(item)
    target=HERE/('boundary_literal.json' if literal else 'boundary_probe.json')
    target.write_text(json.dumps({'scope':'one first missing call from the terminal failed step of each text-only base state, fixed thought prefix, next-token rank only','whitespace':'literal' if literal else 'training newline','rows':scores},indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--step')
    parser.add_argument('--literal',action='store_true')
    args=parser.parse_args()
    main(args.step,args.literal)
