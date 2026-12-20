"""Compare only saved Agent traces. No training, re-generating, rendering, or changing source projects."""
import sys, re, json, hashlib, math, statistics, collections
from pathlib import Path
from itertools import groupby
base=Path(__file__).resolve().parents[1]
sys.path.append(str(base.parents[1]/'.cache/qwen_deps'))
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(base.parents[1]/'.cache/qwen9/tokenizer.json'))
def read(p):
    return json.loads(p.read_text())
def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def count(xs,cond):return sum(bool(cond(x)) for x in xs)
def dist(x):
    a=sorted(x)
    return dict(n=len(a),min=min(a),median=statistics.median(a),p95=a[math.ceil(len(a)*.95)-1],max=max(a)) if a else {}
def repeated(text):
    # Fraction of 64-character sliding windows that have occurred earlier within this JSON argument.
    n=max(0,len(text)-63)
    if not n:return 0.
    return round(1-len({text[k:k+64] for k in range(n)})/n,4)
def check():
    q=read(base/'film_results.json')
    assert q['complete'] and len(q['runs'])==32
    data=base/'data/agent_train.jsonl'
    assert sha(data)==read(base/'data/stats.json')['agent_train']['sha256']
    training=rows(data)
    split=read(base/'data/split.json')
    assert set(t['task'] for t in training)==set(split['train'])
    assert not set(t['task'] for t in training)&set(r['task'] for r in q['runs'])
    teach_args=[]
    answers=[]
    cutmsg='your reply was cut off by the output limit'
    typemsg='string indices must be integers'
    clamp="export const clamp01 = (v: number) => Math.max(0, Math.min(1, v));"
    clean=0
    unique_code=set()
    for row in training:
        ans=row['answer']
        assert ans.endswith('<|im_end|>\n')
        answers.append(len(tok.encode(ans,add_special_tokens=False).ids))
        batches=re.findall(r'<function=(write|edit)>\s*<parameter=items>\s*(.*?)\s*</parameter>',ans,re.S)
        assert len(batches)==sum(z in ('write','edit') for z in row['kind'].split('+'))
        for op,batch in batches:
            items=json.loads(batch)
            assert isinstance(items,list) and items and all(isinstance(x,dict) and isinstance(x.get('path'),str) for x in items)
            clean+=1
            if op=='write' and any(x['path'].startswith('src/') for x in items):
                teach_args.append(repeated(batch))
                unique_code.add(row['task'])
    response=dict(task_count=len(split['train']),complete_targets=len(training),valid_tool_batches=clean,code_write_tasks=len(unique_code),teacher_answer_tokens=dist(answers),
        training_prompts_cutoff_instruction=count(training,lambda t:cutmsg in t['prompt']),
        training_prompts_string_error=count(training,lambda t:typemsg in t['prompt']),
        contradictory_read=count(training,lambda t:'No read tool.' in t['prompt'] and 'Read current files as needed.' in t['prompt']),
        read_targets=count(training,lambda t:'<function=read>' in t['answer']),
        identical_func_in_answers=count(training,lambda t:clamp in t['answer']),
        max_occurrences_of_func_in_one_answer=max(t['answer'].count(clamp) for t in training),
        code_writes_repeated_64_char_fraction=dist(teach_args),code_writes_at_least_half_repeats=count(teach_args,lambda x:x>=.5))
    print('training',response)
    heads=collections.defaultdict(set)
    results={}
    run_details={}
    for v in ['base','v1','v2','rep110','short']:
        runs=[r for r in q['runs']+q['diagnostic']['runs'] if r['variant']==v]
        events=[];details=[];severe_tasks=set();firsts=[];calls_n=0; schema_bad=0;cap_strings=0
        with_errors=set()
        for r in runs:
            d=base/r['workspace'];p=d/'trace';calls=rows(p/'calls.jsonl');turns=read(p/'turns.json')
            if v!='short':
                first=read(p/'decisions/0001.json')
                heads[r['task']].add(hashlib.sha256(json.dumps(first['messages'],sort_keys=True).encode()).hexdigest())
            assert len(calls)==r['calls'] and len(turns)==r['steps']
            calls_n+=len(calls)
            cuts=0; first_code=None
            for ci,c in enumerate(calls):
                if c.get('format_error'):continue
                i=c['step']-1
                t=turns[i];op=t['ops'][0];kind=op['tool'];b=op['args'].get('items')
                if kind not in ('write','edit'):continue
                if isinstance(b,list):
                    raw=json.dumps(b,ensure_ascii=False)
                else:
                    schema_bad+=1
                    raw=str(b)
                if first_code is None and kind=='write' and re.search(r'"path":\s*"src/(Shared|Segment_)',raw):
                    first_code=i+1
                if c['completion_tokens'] < c['reply_limit']:continue
                assert c['reply_limit']==16384
                assert c['finish_reason']=='tool_calls' and isinstance(b,str)
                fn=c['reply']['tool_calls'][0]['function']
                assert fn['name']==kind and json.loads(fn['arguments'])['items']==b
                try:json.loads(b)
                except ValueError:pass
                else:raise AssertionError('well-formed string batch')
                assert typemsg in op.get('result','')
                cap_strings+=1
                match=re.search(r'"path":\s*"([^"]+)"',b)
                arg=match[1] if match else None
                frac=repeated(b)
                if frac>=.5:severe_tasks.add(r['task'])
                e=dict(task=r['task'],step=i+1,tool=kind,first_path=arg,first_cut_in_run=cuts==0,first_code_attempt=(first_code==i+1),input_tokens=c['prompt_tokens'],completion_tokens=c['completion_tokens'],finish_reason=c['finish_reason'],bad_items_type=type(b).__name__,duplicate_fraction_64_chars=frac,clamp_count=b.count(clamp),next_step=None)
                if not cuts:firsts.append(e)
                cuts+=1
                with_errors.add(r['task'])
                if i+1<len(turns):
                    decision=read(p/f'decisions/{i+2:04}.json')
                    ms=decision['messages']
                    dup=any(tc['arguments'].get('items')==b for m in ms if m['role']=='assistant' for tc in m.get('tool_calls') or [])
                    user=str(ms[1]['content'])
                    next_op=turns[i+1]['ops'][0]
                    msg=next_op.get('result','')
                    nxt=next(x for x in calls if x['step']==i+2 and 'format_error' not in x)
                    e['next_step']=dict(step=i+2,tokens=nxt['prompt_tokens'],full_bad_batch_reused=dup,
                        cutoff_hint=cutmsg in user,typeerror=typemsg in user or any(typemsg in str(m['content']) for m in ms if m['role']=='tool'),
                        action=next_op['tool'],saved=msg.startswith('Saved '),file_saved=msg.split('\n')[0] if msg.startswith('Saved ') else None,
                        same_typeerror=typemsg in msg,match_error='Match not unique' in msg)
                events.append(e)
            assert cuts==r['cut_off_batch']
            details.append(dict(task=r['task'],first_code_step=first_code,ever_cut=cuts>0,cut_calls=cuts,
                first_segment_exists=r['has_segment'],exported=r['mp4'],motion=r['motion'],passed=r['usable']))
        nexts=[e['next_step'] for e in events if e['next_step']]
        numbers=dict(attempts=len(runs),visible_motion=sum(r['motion'] for r in runs),usable=sum(r['usable'] for r in runs),
            first_segment=sum(r['has_segment'] for r in runs),exported=sum(r['mp4'] for r in runs),all_calls=calls_n,
            tasks_with_incomplete_batch_at_16384=len(with_errors),calls_with_incomplete_batch_at_16384=len(events),
            first_bad_input_tokens=dist([e['input_tokens'] for e in firsts]),cut_in_first_three_steps=sum(e['step']<=3 for e in firsts),
            per_task_first_cut_paths=dict(collections.Counter(e['first_path'] for e in firsts)),cut_on_first_code_attempt=sum(e['first_code_attempt'] for e in firsts),
            bad_schema_total=schema_bad,all_cut_batches_returned_typeerror=cap_strings,duplicate_64_char_fraction_in_cut_batches=dist([e['duplicate_fraction_64_chars'] for e in events]),
            at_least_half_repeated_cut_batches=count(events,lambda e:e['duplicate_fraction_64_chars']>=.5),tasks_with_majority_repeat=len(severe_tasks),
            after_cut_with_next_executed_step=len(nexts),same_broken_batch_in_next_prompt=sum(e['full_bad_batch_reused'] for e in nexts),
            cutoff_instruction_in_next_prompt=sum(e['cutoff_hint'] for e in nexts),typeerror_in_next_prompt=sum(e['typeerror'] for e in nexts),
            same_typeerror_again=sum(e['same_typeerror'] for e in nexts),match_failure=sum(e['match_error'] for e in nexts),
            next_step_saved=dict(collections.Counter(e['file_saved'] for e in nexts if e['saved'])))
        print(v,numbers)
        run_details[v]=dict(tasks=details,events=events)
        results[v]=numbers
    assert len(heads)==8
    ev=dict(method='Read-only. First 4 variants are matched on 8 task IDs. Short = 2 separate prompt trials. Next step means next executed action; format retries are not steps. Count 64-character windows in an individual write/edit batch for a descriptive repetition check. This is not a film score or a causal test.',training=response,groups=results,unique_initial_message_hashes_per_task={k:len(v) for k,v in heads.items()},traces=run_details)
    print(ev['unique_initial_message_hashes_per_task'])
    dest=base/'diagnostic/lora_failure_audit.json'
    dest.write_text(json.dumps(ev,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':check()
