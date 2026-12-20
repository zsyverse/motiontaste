"""Read-only comparison of the Agent teaching signals and the output length limit."""
from pathlib import Path
import os, sys, json, math, collections, hashlib
root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.append(str(root.parents[1]/'.cache/qwen_deps'))
from tokenizers import Tokenizer
tok=Tokenizer.from_file('../../.cache/qwen9/tokenizer.json')
data=Path('data/agent_train.jsonl')
digest=hashlib.sha256(data.read_bytes()).hexdigest()
assert digest==json.loads(Path('data/stats.json').read_text())['agent_train']['sha256']
r=list(map(json.loads,data.open()))
tasks=set(x['task'] for x in r)
assert tasks==set(json.load(open('data/split.json'))['train'])
counts=collections.Counter()
def metrics(r):
    def n(test):return sum(bool(test(row)) for row in r)
    return dict(rows=len(r),tasks=len({x['task'] for x in r}),mixed_instructions=n(lambda x:'No read tool.' in x['prompt'] and 'Read current files as needed.' in x['prompt']),
                attempted_read_in_targets=n(lambda x:'<function=read>' in x['answer']),over_16384_answer=n(lambda x:x['tokens']>16384),
                p50_answer=sorted(row['tokens'] for row in r)[math.ceil(.5*len(r))-1],p95_answer=sorted(row['tokens'] for row in r)[math.ceil(.95*len(r))-1],
                max_answer=max(row['tokens'] for row in r),over_13312_total_estimate=n(lambda x:x['n']>13312),
                multi_action=n(lambda x:'+' in x['kind']),targets_containing_10_or_more_clamp01_definitions=n(lambda x: x['answer'].count('export const clamp01 =')>=10))
os.environ['RAYON_NUM_THREADS']='3'
for k in range(0,len(r),80):
    block=r[k:k+80]
    for row,t in zip(block,tok.encode_batch([x['answer'] for x in block],add_special_tokens=False)):
        row['tokens']=len(t.ids)
teacher=[]
for tid in sorted(tasks):
    path=Path('../videos')/tid
    assert (path/'out/final.mp4').is_file()
    gate=json.loads((path/'out/quality_gate.json').read_text())
    s=json.loads((path/'run_summary.json').read_text())
    teacher.append((s['stop'],gate['verdict'],gate.get('info',[]),s['steps']))
res=dict(source=str(data),sha256=digest,answer_tokens='Qwen3.5 tokenizer on formatted answer only, including EOS and trailing newline. Excludes input.',full=metrics(r),
    file_writes=metrics([x for x in r if any(s.startswith('src/') for s in x['files'])]),
    initial=metrics([x for x in r if x['legacy']]),restored=metrics([x for x in r if not x['legacy']]),
    teacher_videos_verified_only_for_existence=len(teacher),
    finish_and_accept=sum(a=='finished' and b=='accept' for a,b,_,_ in teacher),steps_at_most_3=sum(d<=3 for a,b,c,d in teacher))
Path('diagnostic/training_audit.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(res,indent=2))
