"""Multi-GPU BF16 LoRA. Keep all targets and compare on identical validation rows."""
import os,sys,json,time,math,random,datetime,hashlib
from pathlib import Path
import torch,torch.distributed as dist

from encode_v3 import encode
from model import load
from lowmem import cap,move_frozen,objective
local_rank=int(os.environ['LOCAL_RANK'])
rank=int(os.environ['RANK'])
world=int(os.environ['WORLD_SIZE'])
mode='agent'
os.chdir(Path(__file__).resolve().parent)
out=Path('results')/mode
out.mkdir(parents=True,exist_ok=True)
def report(**kw):
    if not rank:print(json.dumps(dict(time=time.strftime('%F %T'),mode=mode,**kw)),flush=True)
def write_json(path,ob):
    temp=path.with_suffix('.part')
    temp.write_text(json.dumps(ob,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)
def rows(part):
    name=f'{mode}_{part}'
    p=Path('data')/(name+'.jsonl')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==stats[name]['sha256']
    group=list(map(json.loads,p.read_text().splitlines()))
    assert len(group)==stats[name]['rows'] and set(r['task'] for r in group)==set(split[part])
    return group
def audit_targets(rows,part):
    tok=proc.tokenizer
    end=tok.convert_tokens_to_ids("</think>")
    call=tok.convert_tokens_to_ids("<tool_call>")
    cot=total=0
    for r in rows:
        thought,sep,action=r["answer"].partition("\n</think>\n\n")
        if not (r.get("thinking") and r["prompt"].endswith("<think>\n") and sep and thought.strip()
                and "<tool_call>" in action and "</tool_call>" in action):
            raise ValueError((part,r["task"],r["step"],"missing CoT or action"))
        ids=tok.encode(r["answer"],add_special_tokens=False)
        if ids.count(end)!=1 or not 0<ids.index(end)<ids.index(call)<len(ids)-1:
            raise ValueError((part,r["task"],r["step"],"invalid target boundary"))
        r["cot_count"]=ids.index(end)
        r["label_count"]=len(ids)
        cot+=r["cot_count"]
        total+=len(ids)
    return dict(rows=len(rows),cot_tokens=cot,post_cot_tokens=total-cot,labels=total)
def prepare(r):
    x,start=encode(r,proc)
    n=x['input_ids'].size(1)
    assert 0<start<n<=split['max_len'],(r['task'],n,start)
    if n-start!=r['label_count'] or x['input_ids'][0,start+r['cot_count']].item()!=proc.tokenizer.convert_tokens_to_ids('</think>'):
        raise ValueError('CoT loss boundary mismatch')
    assert x['input_ids'][0,-2].item()==proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    return x,start,n
def evaluate(name):
    target=out/(name+'_val.json')
    m.eval()
    reports=[]
    with torch.no_grad():
        for i,r in enumerate(valshards[rank]):
            x,start,n=prepare(r)
            count=r['cot_count']
            loss,cot_loss,action_loss=objective(m,x,start,split=count)
            assert torch.isfinite(loss).item()
            reports.append(dict(task=r['task'],index=r['index'],kind=r['kind'],legacy=r['legacy'],files=r['files'],length=n,targets=n-start,nll=loss.item(),cot_labels=count,cot_nll=cot_loss.item(),post_cot_nll=action_loss.item()))
            if i%10==0:report(validation=name,rows_local=i+1)
    parts=[None]*world
    dist.all_gather_object(parts,reports)
    allrows=sorted([r for group in parts for r in group],key=lambda r:(r['task'],r['index']))
    assert len(allrows)==len(val)
    if rank==0:write_json(target,allrows)
    def loss(rs):
        return sum(r['targets']*r['nll'] for r in rs)/sum(r['targets'] for r in rs) if rs else None
    metrics={'nll':loss(allrows),'legacy_nll':loss([r for r in allrows if r['legacy']]),
        'restored_nll':loss([r for r in allrows if not r['legacy']]),
        'segment_nll':loss([r for r in allrows if any('Segment_' in f for f in r['files'])]),'targets':sum(r['targets'] for r in allrows)}
    cot_total=sum(r['cot_labels'] for r in allrows)
    metrics['cot_nll']=sum(r['cot_labels']*r['cot_nll'] for r in allrows)/cot_total
    metrics['post_cot_nll']=sum((r['targets']-r['cot_labels'])*r['post_cot_nll'] for r in allrows)/(metrics['targets']-cot_total)
    metrics['ppl']=math.exp(metrics['nll'])
    report(evaluated=name,**metrics)
    m.train()
    return metrics
def save(idx):
    if rank==0:
        state=dict(params=[p.detach().cpu() for p in params],opt=opt.state_dict(),step=idx,checks=checks,
                   fingerprint=fingerprint)
        torch.save(state,out/'temp.pt')
        (out/'temp.pt').replace(ckpt)
def update(idx,group):
    lr=8e-5*min(1,(idx+1)/max(1,.04*len(groups)))*(.55+.45*math.cos(math.pi*idx/len(groups)))
    opt.param_groups[0]['lr']=lr
    opt.zero_grad(set_to_none=True)
    if world==1:
        # Match the original three-rank gradient average, including the short final group.
        values=[]
        for row in group:
            x,start,n=prepare(row)
            loss=objective(m,x,start)
            (loss/len(group)).backward()
            values.append((loss.item(),n,n-start))
            del x,loss
        assert all(p.grad is not None for p in params)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        report(step=idx+1,loss=sum(v[0] for v in values)/len(values),lr=lr,grad=norm.item(),
               lengths=[v[1] for v in values],targets=sum(v[2] for v in values),
               memory_gb=[torch.cuda.max_memory_allocated()/2**30])
        return
    row=group[rank%len(group)]
    x,start,n=prepare(row)
    active=rank<len(group)
    loss=objective(m,x,start)
    (loss*(1/len(group) if active else 0)).backward()
    assert all(p.grad is not None for p in params)
    grads=[p.grad for p in params]
    flat=torch._utils._flatten_dense_tensors(grads)
    if backend=='gloo':
        cpu_grad=flat.cpu()
        dist.all_reduce(cpu_grad)
        flat.copy_(cpu_grad)
        del cpu_grad
    else:dist.all_reduce(flat)
    for p,g in zip(params,torch._utils._unflatten_dense_tensors(flat,grads)):p.grad=g
    del grads,flat
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
    local=torch.tensor([loss.detach().item(),n,n-start,torch.cuda.max_memory_allocated()/2**30],device=local_rank,dtype=torch.float64)
    if backend=="gloo":local=local.cpu()
    stats_now=[torch.empty_like(local) for _ in range(world)]
    dist.all_gather(stats_now,local)
    if not rank:
        v=[a.cpu().tolist() for a in stats_now][:len(group)]
        report(step=idx+1,loss=round(sum(a[0] for a in v)/len(v),6),lr=lr,grad=round(norm.item(),5),lengths=[int(a[1]) for a in v],targets=sum(int(a[2]) for a in v),memory_gb=[round(a[3],2) for a in v])
if os.getenv("BUDGET"):cap(local_rank)
else:torch.cuda.set_device(local_rank)
backend=os.environ.get('MOTION_BACKEND','nccl')
dist.init_process_group(backend,timeout=datetime.timedelta(minutes=30))
torch.manual_seed(1217)
if os.getenv('MOTION_WAIT_FOR_PACK'):
    if world!=3 or backend!='gloo':raise RuntimeError('wrong preloaded configuration')
    m,proc=load(local_rank)
    dist.barrier()
    write_json(Path(f'warm-{rank}.json'),dict(rank=rank,allocation=os.getenv('SLURM_JOB_ID'),
        device=torch.cuda.get_device_name(local_rank),allocated_gib=round(torch.cuda.memory_allocated()/2**30,2)))
    report(stage='waiting_for_verified_data',world=world)
    deadline=time.monotonic()+5.75*3600
    while not Path('pack.ready').is_file():
        if time.monotonic()>deadline:
            dist.destroy_process_group()
            sys.exit(3)
        time.sleep(5)
    if Path('pack.ready').read_text().strip()!=hashlib.sha256(Path('data/stats.json').read_bytes()).hexdigest():
        raise RuntimeError('pack fingerprint mismatch')
    dist.barrier()
split=json.loads(Path('data/split.json').read_text())
stats=json.loads(Path('data/stats.json').read_text())
train=rows('train')
val=rows('val')
rng=random.Random(1217)
rng.shuffle(train)
# Group similar lengths, then shuffle updates.
ordered=sorted(train,key=lambda x:x['n'])
batch_size=int(os.getenv('MOTION_BATCH',world))
assert batch_size==world or (world==1 and batch_size==3)
groups=[ordered[i:i+batch_size] for i in range(0,len(train),batch_size)]
assert sum(map(len,groups))==len(train)
rng.shuffle(groups)
valshards=[sorted(val,key=lambda x:-x['n'])[i::world] for i in range(world)]
fingerprint=('bf16_lora',mode,batch_size,stats[mode+'_train']['sha256'],stats[mode+'_val']['sha256'])
report(stage='data_ready',method='bf16_lora',gpus=os.getenv('CUDA_VISIBLE_DEVICES','all'),ranks=world,updates=len(groups),train=len(train),val=len(val))
if not os.getenv('MOTION_WAIT_FOR_PACK'):m,proc=load(local_rank)
audit={'train':audit_targets(train,'train'),'val':audit_targets(val,'val')}
report(supervision=audit)
if not rank:write_json(out/'supervision.json',audit)
if not os.getenv("KEEP_ON_GPU"):move_frozen(m)
ps={k.replace('.default.weight','.weight'):p for k,p in m.named_parameters() if p.requires_grad}
params=list(ps.values())
assert len(params)==400 and sum(p.numel() for p in params)==40108032
if backend=='gloo':
    initial=torch._utils._flatten_dense_tensors([p.data for p in params]).cpu()
    dist.broadcast(initial,0)
    for p,q in zip(params,torch._utils._unflatten_dense_tensors(initial,params)):p.data.copy_(q)
    del initial,q
else:
    for p in params:dist.broadcast(p.data,0)
if '--probe' in sys.argv:
    for candidate in (max(train+val,key=lambda r:r['n']),max(train+val,key=lambda r:r['target_tokens'])):
        m.zero_grad(set_to_none=True)
        x,start,n=prepare(candidate)
        loss=objective(m,x,start)
        assert torch.isfinite(loss)
        loss.backward()
        g=torch._utils._flatten_dense_tensors([p.grad for p in params])
        if backend=='gloo':g=g.cpu()
        dist.all_reduce(g)
        assert torch.isfinite(g).all() and g.norm().item()>0
        del g
        report(peak_gb=round(torch.cuda.max_memory_allocated()/2**30,2),probe=candidate['task'],tokens=n,targets=n-start,nll=loss.item())
        del x,loss
    dist.destroy_process_group()
    sys.exit(0)
opt=torch.optim.AdamW(params,lr=8e-5,weight_decay=.01,fused=True)
ckpt=out/'resume.pt'
start_step=0
if ckpt.exists():
    state=torch.load(ckpt,map_location='cpu',weights_only=True)
    assert state['fingerprint']==fingerprint
    for p,x in zip(params,state['params'],strict=True):p.data.copy_(x)
    opt.load_state_dict(state['opt']);start_step=state['step'];checks=state['checks']
    del state
    report(resuming=start_step)
else:
    checks={'base':evaluate('base')}
    save(0)
    dist.barrier()
report(stage='training',updates=len(groups),from_step=start_step)
for idx,group in enumerate(groups):
    if idx<start_step:continue
    update(idx,group)
    if (idx+1)%10==0 or idx+1==len(groups):save(idx+1)
dist.barrier()
checks['v3']=evaluate('v3')
if rank==0:
    m.save_pretrained(out/'adapter')
    metrics=dict(mode=mode,method='bf16_lora',supervision=audit,validation=checks,base_nll=checks['base']['nll'],lora_nll=checks['v3']['nll'],world_size=world,train_tasks=len(split['train']),val_tasks=len(split['val']),training_rows=len(train),eval_rows=len(val),steps=len(groups),gpus=os.getenv('CUDA_VISIBLE_DEVICES','all'),seed=1217)
    write_json(out/'metrics.json',metrics)
    report(stage='finished',**checks['v3'])
dist.barrier()
dist.destroy_process_group()
