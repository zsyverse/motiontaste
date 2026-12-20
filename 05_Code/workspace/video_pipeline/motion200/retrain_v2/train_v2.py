"""Multi-GPU QLoRA. Keep all targets and compare on identical validation rows."""
import os,sys,json,time,math,random,datetime,hashlib
from pathlib import Path
import torch,torch.distributed as dist
from safetensors.torch import load_file
from train import encode
from model import load
from lowmem import cap,move_frozen,objective
rank=int(os.environ['LOCAL_RANK'])
world=int(os.environ['WORLD_SIZE'])
mode=sys.argv[1]
assert mode in ('agent','pipeline')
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
def prepare(r):
    x,start=encode(r,proc)
    n=x['input_ids'].size(1)
    assert 0<start<n<=split['max_len'],(r['task'],n,start)
    assert x['input_ids'][0,-2].item()==proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    return x,start,n
def evaluate(name):
    target=out/(name+'_val.json')
    m.eval()
    reports=[]
    with torch.no_grad():
        for i,r in enumerate(valshards[rank]):
            x,start,n=prepare(r)
            loss=objective(m,x,start)
            assert torch.isfinite(loss).item()
            reports.append(dict(task=r['task'],index=r['index'],kind=r['kind'],legacy=r['legacy'],files=r['files'],length=n,targets=n-start,nll=loss.item()))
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
    row=group[rank%len(group)]
    x,start,n=prepare(row)
    active=rank<len(group)
    loss=objective(m,x,start)
    (loss*(1/len(group) if active else 0)).backward()
    assert all(p.grad is not None for p in params)
    grads=[p.grad for p in params]
    flat=torch._utils._flatten_dense_tensors(grads)
    dist.all_reduce(flat)
    for p,g in zip(params,torch._utils._unflatten_dense_tensors(flat,grads)):p.grad=g
    del grads,flat
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
    local=torch.tensor([loss.detach().item(),n,n-start,torch.cuda.max_memory_allocated()/2**30],device=rank,dtype=torch.float64)
    stats_now=[torch.empty_like(local) for _ in range(world)]
    dist.all_gather(stats_now,local)
    if not rank:
        v=[a.cpu().tolist() for a in stats_now][:len(group)]
        report(step=idx+1,loss=round(sum(a[0] for a in v)/len(v),6),lr=lr,grad=round(norm.item(),5),lengths=[int(a[1]) for a in v],targets=sum(int(a[2]) for a in v),memory_gb=[round(a[3],2) for a in v])
cap(rank)
dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
torch.manual_seed(1217)
split=json.loads(Path('data/split.json').read_text())
stats=json.loads(Path('data/stats.json').read_text())
train=rows('train')
val=rows('val')
rng=random.Random(1217)
rng.shuffle(train)
# Keep the few largest sequences on the roomiest card. No rows are omitted.
assert world==3
cutoff=14848
ordered=sorted(train,key=lambda x:x['n']//512)
short=[r for r in ordered if r['n']<=cutoff]
long=[r for r in ordered if r['n']>cutoff]
groups=[[short.pop(),short.pop(),r] for r in reversed(long)]
groups.extend(short[i:i+world] for i in range(0,len(short),world))
assert sorted(id(r) for r in train)==sorted(id(r) for g in groups for r in g)
rng.shuffle(groups)
valshards=[[] for _ in range(world)]
for r in sorted(val,key=lambda r:-r['n']):
    dst=world-1 if r['n']>cutoff else min(range(world),key=lambda i:sum(x['n'] for x in valshards[i]))
    valshards[dst].append(r)

fingerprint=(mode,world,stats[mode+'_train']['sha256'],stats[mode+'_val']['sha256'])
report(stage='load',gpus=os.environ['CUDA_VISIBLE_DEVICES'],ranks=world,updates=len(groups),train=len(train),val=len(val))
m,proc=load(rank)
move_frozen(m)
ps={k.replace('.default.weight','.weight'):p for k,p in m.named_parameters() if p.requires_grad}
params=list(ps.values())
assert len(params)==400 and sum(p.numel() for p in params)==40108032
for p in params:dist.broadcast(p.data,0)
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
    v1=Path(os.environ.get('V1_RESULTS','../results'))/mode
    adapter=load_file(v1/'adapter/adapter_model.safetensors',device='cpu')
    assert ps.keys()==adapter.keys()
    initial={k:p.detach().cpu().clone() for k,p in ps.items()}
    for k,p in ps.items():p.data.copy_(adapter[k])
    checks['v1']=evaluate('v1')
    old=json.loads((v1/'metrics.json').read_text())
    assert abs(checks['v1']['legacy_nll']-old['lora_nll'])<.003
    assert abs(checks['base']['legacy_nll']-old['base_nll'])<.003
    for k,p in ps.items():p.data.copy_(initial[k])
    assert all(torch.equal(initial[k],p.detach().cpu()) for k,p in ps.items())
    del adapter,initial
    save(0)
    dist.barrier()
report(stage='training',updates=len(groups),from_step=start_step)
for idx,group in enumerate(groups):
    if idx<start_step:continue
    update(idx,group)
    if (idx+1)%10==0 or idx+1==len(groups):save(idx+1)
dist.barrier()
checks['v2']=evaluate('v2')
if rank==0:
    m.save_pretrained(out/'adapter')
    metrics=dict(mode=mode,validation=checks,base_nll=checks['base']['nll'],lora_nll=checks['v2']['nll'],world_size=world,train_tasks=len(split['train']),val_tasks=len(split['val']),training_rows=len(train),eval_rows=len(val),steps=len(groups),gpus=os.environ['CUDA_VISIBLE_DEVICES'],seed=1217)
    write_json(out/'metrics.json',metrics)
    report(stage='finished',**checks['v2'])
dist.barrier()
dist.destroy_process_group()
