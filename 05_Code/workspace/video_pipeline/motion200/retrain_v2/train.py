"""One pass of NF4 LoRA per mode. Identical task split, only completion tokens supervised."""
import os,sys,json,random,math,time,datetime
from pathlib import Path
import torch, torch.distributed as dist
from PIL import Image
from model import load,objective
from torch.nn.utils import clip_grad_norm_
rank=int(os.getenv('LOCAL_RANK','0'));world=int(os.getenv('WORLD_SIZE','1'))
device=f'cuda:{rank}'
def encode(row,proc):
    images=[]
    for name in row['images']:
        with Image.open(Path('pack/images')/name) as im:images.append(im.convert('RGB'))
    kwargs=dict(text=[row['prompt']],return_tensors='pt',add_special_tokens=False)
    if images:kwargs['images']=images
    enc=proc(**kwargs)
    ids=enc.input_ids
    answer=proc.tokenizer(row['answer'],add_special_tokens=False,return_tensors='pt').input_ids
    x={'input_ids':torch.cat([ids,answer],dim=1)}
    for k in ('pixel_values','image_grid_thw'):
        if k in enc:x[k]=enc[k]
    if images:
        x['mm_token_type_ids']=(x['input_ids']==248056).int()
    return {k:v.to(device) for k,v in x.items()},ids.size(1)
def evaluate(m,proc,rows):
    m.eval()
    with torch.no_grad():
        pair=torch.zeros(2,device=device,dtype=torch.float64)
        for row in rows[rank::world]:
            x,start=encode(row,proc)
            n=x['input_ids'].size(1)-start
            loss=objective(m,x,start)
            pair[0]+=loss.detach().double()*n
            pair[1]+=n
        if world>1:dist.all_reduce(pair)
    m.train()
    return float(pair[0]/pair[1])
def main():
    mode=sys.argv[1]
    torch.cuda.set_device(rank)
    if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=45))
    torch.manual_seed(1217)
    m,proc=load(rank)
    if mode=='smoke':
        d=json.loads(Path('pack/pp-v42-0264rv.json').read_text())
        rows=[d['agent'][-1],d['pipeline'][0]]
        for r in rows:
            x,start=encode(r,proc)
            m.zero_grad(set_to_none=True)
            loss=objective(m,x,start);loss.backward()
            print('real',r['kind'],start,x['input_ids'].shape,loss.item(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        return
    data=json.loads(Path('split.json').read_text())
    def subset(part):
        return [r for k in data[part] for r in json.loads(Path('pack',k+'.json').read_text())[mode] if r['n']<=data['max_len']]
    train,val=subset('train'),subset('val')
    assert train and val
    params=[p for p in m.parameters() if p.requires_grad]
    if world>1:
        for p in params:dist.broadcast(p.data,0)
    out=Path('results')/mode
    out.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(params,lr=8e-5,weight_decay=.01,fused=True)
    rng=random.Random(1217)
    rng.shuffle(train)
    # Group similar lengths so ranks spend comparable time on each synchronized step.
    ordered=sorted(train,key=lambda x:x['n']//1024)
    groups=[ordered[i:i+world] for i in range(0,len(ordered),world)]
    rng.shuffle(groups)
    start_step=0
    ckpt=out/'resume.pt'
    if ckpt.exists():
        state=torch.load(ckpt,map_location='cpu',weights_only=True)
        for p,x in zip(params,state['params'],strict=True):p.data.copy_(x)
        opt.load_state_dict(state['opt']);start_step=state['step'];before=state['before']
        del state
    else:
        before=evaluate(m,proc,val)
    def report(**kw):
        if rank==0:
            print(json.dumps(dict(time=time.ctime(),mode=mode,**kw)),flush=True)
    report(base_nll=before,train=len(train),val=len(val),ranks=world,updates=len(groups))
    for idx,group in enumerate(groups):
        if idx<start_step:continue
        lr=8e-5*min(1,(idx+1)/max(1,.04*len(groups)))*(.55+.45*math.cos(math.pi*idx/len(groups)))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        row=group[rank%len(group)]
        x,start=encode(row,proc)
        loss=objective(m,x,start)
        (loss*(1/len(group) if rank<len(group) else 0)).backward()
        if world>1:
            grads=[p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
            flat=torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat)
            for p,g in zip(params,torch._utils._unflatten_dense_tensors(flat,grads)):p.grad=g
            del grads,flat
        norm=clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        report(step=idx+1,loss=loss.item(),grad=norm.item(),lr=lr,memory_gb=round(torch.cuda.max_memory_allocated()/2**30,2))
        if rank==0 and ((idx+1)%15==0 or idx+1==len(groups)):
            torch.save(dict(params=[p.detach().cpu() for p in params],opt=opt.state_dict(),step=idx+1,before=before),out/'temp.pt')
            (out/'temp.pt').replace(ckpt)
    after=evaluate(m,proc,val)
    if rank==0:
        m.save_pretrained(out/'adapter')
        metrics=dict(mode=mode,base_nll=before,lora_nll=after,base_ppl=math.exp(before),lora_ppl=math.exp(after),world_size=world,training_rows=len(train),eval_rows=len(val),train_tasks=len(data['train']),val_tasks=len(data['val']))
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
        report(**{k:v for k,v in metrics.items() if k!='mode'})
    if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
