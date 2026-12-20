import torch,sys,json,time,os
from lowmem import move_frozen,cap,objective
import model
from train import encode
from pathlib import Path
cap(0)
torch.manual_seed(1217)
m,proc=model.load(0)
opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=8e-5,weight_decay=.01,fused=True)
def check(row,lossfn,step=False):
    x,start=encode(row,proc)
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    st=time.perf_counter()
    loss=lossfn(m,x,start)
    loss.backward()
    g=[p.grad.norm().item() for p in m.parameters() if p.requires_grad and p.grad is not None]
    assert len(g)==400 and max(g)>0
    if step:opt.step()
    torch.cuda.synchronize()
    print('MEM',row['task'],row['kind'],row['n'],x['input_ids'].size(1),start,loss.item(),max(g),'GB',round(torch.cuda.max_memory_allocated()/2**30,2),round(torch.cuda.max_memory_reserved()/2**30,2),'seconds',round(time.perf_counter()-st,1),flush=True)
    return loss.item(),g
def rows(t):return json.loads(Path('pack',t+'.json').read_text())['agent']
if os.environ.get('CHECK')=='1':
    r=rows('pp-v6-0087')[0]
    first=check(r,model.objective)
move_frozen(m)
if os.environ.get('CHECK')=='1':
    second=check(r,objective,True)
    print('diff',max(abs(a-b) for a,b in zip(first[1],second[1])),first[0]-second[0],flush=True)
    assert abs(first[0]-second[0])<0.00001
for t in sys.argv[1:]:
    if t=='img':row=rows('pp-v6-0087')[-1]
    else:row=max(rows(t),key=lambda r:r['n'])
    check(row,objective,True)
