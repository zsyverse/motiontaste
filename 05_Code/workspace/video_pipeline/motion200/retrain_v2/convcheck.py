import torch,time
from torch.nn import functional as F
from fla.modules.conv.causal_conv1d import causal_conv1d
torch.cuda.set_per_process_memory_fraction(.21)
for n in (10000,18100):
 x=torch.randn((1,n,8192),dtype=torch.bfloat16,device=0,requires_grad=True)
 w=torch.randn((8192,4),dtype=x.dtype,device=0)
 def orig(x):return F.silu(F.conv1d(x.transpose(1,2),w[:,None,:],groups=8192,padding=3)[:,:,:x.shape[1]]).transpose(1,2)
 def alt(x):return causal_conv1d(x,w,activation='silu')[0]
 def chunk(x):return torch.cat([orig(x[:,max(i-3,0):i+8192])[:,3 if i else 0:] for i in range(0,n,8192)],dim=1)
 for f in (orig,chunk,alt):
  x.grad=None;torch.cuda.synchronize();a=time.time()
  y=f(x)
  y.sum().backward();torch.cuda.synchronize();b=time.time()
  if f==orig:yy=y.detach();gg=x.grad
  print(n,f.__name__,b-a,torch.linalg.vector_norm((yy-y.detach()).reshape(-1),dtype=torch.float32).item()/torch.linalg.vector_norm(yy.reshape(-1),dtype=torch.float32).item(),torch.linalg.vector_norm((gg-x.grad).reshape(-1),dtype=torch.float32).item()/torch.linalg.vector_norm(gg.reshape(-1),dtype=torch.float32).item(),flush=True)
  del y
 del yy,gg,x
