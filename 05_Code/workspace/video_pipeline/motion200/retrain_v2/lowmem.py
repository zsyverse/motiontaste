"""Reduce memory without altering objective, target length or parameter precision."""
import torch,os
from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

def cap(rank):
    torch.cuda.set_device(rank)
    gib=float(os.environ.get('BUDGET','13').split(',')[rank])
    torch.cuda.set_per_process_memory_fraction(gib*2**30/torch.cuda.get_device_properties(rank).total_memory,rank)

def move_frozen(m):
    raw=m.get_base_model()
    emb=raw.model.language_model.embed_tokens
    assert not any(p.requires_grad for p in emb.parameters())
    assert not raw.lm_head.weight.requires_grad
    assert emb.weight.data_ptr()!=raw.lm_head.weight.data_ptr()
    emb.cpu()
    orig=emb.forward
    def host_emb(ids):return orig(ids.to('cpu')).to(ids.device)
    emb.forward=host_emb
    raw.lm_head.cpu()
    torch.cuda.empty_cache()

def objective(m,x,start):
    raw=m.get_base_model()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            h=raw.model(**x,use_cache=False).last_hidden_state[0,start-1:-1].contiguous()
        labels=x["input_ids"][0,start:].contiguous()
        # Fused CE retains the precomputed gradient for h. The head is frozen.
        return LigerFusedLinearCrossEntropyLoss()(raw.lm_head.weight.to(h.device),h,labels)
