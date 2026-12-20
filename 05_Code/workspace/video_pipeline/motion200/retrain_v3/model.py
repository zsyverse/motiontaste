import os,torch
from pathlib import Path
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5 as q
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from peft import LoraConfig,get_peft_model
from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

base=os.environ.get('QWEN_BASE',str(Path.home()/'models/Qwen3.5-9B'))
def fast(q,k,v,g,beta,initial_state=None,output_final_state=False,use_qk_l2norm_in_kernel=True,cu_seqlens=None,**kw):
    return chunk_gated_delta_rule(q,k,v,g=g,beta=beta,initial_state=initial_state,output_final_state=output_final_state,use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,cu_seqlens=cu_seqlens)
q.torch_chunk_gated_delta_rule=fast

def load(rank=0):
    torch.cuda.set_device(rank)
    proc=AutoProcessor.from_pretrained(base,local_files_only=True)
    raw=Qwen3_5ForConditionalGeneration.from_pretrained(base,dtype=torch.bfloat16,device_map={"":rank},attn_implementation="sdpa",local_files_only=True)
    if getattr(raw, "is_quantized", False) or getattr(raw.config, "quantization_config", None):
        raise RuntimeError("This experiment requires an unquantized BF16 base")
    if any(layer.weight.dtype != torch.bfloat16 for layer in raw.model.language_model.modules()
           if isinstance(layer, torch.nn.Linear)):
        raise RuntimeError("Expected BF16 language model projections")
    return attach_lora(raw), proc

def attach_lora(raw):
    raw.requires_grad_(False)
    raw.config.use_cache=False
    raw.model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,bias="none",task_type="CAUSAL_LM",target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")
    m=get_peft_model(raw,cfg)
    m.train()
    assert raw.model.language_model.layers[0].gradient_checkpointing
    m.print_trainable_parameters()
    if any("lora_" not in name for name,p in m.named_parameters() if p.requires_grad):
        raise RuntimeError("Only LoRA weights may be trainable")
    return m

def objective(m,x,start):
    raw=m.get_base_model()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        h=raw.model(**x,use_cache=False).last_hidden_state[0,start-1:-1].contiguous()
        labels=x["input_ids"][0,start:].contiguous()
        return LigerFusedLinearCrossEntropyLoss()(raw.lm_head.weight,h,labels)

if __name__=="__main__":
    m,proc=load()
    for n in (256,4096,12288):
        x={"input_ids":torch.randint(100,10000,(1,n),device='cuda')}
        m.zero_grad(set_to_none=True)
        loss=objective(m,x,n//2)
        loss.backward()
        gs=[p.grad.norm().item() for p in m.parameters() if p.requires_grad and p.grad is not None]
        print("PASS",n,loss.item(),len(gs),max(gs),torch.cuda.max_memory_allocated()/2**30,flush=True)
        assert torch.isfinite(loss) and max(gs)>0
