"""Project-only vLLM 0.18.0 compatibility for Qwen3.5 GDN LoRA (TP=1).

The checkpoint has two learned maps: QKV and Z. The base linear projection
stores [Q,K,V,Z] contiguously. Only the LoRA buffer views need two slices.
Neither base parameters, PEFT parameters nor installed code are modified.
"""
import os,sys
from importlib.metadata import version
from collections import Counter
from vllm.entrypoints.cli.main import main
from vllm.lora.layers.column_parallel_linear import MergedColumnParallelLinearWithLoRA as Merged
from vllm.lora.model_manager import LoRAModelManager

def install():
    if version('vllm').split('+')[0]!='0.18.0':
        raise RuntimeError('Check whether this release needs Qwen3.5 GDN LoRA compatibility')
    if getattr(Merged,'_motion200',False):return
    original=Merged.__init__
    def initialize(self,base_layer):
        original(self,base_layer)
        if getattr(base_layer,'prefix','').endswith('.linear_attn.in_proj_qkvz'):
            sizes=tuple(self.output_slices)
            if self.tp_size!=1 or sizes!=(2048,2048,4096,4096):
                raise ValueError(('Unexpected layer layout',self.tp_size,sizes))
            self.output_slices=(sum(sizes[:3]),sizes[3])
            self.n_slices=len(self.output_slices)
            self.output_ids=(0,0)
    Merged.__init__=initialize
    Merged._motion200=True
    activate=LoRAModelManager.activate_adapter
    def checked(self,lora_id):
        changed=activate(self,lora_id)
        if changed:
            model=self._registered_adapters[lora_id]
            # VLLM uses rank-8 zero-filled stand-ins for graph capture.
            if getattr(model,'rank',None)==8:return changed
            counts=Counter()
            nonzero=0
            for name,layer in self.modules.items():
                w=self._get_lora_layer_weights(model,name)
                if w is None:continue
                leaves=w.lora_b if isinstance(w.lora_b,(tuple,list)) else [w.lora_b]
                for i,b in enumerate(leaves):
                    if b is None:continue
                    counts[name.split('.')[-1]]+=1
                    if b.detach().abs().max().item()>0:
                        nonzero+=1
                        if name.endswith('.linear_attn.in_proj_qkvz') and tuple(b.shape)!=((8192,4096)[i],16):
                            raise ValueError(('Mismatch in QKV or Z',i,b.shape))
            print('MOTION200 LoRA slot',lora_id,'nonzero blocks',nonzero,'layout',dict(counts),flush=True)
            # vLLM also instantiates all-zero adapters during profiling.
            if nonzero and (nonzero!=200 or counts['in_proj_qkvz']!=48):
                raise RuntimeError('Some trained LoRA projections were not activated')
        return changed
    LoRAModelManager.activate_adapter=checked
install()
if __name__=='__main__':sys.exit(main())
