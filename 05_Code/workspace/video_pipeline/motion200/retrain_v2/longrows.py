"""For rows near 32K, checkpoint MLP by time slices; no change to attention context."""
import torch
from torch.utils.checkpoint import checkpoint
def bounded_mlp(raw):
    def wrap(orig):
        def forward(x):
            if x.shape[1] <= 23040:return orig(x)
            def apply(block):
                if torch.is_grad_enabled():
                    return checkpoint(orig,block,use_reentrant=False,preserve_rng_state=False)
                return orig(block)
            return torch.cat([apply(b) for b in x.split(4096,dim=1)],dim=1)
        return forward
    for layer in raw.model.language_model.layers:
        layer.mlp.forward=wrap(layer.mlp.forward)
