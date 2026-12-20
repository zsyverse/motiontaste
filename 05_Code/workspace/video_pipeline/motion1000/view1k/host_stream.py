"""Stream frozen BF16 projections from pinned host memory for one small GPU.

Only the base matrices move between memory tiers. Gradients are computed by
ordinary torch linear layers and optimizer state remains on the assigned GPU.
"""

import json
import os
from types import MethodType

import torch
from encode_full import processor, require
from model import attach_lora, base
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3_5ForConditionalGeneration

GIB = 2**30


def stream_budget(device):
    props = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    require(
        torch.cuda.device_count() == 1
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "4"
        and "02a4d5f3-0e4d-1770-3d8e-fcf3de640e5a" in str(props.uuid).lower(),
        "Use only the original physical GPU 4",
    )
    require(torch.cuda.is_bf16_supported() and free >= 13.75 * GIB, "Insufficient free memory or BF16")
    limit = min(30 * GIB, free - 0.85 * GIB)
    torch.cuda.set_per_process_memory_fraction(limit / total, device)
    print(
        json.dumps({"phase": "stream_budget", "free_gib": free / GIB, "limit_gib": limit / GIB}),
        flush=True,
    )


def load_cpu():
    raw = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, device_map=None, attn_implementation="sdpa", local_files_only=True
    )
    require(
        not getattr(raw, "is_quantized", False)
        and not getattr(raw.config, "quantization_config", None),
        "Refuse quantization",
    )
    require(all(p.device.type == "cpu" for p in raw.parameters()), "Load on host before placement")
    require(
        all(
            m.weight.dtype == torch.bfloat16
            for m in raw.model.language_model.modules()
            if isinstance(m, torch.nn.Linear)
        ),
        "Changed projection precision",
    )
    return raw


def host_linear(layer, x):
    weight = layer.weight.to(x.device, non_blocking=True)
    return torch.nn.functional.linear(x, weight, layer.bias)


def limit_pointwise_mlp(module):
    """Tile only the position-wise feed-forward net, keeping attention and history intact."""
    original = module.forward

    def tiled(hidden):
        if hidden.size(-2) <= 14336:
            return original(hidden)
        pieces = []
        for x in hidden.split(4096, dim=-2):
            if torch.is_grad_enabled():
                # The model's LoRA dropout is zero. Save just the input to each tile.
                y = checkpoint(original, x, use_reentrant=False, preserve_rng_state=False)
            else:
                y = original(x)
            pieces.append(y)
        return torch.cat(pieces, dim=-2)

    module.forward = tiled


def place(model, device, *, inference=False, retain_gib=0.0):
    raw = model.get_base_model() if hasattr(model, "get_base_model") else model
    text = raw.model.language_model
    embed = text.embed_tokens
    resident = 0
    host = [embed.weight]
    if not inference:
        host.append(raw.lm_head.weight)
    modules = []
    for m in text.layers.modules():
        if not isinstance(m, torch.nn.Linear) or m.weight.requires_grad:
            continue
        require(m.weight.dtype == torch.bfloat16, "Non-BF16 base linear")
        amount = m.weight.nelement() * m.weight.element_size()
        if resident + amount <= retain_gib * GIB:
            resident += amount
            continue
        modules.append(m)
        host.append(m.weight)
    require(len(modules) > 0 and not any(p.requires_grad for p in host), "No eligible frozen weights")
    cpu_ids = {id(p) for p in host}
    pinned = {id(layer.weight) for layer in modules}
    require(id(embed.weight) != id(raw.lm_head.weight), "Untied head expected")

    def locate(tensor):
        if id(tensor) in pinned:
            return tensor.pin_memory()
        if id(tensor) in cpu_ids:
            return tensor
        return tensor.to(device)

    # Decide per tensor in a single traversal. Never materialize the complete
    # model on the device, even briefly during adapter initialization.
    model._apply(locate)
    for layer in text.layers:
        limit_pointwise_mlp(layer.mlp)
    for m in modules:
        require(m.weight.device.type == "cpu" and m.weight.is_pinned(), "Unpinned base matrix")
        m.forward = MethodType(host_linear, m)
    require(embed.weight.device.type == "cpu", "Input embedding must stay on host")
    require(
        all(p.device.type == "cuda" for p in model.parameters() if p.requires_grad),
        "Unexpected trainable host weights",
    )
    if inference:
        original = embed.forward

        def embed_on_host(ids):
            return original(ids.cpu()).to(ids.device)

        embed.forward = embed_on_host
        require(raw.lm_head.weight.device.type == "cuda", "Inference head must be on GPU")
    print(
        json.dumps(
            {
                "phase": "placed",
                "frozen_streamed": len(modules),
                "resident_gib": resident / GIB,
                "streamed_gib": sum(m.weight.numel() * 2 for m in modules) / GIB,
                "allocated_gib": torch.cuda.memory_allocated(device) / GIB,
            }
        ),
        flush=True,
    )


def load_training(device):
    proc = processor()
    model = attach_lora(load_cpu())
    place(model, device)
    return model, proc
