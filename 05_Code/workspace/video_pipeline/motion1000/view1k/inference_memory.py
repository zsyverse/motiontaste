"""Bound inference memory on JS2 without quantizing weights or shortening prompts."""

import time
from types import MethodType

import torch
from encode_full import require
from host_stream import GIB, host_linear, place
from stream_io import progress


def project(layer, x):
    if layer.resident is None:
        return host_linear(layer, x)
    return torch.nn.functional.linear(x, layer.resident, layer.bias)


class Residency:
    """Cache more BF16 base layers after prefill. All decode steps keep the same weights."""

    def __init__(self, model):
        # place() identifies adapters by trainability. They are frozen for all actual inference.
        model.requires_grad_(False)
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.requires_grad_(True)
        place(model, 0, inference=True)
        model.requires_grad_(False)
        self.cache = []
        for mod in model.modules():
            if getattr(mod.forward, "__func__", None) is host_linear:
                mod.resident = None
                mod.forward = MethodType(project, mod)
                self.cache.append(mod)
        require(len(self.cache) == 248, "Unexpected linear module count")
        self.total = torch.cuda.get_device_properties(0).total_memory
        self.set_budget()
        self.n = 0

    def set_budget(self):
        free, _ = torch.cuda.mem_get_info(0)
        self.limit = min(13.5 * GIB, free + torch.cuda.memory_allocated(0) - 0.9 * GIB)

    def clear(self):
        for mod in self.cache:
            mod.resident = None
        self.n = 0
        torch.cuda.empty_cache()

    def prefill(self):
        self.clear()
        self.set_budget()

    def resize(self):
        # The cache only grows once after the prefill. Leave room for current
        # attention scratch buffers, the KV cache and one extra streamed layer.
        target = self.limit - 1.65 * GIB
        while self.n and torch.cuda.memory_allocated(0) > target:
            self.n -= 1
            self.cache[self.n].resident = None
        if self.n:
            return
        for mod in self.cache:
            if torch.cuda.memory_allocated(0) + mod.weight.numel() * 2 > target:
                break
            try:
                mod.resident = mod.weight.to("cuda", non_blocking=True)
            except torch.cuda.OutOfMemoryError:
                break
            self.n += 1


class DecodeProgress:
    """Emit counts only. The greedy scores pass through unchanged."""

    def __init__(self, start, manager):
        self.first = start
        self.manager = manager
        self.count = 0

    def __call__(self, input_ids, scores):
        self.count += 1
        if self.count == 1 or self.count % 128 == 0:
            if self.manager:
                self.manager.resize()
            elapsed = time.monotonic() - self.first
            progress(
                phase="tokens",
                produced=self.count,
                seconds=round(elapsed, 2),
                gpu_gib=round(torch.cuda.memory_allocated(0) / GIB, 2),
                cached=self.manager.n if self.manager else 0,
            )
        return scores
