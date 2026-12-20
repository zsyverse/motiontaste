"""BF16 Qwen3.5-9B with multi-turn causal supervision. One video per sequence."""

import hashlib
import json
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
from encode_full import encode, load_shard, read, require


def atomic_json(path, obj):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    temporary.replace(path)


def dataset(root, first, count):
    """Bind each chronological slice to its CPU-verified image, token and loss masks."""
    items, fingerprints = [], []
    expected = first
    for folder in sorted(root.glob("full-????-????")):
        if not folder.is_dir():
            continue
        start, end = map(int, folder.name.split("-")[1:])
        if end < first or start >= first + count:
            continue
        require(start == expected and end < first + count, "Gap, overlapping range or uneven boundary")
        rows, manifest = load_shard(folder)
        report = read(folder / "verified.json")
        require(
            manifest["first"] == start
            and manifest["last"] == end
            and manifest["episodes_sha256"] == report["summary"]["sha256"],
            "Mismatched archive",
        )
        fingerprints.append([folder.name, manifest["episodes_sha256"], manifest["audit_sha256"]])
        for row, check in zip(rows, report["checks"], strict=True):
            require(
                row["task"] == check["task"]
                and len(row["turns"]) == check["turns"]
                and 0 < check["cot"] < check["targets"] < check["length"],
                "Missing labels",
            )
            items.append((folder, row, check))
        expected = end + 1
    require(len(items) == count and expected == first + count, "Incomplete dataset")
    sources = set()
    for _, row, _ in items:
        ids = set(row["source_ids"])
        require(ids and sources.isdisjoint(ids), "Repeated source")
        sources.update(ids)
    for key in ("task", "mp4_sha256", "prompt_sha256"):
        require(len({row[key] for _, row, _ in items}) == count, f"Duplicated {key}")
    meta = {
        "first": first,
        "videos": len(items),
        "tasks": [r["task"] for _, r, _ in items],
        "parts": fingerprints,
        "peak": max(c["length"] for _, _, c in items),
        **{
            key: sum(c[key] for _, _, c in items)
            for key in ("length", "turns", "supervised", "images", "vision_tokens", "cot", "targets")
        },
    }
    meta["sha256"] = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return items, meta


def check_disjoint(train, val):
    for key in ("task", "prompt_sha256", "mp4_sha256", "code_sha256"):
        a = {r[key] for _, r, _ in train}
        b = {r[key] for _, r, _ in val}
        require(not a & b, f"Shared {key} across training and validation")

    def sources(items):
        return {s for _, r, _ in items for s in r["source_ids"]}

    def media(items):
        return {
            digest
            for root in {p for p, _, _ in items}
            for digest in read(root / "manifest.json")["images"].values()
        }

    require(not sources(train) & sources(val), "Cross-split source")
    require(not media(train) & media(val), "Cross-split image bytes")


def slurm_card():
    """Slurm selects the physical card on Lovelace. Keep its device mask unchanged."""
    return (
        os.environ.get("MT_SLURM_SINGLE") == "1"
        and bool(os.environ.get("SLURM_JOB_ID"))
        and bool(os.environ.get("CUDA_VISIBLE_DEVICES"))
        and "," not in os.environ["CUDA_VISIBLE_DEVICES"]
    )


def initialize(rank):
    from lowmem import move_frozen
    from model import load

    world = {"4,7": 2, "4": 1}.get(os.environ.get("CUDA_VISIBLE_DEVICES"))
    if slurm_card():
        world = 1
    require(
        world and torch.cuda.device_count() == dist.get_world_size() == world, "Wrong devices/ranks"
    )
    torch.cuda.set_device(rank)
    torch.manual_seed(1217)
    if os.environ.get("MOTION_STREAM") == "1":
        from host_stream import load_training, stream_budget

        stream_budget(rank)
        model, proc = load_training(rank)
    else:
        require(
            torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0] > 32 * 1024**3,
            "GPU busy or lacks BF16",
        )
        model, proc = load(rank)
    if not os.environ.get("KEEP_ON_GPU"):
        move_frozen(model)
    params = [p for p in model.parameters() if p.requires_grad]
    require(
        len(params) == 400 and sum(p.numel() for p in params) == 40108032, "Unexpected LoRA parameters"
    )
    require(all(p.dtype == torch.float32 for p in params), "Unexpected adapter precision")
    # Explicitly synchronize the newly initialized low-rank matrices before training.
    initial = torch.cat([p.detach().flatten() for p in params]).cpu()
    dist.broadcast(initial, src=0)
    install(params, initial)
    return model, proc, params


@torch.no_grad()
def install(params, flat):
    for p, part in zip(params, flat.split([p.numel() for p in params]), strict=True):
        p.copy_(part.view_as(p))


def parameter_hash(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def prepare(item, proc, rank):
    folder, row, reference = item
    x, check = encode(row, folder, proc)
    require(check == reference, f"Input or mask differs across machines for {row['task']}")
    return {k: v.to(rank) for k, v in x.items()}, check


def objective(model, x, check, *, evaluate=False, probe=False):
    """Gather all valid next-token predictions after one causal forward pass.

    All previous observations, masked failures and completed actions are part of
    the same input. Position t-1 predicts label t. No loss is taken on tool output.
    """
    from liger_kernel.transformers.fused_linear_cross_entropy import (
        LigerFusedLinearCrossEntropyLoss,
    )

    ids = x["input_ids"]
    spans = check["spans"]
    pieces = [torch.arange(a, c, device=ids.device) for a, _, c in spans]
    positions = torch.cat(pieces)
    labels = ids[0].index_select(0, positions)
    require(
        len(labels) == check["targets"] == sum(c - a for a, b, c in spans), "Wrong supervision mask"
    )
    raw = model.get_base_model()
    offload = not evaluate and not os.environ.get("KEEP_ON_GPU")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext():
            hidden = raw.model(**x, use_cache=False).last_hidden_state
            h = hidden[0].index_select(0, positions - 1).contiguous()
        del hidden
        weight = raw.lm_head.weight.to(h.device)
        ce = LigerFusedLinearCrossEntropyLoss()
        if not evaluate:
            return ce(weight, h, labels)
        require(not torch.is_grad_enabled(), "Disable gradients for evaluation")
        reasoning = torch.cat([part < b for part, (_, b, _) in zip(pieces, spans, strict=True)])
        require(int(reasoning.sum()) == check["cot"], "Incorrect reasoning count")

        def masked(mask):
            return ce(weight, h[mask].contiguous(), labels[mask].contiguous()).float()

        cot = masked(reasoning)
        post = masked(~reasoning)
        count = check["cot"]
        loss = (cot * count + post * (len(labels) - count)) / len(labels)
        if probe:
            full = ce(weight, h, labels).float()
            require(
                torch.allclose(full, loss, rtol=0.003, atol=0.001),
                "CoT/action masks do not partition labels",
            )
            # A sparse reference against ordinary cross entropy at every span boundary.
            offsets = []
            offset = 0
            for a, b, c in spans:
                offsets.extend([offset, offset + b - a, offset + c - a - 1])
                offset += c - a
            logits = torch.nn.functional.linear(h[offsets], weight)
            vanilla = torch.nn.functional.cross_entropy(logits.float(), labels[offsets])
            fused = ce(weight, h[offsets], labels[offsets]).float()
            require(
                torch.allclose(vanilla, fused, rtol=0.01, atol=0.02), "Fused / reference CE mismatch"
            )
        require(torch.isfinite(loss).item(), "Non-finite validation loss")
        return {"nll": loss.item(), "cot_nll": cot.item(), "post_cot_nll": post.item()}


def average_gradients(params, local_count=1):
    require(all(p.grad is not None for p in params), "Missing adapter gradient")
    flat = torch.cat([p.grad.flatten() for p in params])
    cpu = flat.cpu()
    dist.all_reduce(cpu, op=dist.ReduceOp.SUM)
    flat.copy_(cpu.div_(dist.get_world_size() * local_count))
    for p, g in zip(params, flat.split([p.numel() for p in params]), strict=True):
        p.grad = g.view_as(p)
    return torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()


def all_ranks(item):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, item)
    return values


def synchronized_hash(params):
    names = all_ranks(parameter_hash(params))
    require(len(set(names)) == 1, "Adapter weights diverged across ranks")
    return names[0]
