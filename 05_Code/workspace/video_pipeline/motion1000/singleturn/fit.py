"""One fresh, resumable BF16 LoRA per condition. Reuse the previous model and loss code."""

import argparse
import datetime
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from encode_full import digest, read, require
from full_model import (
    atomic_json,
    average_gradients,
    initialize,
    install,
    objective,
    prepare,
    synchronized_hash,
)
from single_data import MODES, examples
from train_full import PEAK_LR, SEED, learning_rate, report, save_resume

PREVIOUS = Path("../full500_stream")


def schedule(items):
    """Two equally weighted replies per update. An odd final reply is never duplicated."""
    order = list(range(len(items)))
    random.Random(SEED).shuffle(order)
    return [order[i : i + 2] for i in range(0, len(items), 2)]


def snapshot(config, out, params, optimizer, groups, items):
    checkpoint = out / "restart.pt"
    if not checkpoint.is_file():
        return []
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(state["signature"] == config, "New configuration requires a separate destination")
    history = state["history"]
    require(
        0 < len(history) <= len(groups) and torch.isfinite(state["weights"]).all().item(),
        "Invalid checkpoint",
    )
    for j, record in enumerate(history, 1):
        require(
            record["step"] == j
            and record["lr"] == learning_rate(j, len(groups))
            and [items[i][2]["task"] for i in groups[j - 1]] == [r["task"] for r in record["examples"]],
            "Changed schedule or examples",
        )
    install(params, state["weights"])
    require(
        torch.equal(torch.cat([p.detach().flatten() for p in params]).cpu(), state["weights"]),
        "Restore mismatch",
    )
    optimizer.load_state_dict(state["optimizer"])
    require(
        len(optimizer.state) == len(params)
        and all(
            int(optimizer.state[p]["step"]) == len(history)
            and optimizer.state[p]["exp_avg"].shape == optimizer.state[p]["exp_avg_sq"].shape == p.shape
            for p in params
        ),
        "Wrong optimizer state",
    )
    return history


def train(args):
    out = args.folder / "train"
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not (out / "complete.json").exists(), "Training is already complete")
    items, meta = examples(args.data, "train", MODES[args.mode])
    groups = schedule(items)
    require(all(1 <= r["ordinal"] <= 500 for _, r, _ in items), "Encountered validation data")
    before = read(PREVIOUS / "train/config.json")
    report(
        phase="start", condition=args.mode, rows=len(items), videos=meta["videos"], updates=len(groups)
    )
    model, proc, params = initialize(0)
    initial = synchronized_hash(params)
    require(
        initial == before["init"] and sum(p.numel() for p in params) == before["trainable"],
        "Base initialization differs from the streamed BF16 experiment",
    )
    opt = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=0.01, fused=True)
    config = {
        "condition": args.mode,
        "base": "Qwen3.5-9B",
        "method": "bf16_lora",
        "r": 16,
        "alpha": 32,
        "epochs": 1,
        "gpus": "4",
        "trainable": before["trainable"],
        "init": initial,
        "seed": SEED,
        "peak_lr": PEAK_LR,
        "steps": len(groups),
        "sha256": meta["sha256"],
        "code": {
            p: digest(Path(p)) for p in ("fit.py", "single_data.py", "env.sh", "pack/runtime.sha256")
        },
        "initialization": "base_without_adapter",
    }
    history = snapshot(config, out, params, opt, groups, items)
    atomic_json(out / "config.json", config)
    atomic_json(out / "train_manifest.json", meta)
    report(phase="training", resume=len(history), peak=meta["peak"], init=initial)
    previous = history[-1]["seconds"] if history else 0.0
    start = time.monotonic()
    for j, idx in enumerate(groups, 1):
        if j <= len(history):
            continue
        lr = learning_rate(j, len(groups))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        records = []
        for i in idx:
            x, c = prepare(items[i], proc, 0)
            require(len(c["spans"]) == 1 and c["cot"] > 0, "Missing CoT")
            loss = objective(model, x, c)
            require(torch.isfinite(loss).item(), "Non-finite loss")
            loss.backward()
            records.append(
                {k: c[k] for k in ("task", "length", "targets", "cot")} | {"loss": loss.item()}
            )
            del x, loss
        norm = average_gradients(params, len(records))
        require(math.isfinite(norm) and norm > 0, "Invalid gradient")
        opt.step()
        row = {
            "step": j,
            "lr": lr,
            "seconds": previous + time.monotonic() - start,
            "loss": sum(r["loss"] for r in records) / len(records),
            "grad_norm": norm,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "examples": records,
        }
        history.append(row)
        report(**row)
        if j % 20 == 0 or j == len(groups):
            save_resume(out, params, opt, history, config)
    used = [r for update in history for r in update["examples"]]
    require(
        sorted(meta["tasks"]) == sorted(r["task"] for r in used),
        "The epoch omitted or repeated an example",
    )
    for key in ("cot", "targets", "length"):
        require(
            sum(r[key] for r in used) == meta["inputs" if key == "length" else key],
            "Wrong epoch totals",
        )
    weights = synchronized_hash(params)
    require(
        weights != initial and all(torch.isfinite(p).all().item() for p in params), "Invalid adapter"
    )
    model.save_pretrained(out / "adapter", safe_serialization=True)
    window = min(25, len(history))
    complete = {
        "condition": args.mode,
        "updates": len(history),
        "rows": len(used),
        "videos": meta["videos"],
        "targets": meta["targets"],
        "cot": meta["cot"],
        "inputs": meta["inputs"],
        "weights_sha256": weights,
        "adapter_sha256": digest(out / "adapter/adapter_model.safetensors"),
        "dataset_sha256": meta["sha256"],
        "seconds": history[-1]["seconds"],
        "peak_gib": max(r["peak_gib"] for r in history),
        "first_updates": sum(u["loss"] for u in history[:window]) / window,
        "last_updates": sum(u["loss"] for u in history[-window:]) / window,
    }
    atomic_json(out / "complete.json", complete)
    report(phase="trained", **complete)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    p.add_argument("data", type=Path)
    p.add_argument("folder", type=Path)
    opts = p.parse_args()
    require(
        os.environ["CUDA_VISIBLE_DEVICES"] == "4"
        and os.environ["MOTION_STREAM"] == "1"
        and opts.folder.name == opts.mode,
        "Wrong card, precision path or experiment folder",
    )
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=40))
    try:
        require(dist.get_world_size() == 1, "One assigned GPU required")
        train(opts)
    finally:
        dist.destroy_process_group()
