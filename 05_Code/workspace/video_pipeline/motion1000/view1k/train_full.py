"""One pass over 500 complete video trajectories. No other videos enter training."""

import argparse
import datetime
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from encode_full import digest, processor, require
from full_model import (
    all_ranks,
    atomic_json,
    average_gradients,
    dataset,
    initialize,
    install,
    objective,
    prepare,
    slurm_card,
    synchronized_hash,
)

SEED = 1217
PEAK_LR = 4e-5
TRAIN_COUNT = 500


def report(**row):
    if not dist.get_rank():
        print(json.dumps({"time": time.time(), **row}), flush=True)


def schedule(items):
    """One different video on each rank, each trajectory exactly once."""
    rng = random.Random(SEED)
    order = list(range(len(items)))
    rng.shuffle(order)
    order.sort(key=lambda i: items[i][2]["length"])
    groups = [order[i : i + 2] for i in range(0, len(items), 2)]
    rng.shuffle(groups)
    require(
        all(len(g) == 2 for g in groups)
        and sorted(i for g in groups for i in g) == list(range(len(items))),
        "Each trajectory needs a unique rank and update",
    )
    return groups


def learning_rate(step, total):
    warmup = math.ceil(0.05 * total)
    if step <= warmup:
        return PEAK_LR * step / warmup
    progress = (step - warmup) / (total - warmup)
    return PEAK_LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def save_resume(out, params, opt, history, signature):
    if dist.get_rank():
        return
    state = {
        "weights": torch.cat([p.detach().flatten() for p in params]).cpu(),
        "optimizer": opt.state_dict(),
        "history": history,
        "signature": signature,
    }
    tmp = out / "restart.tmp"
    torch.save(state, tmp)
    tmp.replace(out / "restart.pt")
    atomic_json(out / "updates.json", history)


def batch(model, proc, params, opt, assigned, rank, lr, *, probe=False):
    require(len(assigned) * dist.get_world_size() == 2, "A step must contain two videos")
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    results = []
    for item in assigned:
        x, check = prepare(item, proc, rank)
        row = {
            k: check[k] for k in ("task", "length", "images", "targets", "cot", "turns", "supervised")
        }
        if probe:
            model.eval()
            with torch.no_grad():
                row["reference"] = objective(model, x, check, evaluate=True, probe=True)
            model.train()
        loss = objective(model, x, check)
        require(torch.isfinite(loss).item(), "Non-finite train loss")
        loss.backward()
        row.update(loss=loss.item(), peak_gib=torch.cuda.max_memory_allocated(rank) / 2**30)
        results.append(row)
        del x, loss
    # Sum the two FP32 gradients before averaging. Clip and step only once per pair.
    grad = average_gradients(params, len(assigned))
    require(math.isfinite(grad) and grad > 0, "Non-positive gradient")
    opt.step()
    for row in results:
        row["grad_before_clip"] = grad
    return [row for group in all_ranks(results) for row in group]


def probe_longest(items, out, model, proc, params, opt, rank):
    test = []
    for key in ("length", "targets", "images", "turns"):
        ordered = sorted(range(len(items)), key=lambda i: -items[i][2][key])
        if ordered[0] not in test:
            test.append(ordered[0])
    for index in sorted(range(len(items)), key=lambda i: -items[i][2]["length"]):
        if len(test) >= 4:
            break
        if index not in test:
            test.append(index)
    initial = synchronized_hash(params)
    scores = []
    for i in range(0, len(test), 2):
        assigned = [items[j] for j in test[i : i + 2][rank :: dist.get_world_size()]]
        observations = batch(model, proc, params, opt, assigned, rank, 4e-6, probe=True)
        scores.extend(observations)
        report(probe=observations)
    final = synchronized_hash(params)
    require(initial != final, "No weight update")
    if not rank:
        atomic_json(
            out / "passed.json",
            {"size": len(items), "examples": scores, "initial": initial, "after": final},
        )
    report(phase="probe_ok", count=len(scores))


def read_order(folder):
    order = json.loads((folder / "module-order.json").read_text())
    require(
        all(
            order[k]
            for k in ("Qwen3_5DecoderLayer", "Qwen3_5GatedDeltaNet", "Qwen3_5MLP", "Qwen3_5Attention")
        ),
        "Missing projection order",
    )
    return order


def from_dual(source, signature):
    """Validate the saved two-rank run before switching to gradient accumulation."""
    require(
        signature["world_size"] == 1 and signature["gpus"] in ("4", "slurm:1"),
        "Invalid recovery target",
    )
    require(not (source / "train/complete.json").exists(), "Original run already finished")
    snapshot = source / "evidence/dual40"
    saved = snapshot / "restart.pt"
    old = json.loads((snapshot / "config.json").read_text())
    require(old["world_size"] == 2 and old["gpus"] == "4,7", "Expected the two-rank checkpoint")
    for field, value in signature.items():
        if field == "init" and "host_stream.py" in signature["sources"]:
            # CPU and GPU attachment use different initial random factors. No freshly
            # initialized value may survive the full restore. Recheck step 41 below.
            probe = Path(__file__).resolve().parent / "evidence/probe-500/passed.json"
            proof = json.loads(probe.read_text())
            require(
                proof["size"] == 500 and proof["initial"] == value and len(proof["examples"]) == 4,
                "Host-stream initialization differs from the completed probe",
            )
        elif field == "init" and signature["gpus"] == "slurm:1":
            # Different PyTorch versions can seed fresh LoRA matrices differently. All are replaced.
            proof = source.parent / "evidence"

            def weights(folder):
                lines = (folder / "model-weights.sha256").read_text().splitlines()
                return [(Path(p).name, h) for h, p in map(str.split, lines)]

            original = source / "evidence"
            require(
                len(weights(proof)) == 4 and weights(proof) == weights(original), "Unequal base weights"
            )
            require(read_order(proof) == read_order(original), "Parameter enumeration order changed")
        elif field not in ("sources", "gpus", "world_size"):
            require(old[field] == value, "Changed training configuration: " + field)
    for name, original in old["sources"].items():
        require(digest(source / name) == original, "Changed original source: " + name)
        if name not in {"train_full.py", "full_model.py"}:
            require(signature["sources"][name] == original, "Changed base or encoder")
    state = torch.load(saved, weights_only=True, map_location="cpu")
    require(state["signature"] == old, "Checkpoint config mismatch")
    require(state["history"] == json.loads((snapshot / "updates.json").read_text()), "Wrong history")
    require(len(state["history"]) == 40, "Unexpected handoff step")
    return state, {"after_step": len(state["history"]), "checkpoint": digest(saved), "original": old}


def train(items, meta, out, model, proc, params, opt, rank):
    groups = schedule(items)
    require(len(items) == TRAIN_COUNT and len(groups) == 250, "Expected 500 full videos")
    source = Path(__file__).resolve().parent
    signature = {
        "base": "Qwen3.5-9B",
        "method": "bf16_lora",
        "r": 16,
        "alpha": 32,
        "trainable": sum(p.numel() for p in params),
        "sha256": meta["sha256"],
        "seed": SEED,
        "videos": TRAIN_COUNT,
        "world_size": dist.get_world_size(),
        "gpus": "slurm:1" if slurm_card() else os.environ["CUDA_VISIBLE_DEVICES"],
        "steps": len(groups),
        "epochs": 1,
        "peak_lr": PEAK_LR,
        "init": synchronized_hash(params),
        "sources": {
            n: digest(source / n)
            for n in (
                "train_full.py",
                "full_model.py",
                "encode_full.py",
                "model.py",
                "lowmem.py",
                "qwen_check.py",
            )
        },
    }
    if os.environ.get("MOTION_STREAM") == "1":
        signature["sources"]["host_stream.py"] = digest(source / "host_stream.py")
    history = []
    require(not (out / "complete.json").exists(), "This run has already completed")
    saved = out / "restart.pt"
    old_run = os.environ.get("MOTION_DUAL_SOURCE")
    if saved.is_file() or old_run:
        if saved.is_file():
            state = torch.load(saved, weights_only=True, map_location="cpu")
            require(state["signature"] == signature, "Training settings or data changed before resume")
        else:
            state, provenance = from_dual(Path(old_run), signature)
            atomic_json(out / "handoff.json", provenance)
        states = state["optimizer"]["state"]
        require(
            len(states) == len(params)
            and state["optimizer"]["param_groups"][0]["params"] == list(range(len(params)))
            and all(
                states[i]["exp_avg"].shape == p.shape == states[i]["exp_avg_sq"].shape
                and int(states[i]["step"]) == len(state["history"])
                for i, p in enumerate(params)
            ),
            "Optimizer shape, step or parameter order mismatch",
        )
        require(torch.isfinite(state["weights"]).all().item(), "Invalid LoRA snapshot")
        install(params, state["weights"])
        require(
            all(
                torch.equal(p.detach().flatten().cpu(), chunk)
                for p, chunk in zip(
                    params, state["weights"].split([p.numel() for p in params]), strict=True
                )
            ),
            "Restore mismatch",
        )
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        for j, row in enumerate(history, 1):
            expected = [items[idx][2]["task"] for idx in groups[j - 1]]
            require(
                [v["task"] for v in row["videos"]] == expected
                and row["step"] == j
                and row["lr"] == learning_rate(j, len(groups)),
                "Unexpected batch order or learning rate",
            )
        del state
        synchronized_hash(params)
    if not rank:
        atomic_json(out / "config.json", signature)
        atomic_json(out / "train_manifest.json", meta)
    report(phase="training", resume_at=len(history), max_len=meta["peak"], **signature)
    begin = time.monotonic()
    for j, indices in enumerate(groups, 1):
        if j <= len(history):
            continue
        lr = learning_rate(j, len(groups))
        assigned = [items[i] for i in indices[rank :: dist.get_world_size()]]
        samples = batch(model, proc, params, opt, assigned, rank, lr)
        if old_run and "host_stream.py" in signature["sources"] and j == 41:
            # This pair finished on both GPUs but had not been checkpointed.
            # Validate the resumed state against that run before accepting more steps.
            old = Path(old_run)
            file = old / (old / "evidence/training_log").read_text().strip()
            logs = [
                json.loads(line)
                for line in file.read_text().splitlines()
                if line.startswith("{") and '"step": 41,' in line
            ]
            require(len(logs) == 1 and logs[0]["lr"] == lr, "No original reference update")
            original = logs[0]["videos"]
            errors = {}
            for a, b in zip(original, samples, strict=True):
                require(
                    all(
                        a[k] == b[k]
                        for k in ("task", "length", "targets", "cot", "turns", "images", "supervised")
                    ),
                    "Recovery pair changed",
                )
            for key, tolerance in (("loss", 0.001), ("grad_before_clip", 0.002)):
                errors[key] = max(
                    abs(a[key] - b[key]) / abs(a[key]) for a, b in zip(original, samples, strict=True)
                )
                require(errors[key] <= tolerance, "Step 41 differs in " + key)
            atomic_json(
                out / "replay41.json",
                {"max_relative_error": errors, "dual": original, "single": samples},
            )
            report(phase="replay_verified", **errors)
        step = {
            "step": j,
            "lr": lr,
            "loss": sum(r["loss"] for r in samples) / 2,
            "seconds": time.monotonic() - begin,
            "videos": samples,
        }
        history.append(step)
        report(**step)
        if j % 20 == 0 or j == len(groups):
            save_resume(out, params, opt, history, signature)
            dist.barrier()
    used = [v for r in history for v in r["videos"]]
    require(
        len(used) == TRAIN_COUNT and sorted(r["task"] for r in used) == sorted(meta["tasks"]),
        "Not every video contributed exactly once",
    )
    for k in ("targets", "cot", "turns", "images", "supervised"):
        require(sum(v[k] for v in used) == meta[k], f"Incorrect epoch total for {k}")
    fingerprint = synchronized_hash(params)
    require(fingerprint != signature["init"], "No update")
    if not rank:
        dest = out / "adapter"
        model.save_pretrained(dest, safe_serialization=True)
        adapter = digest(dest / "adapter_model.safetensors")

        def mean(group):
            return sum(row["loss"] for row in group) / len(group)

        result = {
            "trained_videos": len(used),
            "updates": len(history),
            "peak_gib": max(x["peak_gib"] for x in used),
            "epoch_mean_loss": mean(history),
            "first_25_updates": mean(history[:25]),
            "last_25_updates": mean(history[-25:]),
            "adapter_sha256": adapter,
            "weights_sha256": fingerprint,
            "dataset_sha256": meta["sha256"],
            "targets": meta["targets"],
            "cot": meta["cot"],
            "turns": meta["turns"],
            "supervised": meta["supervised"],
        }
        atomic_json(out / "complete.json", result)
        report(phase="trained", **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", type=int, help="Only run disposable smoke tests on this many videos")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=40))
    try:
        args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        count = args.probe if args.probe is not None else TRAIN_COUNT
        require(4 <= count <= TRAIN_COUNT, "Invalid video count")
        items, meta = dataset(args.data, 1, count)
        require(len(set(all_ranks(meta["sha256"]))) == 1, "Ranks disagree on data")
        report(phase="dataset", **{k: v for k, v in meta.items() if k not in ("tasks", "parts")})
        processor()
        model, proc, params = initialize(rank)
        opt = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=0.01, fused=True)
        if args.probe is not None:
            probe_longest(items, args.output, model, proc, params, opt, rank)
        else:
            train(items, meta, args.output, model, proc, params, opt, rank)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
