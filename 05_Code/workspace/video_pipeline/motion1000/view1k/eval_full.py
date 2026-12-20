"""Evaluate the base and saved adapter on 50 untouched chronological videos."""

import argparse
import datetime
import os
from pathlib import Path

import torch
import torch.distributed as dist
from encode_full import digest, log, processor, read, require
from full_model import (
    all_ranks,
    atomic_json,
    check_disjoint,
    dataset,
    initialize,
    objective,
    prepare,
    synchronized_hash,
)
from peft import set_peft_model_state_dict
from safetensors.torch import load_file


def aggregate(rows):
    weights = {
        "nll": lambda r: r["targets"],
        "cot_nll": lambda r: r["cot"],
        "post_cot_nll": lambda r: r["targets"] - r["cot"],
    }
    return {
        key: sum(r[key] * mass(r) for r in rows) / sum(mass(r) for r in rows)
        for key, mass in weights.items()
    }


@torch.no_grad()
def evaluate(items, model, proc, rank, flag):
    model.eval()
    local = []
    for i, item in enumerate(
        sorted(items, key=lambda x: -x[2]["length"])[rank :: dist.get_world_size()]
    ):
        x, check = prepare(item, proc, rank)
        scores = objective(model, x, check, evaluate=True)
        local.append(
            {
                **{key: check[key] for key in ("task", "length", "targets", "cot", "images", "turns")},
                **scores,
            }
        )
        del x
        if not rank and (i + 1) % 5 == 0:
            log(model=flag, local_videos=i + 1)
    rows = sorted([r for group in all_ranks(local) for r in group], key=lambda r: r["task"])
    require(len(rows) == len({r["task"] for r in rows}) == len(items), "Different evaluation sample")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=40))
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        train, meta = dataset(args.data, 1, 500)
        val, heldout = dataset(args.data, 501, 50)
        check_disjoint(train, val)
        completed = read(args.trained / "complete.json")
        adapter = args.trained / "adapter/adapter_model.safetensors"
        require(
            completed["dataset_sha256"] == meta["sha256"]
            and digest(adapter) == completed["adapter_sha256"],
            "Model or data changed",
        )
        processor()
        model, proc, params = initialize(rank)
        require(
            synchronized_hash(params) == read(args.trained / "config.json")["init"],
            "Base differs from training",
        )
        base = evaluate(val, model, proc, rank, "base")
        if not rank:
            atomic_json(args.output / "base.json", base)
        set_peft_model_state_dict(model, load_file(str(adapter)))
        require(
            synchronized_hash(params) == completed["weights_sha256"],
            "Saved adapter did not reload correctly",
        )
        tuned = evaluate(val, model, proc, rank, "lora")
        if not rank:
            atomic_json(args.output / "lora.json", tuned)
            for a, b in zip(base, tuned, strict=True):
                require(all(a[k] == b[k] for k in a if not k.endswith("nll")), "Unpaired comparison")
            scores = {"base": aggregate(base), "lora": aggregate(tuned)}
            scores["improved_videos"] = {
                k: sum(x[k] > y[k] for x, y in zip(base, tuned, strict=True)) for k in scores["base"]
            }
            scores["relative_drop_pct"] = {
                k: 100 * (1 - scores["lora"][k] / v) for k, v in scores["base"].items()
            }
            scores.update(
                train_videos=500,
                test_videos=50,
                training_sha256=meta["sha256"],
                test_sha256=heldout["sha256"],
                adapter_sha256=completed["adapter_sha256"],
                targets=heldout["targets"],
                cot=heldout["cot"],
            )
            atomic_json(args.output / "manifest.json", heldout)
            atomic_json(args.output / "paired.json", scores)
            log(phase="heldout", **scores)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
