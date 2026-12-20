"""Paired validation on the same isolated questions, using the saved adapter for each condition."""

import argparse
import datetime
from pathlib import Path

import torch
import torch.distributed as dist
from encode_full import digest, log, read, require
from eval_full import aggregate, evaluate
from fit import PREVIOUS
from full_model import atomic_json, initialize, synchronized_hash
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from single_data import MODES, examples, fingerprint


def load_adapter(model, params, root):
    complete = read(root / "train/complete.json")
    path = root / "train/adapter/adapter_model.safetensors"
    require(digest(path) == complete["adapter_sha256"], "Changed run")
    weights = load_file(str(path))
    require(
        len(weights) == len(params) == 400
        and all(torch.isfinite(v).all().item() for v in weights.values()),
        "Unexpected adapter structure",
    )
    set_peft_model_state_dict(model, weights)
    require(synchronized_hash(params) == complete["weights_sha256"], "Adapter did not reload exactly")
    return complete["adapter_sha256"]


def score(mode):
    out = Path(mode) / "scores"
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    items, meta = examples(Path("pack"), "validation", ("plan", "scene"))
    require(
        all(500 < r["ordinal"] <= 550 for _, r, _ in items),
        "The paired evaluation requires held-out examples",
    )
    trained = Path(mode) / "train"
    config = read(trained / "config.json")
    require(config["condition"] == mode and config["epochs"] == 1, "Wrong run")
    data = Path("direct-pack" if mode == "direct" else "pack")
    _, train = examples(data, "train", MODES[mode])
    require(train["sha256"] == read(trained / "complete.json")["dataset_sha256"], "Wrong sample list")
    model, proc, params = initialize(0)
    require(synchronized_hash(params) == config["init"], "Changed base")
    atomic_json(out / "validation.json", meta)
    order = ["base", "agent", mode] if mode == "mixed" else [mode]
    result = {}
    for key in order:
        adapter = None
        if key != "base":
            adapter = load_adapter(model, params, PREVIOUS if key == "agent" else Path(key))
        rows = evaluate(items, model, proc, 0, key)
        proof = fingerprint([{k: v for k, v in row.items() if not k.endswith("nll")} for row in rows])
        summary = {
            "model": key,
            "sha256": adapter,
            "examples": proof,
            "validation_sha256": meta["sha256"],
        }
        for kind in ("plan", "scene", "all"):
            group = [r for r in rows if kind == "all" or r["task"].endswith("@" + kind)]
            summary[kind] = {
                "count": len(group),
                "targets": sum(r["targets"] for r in group),
                **aggregate(group),
            }
        if key == "base":
            reference = summary
        else:
            if mode != "mixed":
                reference = read(Path("mixed/scores/summary.json"))["base"]
            require(
                proof == reference["examples"] and meta["sha256"] == reference["validation_sha256"],
                "Non-paired comparison",
            )
        atomic_json(out / (key + ".json"), rows)
        log(phase="scored", **summary)
        result[key] = summary
    atomic_json(out / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    opts = p.parse_args()
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=40))
    try:
        require(dist.get_world_size() == 1, "Use the designated device")
        score(opts.mode)
    finally:
        dist.destroy_process_group()
