"""Cross-check the paired validation experiment against the saved examples and adapters."""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, rows, sha
from .single_response import fingerprint

MODES = {"mixed": ["plan", "scene"], "code": ["scene"], "direct": ["direct"]}
WEIGHTS = {
    "nll": lambda x: x["targets"],
    "post_cot_nll": lambda x: x["targets"] - x["cot"],
    "cot_nll": lambda x: x["cot"],
}


def manifest(pack, kind, modes):
    data = pack / (kind + ".jsonl")
    desc = read(pack / "manifest.json")[kind]
    receipt = read(pack / "verified.json")[kind]
    require(sha(data) == receipt["sha256"] == desc["sha256"], "Changed pack")
    records = []
    checks = []
    for record, check in zip(rows(data), receipt["checks"], strict=True):
        require(
            check["task"] == record["task"]
            and (501 <= record["ordinal"] <= 550) == (kind == "validation"),
            "Split drift",
        )
        if record["mode"] in modes:
            checks.append(check)
            records.append(record)
    info = {
        "tasks": [c["task"] for c in checks],
        "rows": len(checks),
        "videos": len({r["source"] for r in records}),
        "modes": modes,
        "pack": desc["sha256"],
        "peak": max(c["length"] for c in checks),
        "inputs": sum(c["length"] for c in checks),
        "targets": sum(c["targets"] for c in checks),
        "cot": sum(c["cot"] for c in checks),
        "masked_sequences": fingerprint(checks),
    }
    return {**info, "sha256": fingerprint(info)}, {r["task"]: r for r in checks}


def training(root, name):
    pack = root / ("direct-pack" if name == "direct" else "pack")
    path = root / name / "train"
    job = read(path / "config.json")
    final = read(path / "complete.json")
    adapter = path / "adapter/adapter_model.safetensors"
    meta, expected = manifest(pack, "train", MODES[name])
    require(
        sha(adapter) == final["adapter_sha256"]
        and read(path / "train_manifest.json") == meta
        and meta["sha256"] == final["dataset_sha256"] == job["sha256"]
        and final["condition"] == job["condition"] == name,
        "Not the weights trained on the selected examples",
    )
    protocol = read(root / "protocol.json")
    require(
        job["method"] == "bf16_lora"
        and job["trainable"] == 40108032
        and job["epochs"] == 1
        and job["seed"] == protocol["seed"]
        and job["peak_lr"] == protocol["training"]["peak_lr"]
        and job["r"] == protocol["lora"]["rank"]
        and job["alpha"] == protocol["lora"]["alpha"]
        and job["initialization"] == "base_without_adapter"
        and job["gpus"] == "4",
        "Not the intended independent BF16 LoRA trial",
    )
    for k, hash_ in job["code"].items():
        directory = root if k == "pack/runtime.sha256" else Path(__file__).resolve().parent
        require(sha(directory / k) == hash_, "Changed runtime: " + k)
    updates = read(path / "updates.json")
    require(
        len(updates) == job["steps"] == final["updates"] == math.ceil(len(expected) / 2),
        "Wrong epoch length",
    )
    for i, r in enumerate(updates, 1):
        items = r["examples"]
        require(
            1 <= len(items) <= 2
            and r["step"] == i
            and math.isfinite(r["loss"])
            and math.isfinite(r["grad_norm"]),
            "Bad optimizer update",
        )
        for example in items:
            c = expected.pop(example["task"])
            require(
                all(c[k] == example[k] for k in ("length", "targets", "cot"))
                and math.isfinite(example["loss"]),
                "Mismatched training labels",
            )
    require(
        not expected
        and all(meta[k] == final[k] for k in ("rows", "videos", "targets", "cot", "inputs")),
        "Did not train exactly once",
    )
    return {
        **{
            k: final[k]
            for k in (
                "rows",
                "videos",
                "targets",
                "cot",
                "inputs",
                "seconds",
                "updates",
                "adapter_sha256",
            )
        },
        "init": job["init"],
        "steps": [[v["step"], v["loss"]] for v in updates],
    }


def losses(items):
    return {
        key: sum(r[key] * f(r) for r in items) / sum(f(r) for r in items) for key, f in WEIGHTS.items()
    }


def verify_scores(base, ref, expected, weight):
    info = read(base / "summary.json")[ref]
    data = read(base / (ref + ".json"))
    plain = [{k: v for k, v in row.items() if not k.endswith("nll")} for row in data]
    require(
        fingerprint(plain) == info["examples"]
        and info["sha256"] == weight
        and [r["task"] for r in data] == sorted(expected),
        "Wrong adapter or label order",
    )
    for r in plain:
        require(all(expected[r["task"]][k] == v for k, v in r.items()), "Different validation labels")
    for name in ("plan", "scene", "all"):
        items = [r for r in data if name == "all" or r["task"].endswith("@" + name)]
        spec = info[name]
        require(
            spec["count"] == len(items)
            and spec["targets"] == sum(r["targets"] for r in items)
            and all(math.isclose(spec[k], v, abs_tol=1e-9) for k, v in losses(items).items()),
            "Unreproducible validation loss",
        )
    return data, info


def difference(test, baseline, replicates=5000):
    """Resample held-out source briefs, preserving the two targets from the same video."""
    groups = defaultdict(lambda: [0, 0])
    for a, b in zip(test, baseline, strict=True):
        require(a["task"] == b["task"] and a["targets"] == b["targets"], "Different questions")
        v = groups[a["task"].rsplit("@", 1)[0]]
        v[0] += (a["nll"] - b["nll"]) * a["targets"]
        v[1] += a["targets"]
    data = list(groups.values())

    def delta(rows):
        return sum(v for v, w in rows) / sum(w for v, w in rows)

    rng = random.Random(1217)
    distribution = sorted(delta(rng.choices(data, k=len(data))) for i in range(replicates))
    lo = replicates // 40
    return {
        "change": delta(data),
        "subjects": len(data),
        "lower": distribution[lo],
        "upper": distribution[-1 - lo],
        "lower_loss": sum(v < 0 for v, w in data),
    }


def result(root, model, group):
    name = f"{model}-{group}"
    inp = root / "attempts" / (name + ".json")
    verification = root / "verification" / (name + ".json")
    if not verification.is_file():
        return None
    doc = read(inp)
    outcomes = root / "results" / name / "summary.json"
    summary = read(outcomes)
    proof = read(verification)
    require(
        summary["source"] == proof["input"] == sha(inp)
        and sha(outcomes) == proof["sha256"]
        and summary["accepted"] == proof["accepted"]
        and doc["model"] == model
        and doc["group"] == group,
        "Wrong evaluation artifact",
    )
    examples = []
    for c, s in zip(doc["cases"], summary["scores"], strict=True):
        tid = s["task"]
        require(
            s["input"] == fingerprint(c)
            and c["task"]["task_id"] == tid
            and proof["decoded"][tid]
            == (c["task"]["canvas"]["durationInFrames"] if s["accepted"] else 0),
            "Movie not checked",
        )
        if s["accepted"]:
            require(
                sha(root / "results" / name / tid / "out/final.mp4") == s["files"]["out/final.mp4"],
                "Changed video",
            )
        a = c.get("reply") or {}
        examples.append(
            {
                **{
                    k: s.get(k)
                    for k in ("i", "task", "plan_pass", "parsed", "preview", "accepted", "verdict")
                },
                "frames": proof["decoded"][tid],
                "output": a.get("output"),
                "cot": a.get("cot"),
                "stopped": a.get("stopped"),
                "detail": str(s.get("detail") or "")[:210],
            }
        )
    return {
        "cases": examples,
        "counts": dict(Counter(x["verdict"] for x in examples)),
        "accepted": summary["accepted"],
        "attempted": len(examples),
        "frames": proof["frames"],
    }


def compare(root, modes, strict=False):
    meta, expected = manifest(root / "pack", "validation", ["plan", "scene"])
    require(
        meta["rows"] == 52 and meta["videos"] == 36 and meta["targets"] == 199230, "Frozen dev slice"
    )

    old = read(root.parent / "view1k_20261220/verification/full500/train/complete.json")
    values = {}
    metrics = {}
    jobs = {}
    for name in modes:
        jobs[name] = training(root, name)
        s = root / name / "scores"
        require(read(s / "validation.json") == meta, "Different validation set")
        for ref in ("base", "agent", name) if name == "mixed" else (name,):
            weight = {"base": None, "agent": old["adapter_sha256"]}.get(
                ref, jobs[name]["adapter_sha256"]
            )
            values[ref], metrics[ref] = verify_scores(s, ref, expected, weight)
            require(metrics[ref]["validation_sha256"] == meta["sha256"], "Changed validation data")
    require(len({r["init"] for r in jobs.values()}) == 1, "Different starting weights")
    diffs = {k: {ref: difference(values[k], values[ref]) for ref in ("base", "agent")} for k in modes}
    free = {}
    for key in (
        "teacher-given",
        "mixed-brief",
        "mixed-given",
        "code-brief",
        "code-given",
        "direct-brief",
        "base-given",
        "agent-given",
    ):
        r = result(root, *key.split("-"))
        if r:
            free[key] = r
        elif strict and key not in {"base-given", "agent-given"}:
            raise ValueError("Unfinished comparison " + key)
    return {
        "protocol": sha(root / "protocol.json"),
        "questions": sha(root / "pack/questions.json"),
        "training": jobs,
        "validation": metrics,
        "paired": diffs,
        "samples": free,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    modes = [x for x in MODES if not a.partial or (a.root / x / "scores/summary.json").exists()]
    data = compare(a.root, modes, strict=not a.partial)
    out = a.root / ("progress.json" if a.partial else "comparison.json")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(out)
    print(
        json.dumps(
            {
                "loss": {k: r["all"]["nll"] for k, r in data["validation"].items()},
                "free": {k: r["accepted"] for k, r in data["samples"].items()},
                "vs_agent": {k: v["agent"] for k, v in data["paired"].items()},
            }
        )
    )
