"""Paired teacher-forced diagnostics. Each prediction is keyed to one original target."""

import math
import random
from collections import Counter, defaultdict
from statistics import fmean

from harness.results import FAILURES, POSITIVE

from .catalog import task_map
from .files import BASELINE, RUN, SHORT, local, read, records, require, sha, unique

RUNS = {"archive": BASELINE, "short": RUN}
METRICS = ("nll", "cot_nll", "post_cot_nll")
BOOTSTRAP_DRAWS = 10_000
SEED = 1217


def fitted_run(name, manifest):
    root = RUNS[name]
    results = root / "results/agent"
    meta = read(results / "metrics.json")
    adapter = read(results / "adapter/adapter_config.json")
    weights = results / "adapter/adapter_model.safetensors"
    require(sha(weights) == manifest["weights_sha256"], f"{name}: adapter changed")
    require(sha(local(SHORT, manifest["file"])) == manifest["zip_sha256"], f"{name}: package changed")
    require(
        meta["method"] == manifest["method"] == "bf16_lora"
        and adapter["r"] == manifest["lora_rank"]
        and adapter["lora_alpha"] == manifest["lora_alpha"],
        f"{name}: adapter settings changed",
    )
    for part in ("train", "val"):
        data = root / f"data/agent_{part}.jsonl"
        require(sha(data) == manifest[part + "_sha256"], f"{name}: {part} data mismatch")
    updates = [r for r in records(results / "training_steps.jsonl") if "step" in r and "loss" in r]
    require(
        [r["step"] for r in updates] == list(range(1, meta["steps"] + 1)), f"{name}: missing update"
    )
    for i, event in enumerate(updates):
        lr = (
            8e-5
            * min(1, (i + 1) / max(1, 0.04 * len(updates)))
            * (0.55 + 0.45 * math.cos(math.pi * i / len(updates)))
        )
        require(
            math.isfinite(event["loss"])
            and math.isfinite(event["grad"])
            and math.isclose(lr, event["lr"], rel_tol=1e-6),
            f"{name}: bad update {i + 1}",
        )
    require(
        sum(len(r["lengths"]) for r in updates) == meta["training_rows"]
        and sum(r["targets"] for r in updates) == meta["supervision"]["train"]["labels"],
        f"{name}: training exposure mismatch",
    )
    return dict(
        train_tasks=meta["train_tasks"],
        validation_tasks=meta["val_tasks"],
        updates=meta["steps"],
        rows=meta["training_rows"],
        ranks=meta["world_size"],
        supervision=meta["supervision"],
        seed=meta["seed"],
        peak_input_and_target=max(max(r["lengths"]) for r in updates),
        base=manifest["base_model"],
        rank=adapter["r"],
        alpha=adapter["lora_alpha"],
        trainable_parameters=manifest["parameters"],
        adapter_dtype=manifest["adapter_dtype"],
        weights_sha256=manifest["weights_sha256"],
    )


def key(row):
    return row["task"], row["index"]


def validation_rows(name, verdicts, manifest):
    root = RUNS[name]
    results = root / "results/agent"
    cross = read(RUN / f"cross_{name}_val.json")
    provenance = cross["provenance"]
    other = "short" if name == "archive" else "archive"
    require(
        provenance["model"] == other
        and provenance["set"] == name
        and provenance["val_sha256"] == manifest[name]["val_sha256"],
        "Wrong cross-evaluation split",
    )
    for model in RUNS:
        require(
            provenance["adapter_sha256"][model] == manifest[model]["weights_sha256"],
            f"{name}: cross-evaluation used another adapter",
        )
    raw = unique(records(root / "data/agent_val.jsonl"), key, "validation targets")
    scores = {
        "base": read(results / "base_val.json"),
        name: read(results / "v3_val.json"),
        other: cross["rows"],
    }
    tables = {k: unique(values, key, k) for k, values in scores.items()}
    require(all(t.keys() == raw.keys() for t in tables.values()), f"{name}: missing paired NLL")
    joined = []
    for k, source in raw.items():
        before = tables["base"][k]
        losses = {}
        for model, table in tables.items():
            score = table[k]
            require(
                score["targets"] == source["target_tokens"]
                and all(score[f] == source[f] for f in ("files", "kind", "legacy"))
                and score["cot_labels"] == before["cot_labels"]
                and score["length"] == before["length"],
                f"{model}: target mismatch {k}",
            )
            require(all(math.isfinite(score[m]) and score[m] >= 0 for m in METRICS), f"Invalid NLL {k}")
            losses[model] = {m: score[m] for m in METRICS}
        total, thought = before["targets"], before["cot_labels"]
        require(0 < thought < total, f"Bad CoT boundary: {k}")
        joined.append(
            dict(
                task=k[0],
                step=source["step"],
                kind=source["kind"],
                verdict=verdicts[(k[0], source["step"])],
                losses=losses,
                weights={"nll": total, "cot_nll": thought, "post_cot_nll": total - thought},
            )
        )
    return joined


def mean_nll(rows, model, metric):
    n = sum(x["weights"][metric] for x in rows)
    return sum(x["weights"][metric] * x["losses"][model][metric] for x in rows) / n


def paired_delta(differences, draws=BOOTSTRAP_DRAWS):
    """Equal weight per task. Resample task differences, never individual turns."""
    rng = random.Random(SEED)
    n = len(differences)
    require(n, "No paired tasks")
    boot = sorted(fmean(rng.choices(differences, k=n)) for _ in range(draws))
    return dict(
        mean=fmean(differences),
        low=boot[int(0.025 * draws)],
        high=boot[int(0.975 * draws) - 1],
        lower=sum(d < 0 for d in differences),
        tasks=n,
    )


def summarize(rows, *, paired=False):
    require(rows, "Empty validation group")
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)
    result = dict(tasks=len(tasks), rows=len(rows), outcomes=dict(Counter(x["verdict"] for x in rows)))
    for metric in METRICS:
        scores = {k: mean_nll(rows, k, metric) for k in ("base", *RUNS)}
        scores["labels"] = sum(x["weights"][metric] for x in rows)
        result[metric] = scores
    if paired:
        for metric in ("nll", "post_cot_nll"):
            for a, b in (("short", "base"), ("archive", "base"), ("short", "archive")):
                delta = [
                    mean_nll(group, a, metric) - mean_nll(group, b, metric)
                    for _, group in sorted(tasks.items())
                ]
                result[metric][f"{a}_minus_{b}"] = paired_delta(delta)
    return result


def shared_inputs():
    """Remove a held-out task if either historical adapter saw its source or asset."""
    tasks = task_map(SHORT / "tasks_200.jsonl")
    splits = [read(folder / "data/split.json") for folder in RUNS.values()]
    common = set.intersection(*(set(d["val"]) for d in splits))
    train = set.union(*(set(d["train"]) for d in splits))
    require(not common & train, "Cross-run task leakage")

    def features(tid):
        t = tasks[tid]
        return {("source", s) for s in t["meta"]["source_ids"]} | {
            ("image", i["file"]) for i in t["assets"]
        }

    training = set().union(*(features(i) for i in train))
    related = {t: sorted(features(t) & training) for t in common if features(t) & training}
    return common, related


def validation(verdicts):
    manifest = read(RUN / "adapter_manifest.json")
    require(
        manifest["archive"]["weights_sha256"] != manifest["short"]["weights_sha256"],
        "Duplicate adapter",
    )
    common, related = shared_inputs()
    report = dict(
        common_tasks=sorted(common), related=related, bootstrap_draws=BOOTSTRAP_DRAWS, seed=SEED
    )
    for name in RUNS:
        run = fitted_run(name, manifest[name])
        rows = validation_rows(name, verdicts[name], manifest)
        groups = {
            "all": rows,
            "common": [r for r in rows if r["task"] in common],
            "unshared": [r for r in rows if r["task"] in common - related.keys()],
            "failed": [r for r in rows if r["verdict"] in FAILURES],
            "review": [r for r in rows if r["verdict"] == "review"],
            "other": [r for r in rows if r["verdict"] in POSITIVE],
            "preview": [r for r in rows if r["verdict"] == "accept"],
        }
        summaries = {
            group: summarize(subset, paired=group in {"all", "failed", "unshared", "other"})
            for group, subset in groups.items()
        }
        logged = read(RUNS[name] / "results/agent/metrics.json")["validation"]
        for metric in METRICS:
            for model, original in (("base", "base"), (name, "v3")):
                require(
                    math.isclose(
                        summaries["all"][metric][model], logged[original][metric], rel_tol=1e-6
                    ),
                    f"{name}: logged {model} {metric} differs",
                )
        report[name] = {"training": run, "groups": summaries}
    return report
