"""Derive fresh student briefs for repair collection, or a disjoint GRPO pool."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from ..rl import prepare, reward
from ..singleturn.expansion import classify
from .data import (
    ARCHIVES,
    RECEIPTS,
    ROOT,
    canonical,
    digest,
    read,
    records,
    require,
    subject_keys,
    write,
)


def short_task(subject):
    """Only the original request and canvas are visible to the student."""
    return {
        "task_id": subject["task"],
        "mode": "T2V",
        "canvas": subject["canvas"],
        "prompt": subject["brief"],
        "assets": [],
    }


def eligible(subject):
    c = subject["canvas"]
    return (
        c["fps"] == 30 and c["durationInFrames"] % 30 == 0 and 120 <= c["durationInFrames"] <= 450
    )


def subjects(data, stream):
    receipt = read(data / "audit.json")
    require(receipt["archives"] == ARCHIVES, "Expected the disjoint release")
    root = data / stream
    require(digest(root / "verified.json") == RECEIPTS[stream], "Unexpected release receipt")
    path = root / "subjects.jsonl"
    info = read(root / "summary.json")
    require(
        digest(root / "summary.json") == read(root / "verified.json")["summary"]
        and digest(path) == info["files"]["subjects.jsonl"]
        and info[stream] == receipt["checks"][stream],
        "Wrong subject manifest",
    )
    return list(records(path))


def sample(items, count, seed):
    """Largest remainder, proportional to language and video type."""
    groups = defaultdict(list)
    for t in sorted(items, key=lambda item: item["task"]):
        groups[t["language"], str(t["video_type"])].append(t)
    n = len(items)
    require(0 < count <= n, f"Expected 1..{n} prompts")
    quotas = {key: len(rows) * count // n for key, rows in groups.items()}
    for key in sorted(groups, key=lambda k: -(len(groups[k]) * count % n))[
        : count - sum(quotas.values())
    ]:
        quotas[key] += 1
    rng = random.Random(seed)
    chosen = [x for k, group in groups.items() for x in rng.sample(group, quotas[k])]
    rng.shuffle(chosen)
    return chosen


def student_tasks(data, count=2000, seed=20261221, split="train"):
    items = [s for s in subjects(data, "agent") if s["split"] == split and eligible(s)]
    chosen = sample(items, count, seed) if count else items
    return [short_task(t) for t in chosen], {
        "split": split,
        "eligible": len(items),
        "used": len(chosen),
        "seed": seed,
        "languages": Counter(t["language"] for t in chosen),
        "video_types": Counter(str(t["video_type"]) for t in chosen),
    }


def rl_pool(dataset, data):
    from hashlib import sha256

    files = ["train/planner_rl_2k/planner_rl_2k.jsonl", "train/coder_rl_2k/coder_rl_2k_all.jsonl"]
    tasks = [t for name in files for t in records(dataset / name)]
    candidates = reward.eligible(tasks, dataset / "split_index.tsv")
    ids, sources, prompts = set(), set(), set()
    for name in (
        "benchmark/benchmark_400_all.jsonl",
        "benchmark/heldout_related.jsonl",
        "val/val_holdout_500_all.jsonl",
    ):
        for t in records(dataset / name):
            ids.add(t["task_id"])
            sources.update(t["meta"].get("source_ids", []))
            prompts.add(canonical(t["prompt"]))
    for stream in ("single", "agent"):
        for dest, src in zip(
            (ids, sources, prompts), subject_keys(subjects(data, stream)), strict=True
        ):
            dest.update(src)

    def priority(t):
        return t["meta"]["licence_class"] != "open", sha256(t["task_id"].encode()).hexdigest()

    selected, exclusions = [], Counter()
    for t in sorted(candidates, key=priority):
        key = t["task_id"]
        refs = set(t["meta"]["source_ids"])
        prompt = canonical(t["prompt"])
        reason = classify(t)
        if key in ids or sources & refs or prompt in prompts:
            reason = "overlap"
        if reason:
            exclusions[reason] += 1
            continue
        selected.append(t)
        ids.add(key)
        sources.update(refs)
        prompts.add(prompt)
    random.Random(21).shuffle(selected)
    require(selected, "Empty RL set")
    return selected, {
        "original": len(tasks),
        "eligible": len(candidates),
        "used": len(selected),
        "excluded": exclusions,
        "licences": Counter(t["meta"]["licence_class"] for t in selected),
    }


def save_rl(tasks, out):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = prepare.rows(tasks)
    require(
        all([m["role"] for m in r["prompt"]] == ["system", "user"] for r in rows),
        "Assistant content in initial prompt",
    )
    pq.write_table(pa.Table.from_pylist(rows), out)
    require(pq.read_table(out).to_pylist() == rows, "Parquet round trip failed")


def main():
    import json
    import os

    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("repair", "validation", "rl"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, help="New directory. Omit to print counts only.")
    p.add_argument("--count", type=int, help="Subsample student or validation prompts")
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--opponents", type=int, default=2, help="Use 0 for all pairs")
    args = p.parse_args()
    if args.kind == "rl":
        require(
            args.count is None and args.group >= 2, "Use the entire pool and at least two rollouts"
        )
        tasks, stats = rl_pool(ROOT.parent / "dataset", args.data)
        n = len(tasks)
        stats.update(group=args.group, opponents=args.opponents or "all")
        stats["rollouts_cap"] = n * args.group
        stats["judge_requests_cap"] = n * (
            args.group + len(reward.pairs(args.group, args.opponents or None))
        )
    else:
        count = args.count if args.count is not None else (2000 if args.kind == "repair" else None)
        require(count is None or count > 0, "Invalid sample size")
        split = "train" if args.kind == "repair" else "validation"
        tasks, stats = student_tasks(args.data, count, split=split)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        prompts = args.out / "tasks.jsonl"
        with prompts.open("x") as f:
            for task in tasks:
                print(json.dumps(task, ensure_ascii=False), file=f)
        stats["tasks_sha256"] = digest(prompts)
        if args.kind == "rl":
            parquet = args.out / "train.parquet"
            save_rl(tasks, parquet)
            stats["parquet_sha256"] = digest(parquet)
        write(args.out / "stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
