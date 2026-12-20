"""Separate partition membership, file reuse, and actual experiment exposure."""

import os
from collections import Counter, defaultdict
from pathlib import Path

from .catalog import PROTECTED, audit_pool, audit_views, canonical, task_map
from .files import (
    ARCHIVE,
    PILOT,
    PIPELINE,
    REPORTS,
    ROOT,
    SHORT,
    read,
    records,
    require,
    save_json,
)


def used_holdouts(tasks, index):
    """Conservative lower bound from recorded runs, including renamed workspaces."""
    protected = {k for k, row in index.items() if row["split"] in PROTECTED}
    by_prompt = {canonical(tasks[k]["prompt"]): k for k in protected if tasks[k]["mode"] != "V2C"}
    seen = defaultdict(list)
    for path, dirs, files in os.walk(PIPELINE):
        dirs[:] = sorted(
            d
            for d in dirs
            if d
            not in {
                "node_modules",
                "__pycache__",
                ".git",
                ".cache",
                "src",
                "out",
                "public",
                "snaps",
                "pack",
                "decisions",
                "trace",
            }
        )
        folder = Path(path)
        if "run_summary.json" in files:
            record = read(folder / "run_summary.json")
            key = (
                folder.name
                if folder.name in protected
                else by_prompt.get(canonical(record.get("prompt") or ""))
            )
            if key:
                seen[key].append(str(folder.relative_to(ROOT)))
        elif folder.name in protected and (folder / "trace/calls.jsonl").is_file():
            seen[folder.name].append(str(folder.relative_to(ROOT)))
    return dict(sorted(seen.items()))


def check_batch(path, tasks, index, allowed):
    batch = task_map(path)
    for tid, task in batch.items():
        require(task == tasks.get(tid), f"{path}: {tid} differs from frozen task")
        require(index[tid]["split"] in allowed, f"{path}: {tid} is outside {allowed}")
    return batch


def pilot(tasks, index, active):
    candidates = check_batch(PILOT / "candidates.jsonl", tasks, index, {"sft_8k", "reserve_pool"})
    planned = check_batch(PILOT / "pilot16.jsonl", tasks, index, {"sft_8k", "reserve_pool"})
    require(planned.keys() <= candidates.keys(), "Pilot tasks outside candidate file")
    require(not active.keys() & candidates.keys(), "Pilot overlaps Motion200")
    sources = {s for task in active.values() for s in task["meta"]["source_ids"]}
    prompts = {canonical(t["prompt"]) for t in active.values()}
    for tid, task in candidates.items():
        refs = set(task["meta"]["source_ids"])
        text = canonical(task["prompt"])
        require(refs and not refs & sources and text not in prompts, f"{tid}: pilot source conflict")
        sources.update(refs)
        prompts.add(text)
    started = [r["task"] for r in records(PILOT / "teacher_usage.jsonl")]
    complete = {p.parent.name: read(p) for p in (PILOT / "videos").glob("*/run_summary.json")}
    require(complete.keys() <= set(started) <= planned.keys(), "Pilot ledger mismatch")
    return dict(
        candidates=len(candidates),
        planned=len(planned),
        started=len(set(started)),
        finished=len(complete),
        accepted=sum(r["accepted"] for r in complete.values()),
        interrupted=sorted(set(started) - complete.keys()),
        untouched=sorted(planned.keys() - set(started)),
        calls=len(started),
        categories=dict(sorted(Counter(t["meta"]["video_type"] for t in candidates.values()).items())),
    )


def inspect_catalog():
    tasks, index, result = audit_pool()
    result["derived_views"] = audit_views(tasks, index)
    batch = check_batch(SHORT / "tasks_200.jsonl", tasks, index, {"sft_8k"})
    old = check_batch(ARCHIVE / "tasks_200.jsonl", tasks, index, {"sft_8k"})
    require(batch == old, "The teachers did not use the same tasks")
    matched = check_batch(SHORT / "eval_tasks.jsonl", tasks, index, {"benchmark_400"})
    previous = check_batch(SHORT / "retrain_v2/eval_tasks.jsonl", tasks, index, {"benchmark_400"})
    require(matched.keys() <= previous.keys(), "Unexpected paired evaluation tasks")
    appearances = used_holdouts(tasks, index)
    result["evaluation"] = dict(
        paired_tasks=sorted(matched),
        historical_manifest=sorted(previous),
        recorded_exposure=appearances,
        exposed_splits=dict(Counter(index[k]["split"] for k in appearances)),
        reserve_from_final_test=sorted(
            previous.keys() | appearances.keys() | set(result["benchmark_disputed"])
        ),
    )
    result["pilot"] = pilot(tasks, index, batch)
    shared = result["media"]["shared_image_groups"]
    result["batch"] = dict(
        tasks=len(batch),
        modes=dict(Counter(t["mode"] for t in batch.values())),
        shared_assets=sorted({i for group in shared for i in group if i in batch}),
        shared_asset_groups=[ids for ids in shared if batch.keys() & set(ids)],
    )
    return result


def main():
    result = inspect_catalog()
    save_json(REPORTS / "catalog.json", result)
    print(
        "Indexed",
        result["tasks"],
        "tasks, derived rows",
        result["derived_views"]["rows"],
        "exposed",
        result["evaluation"]["exposed_splits"],
        "pilot calls",
        result["pilot"]["calls"],
    )


if __name__ == "__main__":
    main()
