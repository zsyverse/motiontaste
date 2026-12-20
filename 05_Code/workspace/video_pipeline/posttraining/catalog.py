"""Cross-check the frozen pool independently of its original split builder."""

import csv
import re
import unicodedata
from collections import Counter, defaultdict

from .files import DATASET, ROOT, local, records, require, sha, unique

SPLITS = {
    "sft_8k": "train/sft_8k/sft_8k_all.jsonl",
    "planner_rl_2k": "train/planner_rl_2k/planner_rl_2k.jsonl",
    "coder_rl_2k": "train/coder_rl_2k/coder_rl_2k_all.jsonl",
    "reserve_pool": "train/reserve_pool/reserve_pool_all.jsonl",
    "val_holdout_500": "val/val_holdout_500_all.jsonl",
    "benchmark_400": "benchmark/benchmark_400_all.jsonl",
    "heldout_related": "benchmark/heldout_related.jsonl",
}
PROTECTED = {"benchmark_400", "val_holdout_500", "heldout_related"}


def canonical(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def tsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return unique(csv.DictReader(stream, delimiter="\t"), lambda t: t["task_id"], path)


def task_map(path):
    return unique(records(path), lambda t: t["task_id"], path)


def input_key(t):
    """Video prompts often share a template. Include the actual visual input."""
    return (
        canonical(t["prompt"]),
        t.get("reference_video"),
        tuple(a["file"] for a in t.get("assets", [])),
    )


def source_components(tasks):
    """Transitive source, linked task, reference and candidate identity."""
    parent = {key: key for key in tasks}
    owners = {}

    def find(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for tid, task in tasks.items():
        meta = task["meta"]
        keys = [("source", str(s)) for s in meta.get("source_ids", [])]
        for field, value in (
            ("video", task.get("reference_video")),
            ("candidate", meta.get("cand_id")),
        ):
            if value:
                keys.append((field, value))
        linked = meta.get("linked_pool_task_id")
        if linked in tasks:
            parent[find(tid)] = find(linked)
        for key in keys:
            parent[find(tid)] = find(owners.setdefault(key, tid))
    groups = defaultdict(list)
    for tid in tasks:
        groups[find(tid)].append(tid)
    return list(groups.values())


def input_audit(tasks, split):
    from PIL import Image

    names = defaultdict(set)
    references = defaultdict(set)
    for tid, task in tasks.items():
        for entry in task.get("assets", []):
            names[entry["file"]].add((tid, entry["width"], entry["height"]))
        if task.get("reference_video"):
            references[task["reference_video"]].add(tid)

    sizes = {}
    missing = {}
    mismatched = set()
    assets = defaultdict(set)
    for name, uses in sorted(names.items()):
        file = local(ROOT / "seed_sources/prompt_pool", name)
        try:
            with Image.open(file) as im:
                size = im.size
                im.verify()
        except (OSError, ValueError, SyntaxError):
            missing[name] = sorted(i for i, _, _ in uses)
            continue
        sizes[name] = size
        digest = sha(file)
        for tid, w, h in uses:
            if size != (w, h):
                mismatched.add(tid)
            assets[digest].add(tid)
    bad_refs = {}
    for name, ids in sorted(references.items()):
        path = local(ROOT, name)
        if not path.is_file() or not path.stat().st_size:
            bad_refs[name] = sorted(ids)
    shared = [sorted(ids) for ids in assets.values() if crosses_split(ids, split)]
    return dict(
        image_files=len(names),
        verified_images=len(sizes),
        image_hashes=len(assets),
        invalid_images=missing,
        wrong_size_tasks=sorted(mismatched),
        shared_image_groups=shared,
        reference_paths=len(references),
        missing_references=bad_refs,
    )


def crosses_split(ids, split):
    sides = {split[i] for i in ids}
    return bool(sides & PROTECTED and sides - PROTECTED)


def audit_pool():
    index = tsv(DATASET / "split_index.tsv")
    split = {tid: row["split"] for tid, row in index.items()}
    require(set(split.values()) == SPLITS.keys(), "Unexpected split in the frozen index")
    tasks = {}
    inputs = defaultdict(list)
    issues = defaultdict(list)
    for group, file in SPLITS.items():
        primary = task_map(DATASET / file)
        require(
            primary.keys() == {i for i, s in split.items() if s == group}, f"{file}: index mismatch"
        )
        for tid, task in primary.items():
            canvas, meta = task["canvas"], task["meta"]
            mode = task["mode"]
            require(
                all(canvas[k] > 0 for k in ("width", "height", "fps", "durationInFrames")),
                f"{tid}: invalid canvas",
            )
            require(task["prompt"].strip() and task["task_id"] == tid, f"{tid}: empty prompt")
            if mode != index[tid]["mode"] or str(meta["video_type"]) != index[tid]["video_type"]:
                issues["index_metadata"].append(tid)
            if not meta.get("checks") or not all(
                isinstance(s, str) and s.strip() for s in meta["checks"]
            ):
                issues["checks"].append(tid)
            if (mode == "I2V") != bool(task.get("assets")) or (mode == "V2C") != bool(
                task.get("reference_video")
            ):
                issues["modality"].append(tid)
            inputs[input_key(task)].append(tid)
        tasks.update(primary)
    groups = source_components(tasks)
    duplicates = [items for items in inputs.values() if len(items) > 1]
    conflicts = [items for items in groups if crosses_split(items, split)]
    test = tsv(DATASET / "benchmark/benchmark_index.tsv")
    require(
        test.keys() == {i for i, s in split.items() if s == "benchmark_400"}, "Benchmark index mismatch"
    )
    for tid, item in test.items():
        if len(tasks[tid]["meta"]["checks"]) != int(item["n_checks"]):
            issues["benchmark_check_count"].append(tid)
    result = dict(
        index_sha256=sha(DATASET / "split_index.tsv"),
        tasks=len(tasks),
        splits=dict(Counter(split.values())),
        modes=dict(Counter(t["mode"] for t in tasks.values())),
        source_groups=len(groups),
        source_conflicts=conflicts,
        repeated_inputs=duplicates,
        repeated_across_splits=[x for x in duplicates if crosses_split(x, split)],
        benchmark_checks=sum(len(tasks[i]["meta"]["checks"]) for i in test),
        benchmark_disputed=(DATASET / "benchmark/not_accepted.txt").read_text().split(),
        issues=dict(issues),
        media=input_audit(tasks, split),
    )
    return tasks, index, result


def audit_views(tasks, index):
    """Check every derived JSONL as a view, without adding it to the denominator."""
    bench = tsv(DATASET / "benchmark/benchmark_index.tsv")
    premium = tsv(DATASET / "train/premium/premium_index.tsv")
    for tid, item in premium.items():
        require(
            index[tid]["split"] == item["from_split"] in ("sft_8k", "reserve_pool"),
            f"{tid}: premium subset outside its allowed sources",
        )
    expected = defaultdict(set)
    paths = set(DATASET.rglob("*.jsonl"))
    for tid, row in index.items():
        group = row["split"]
        parent = (DATASET / SPLITS[group]).parent
        mode = row["mode"]
        if group == "benchmark_400":
            expected[parent / f"benchmark_400_{bench[tid]['subset']}.jsonl"].add(tid)
            if bench[tid]["lite"] == "1":
                expected[parent / "benchmark_lite_100.jsonl"].add(tid)
        if tid in premium:
            expected[DATASET / "train/premium/premium_10000.jsonl"].add(tid)
        if group in PROTECTED - {"val_holdout_500"}:
            continue
        if group != "planner_rl_2k":
            suffix = "v2c" if mode == "V2C" else "t2v_i2v"
            expected[parent / f"{group}_{suffix}.jsonl"].add(tid)
        expected[(parent / "by_video_type", int(row["video_type"]))].add(tid)
        if group == "sft_8k":
            expected[parent / "by_benchmark_style" / (row["benchmark_style"] + ".jsonl")].add(tid)
            expected[(parent / "by_modality", {"T2V": 1, "I2V": 2, "V2C": 3}[mode])].add(tid)
            if mode != "V2C" and tasks[tid]["meta"].get("target_style_family"):
                expected[(parent / "by_style_family", int(row["style_family"]))].add(tid)
    views = paths - {DATASET / file for file in SPLITS.values()}
    issues = {}
    seen = set()
    n = 0
    for path in sorted(views):
        key = path
        if path.parent.name in {"by_video_type", "by_style_family", "by_modality"}:
            key = (path.parent, int(path.name[:2]))
        require(key not in seen, f"Duplicate derived group {key}")
        seen.add(key)
        actual = task_map(path)
        n += len(actual)
        missing = expected[key] - actual.keys()
        extra = actual.keys() - expected[key]
        changed = {k for k in actual if actual[k] != tasks.get(k)}
        if missing or extra or changed:
            issues[str(path.relative_to(DATASET))] = dict(
                missing=sorted(missing), extra=sorted(extra), changed=sorted(changed)
            )
    absent = [str(k) for k in expected if k not in seen]
    require(not absent, f"Missing views: {absent[:3]}")
    return dict(files=len(views), rows=n, premium=len(premium), discrepancies=issues)
