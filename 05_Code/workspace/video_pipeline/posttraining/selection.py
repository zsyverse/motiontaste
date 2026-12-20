"""Verified read-only views. Validate the whole index before yielding the first row."""

from .audit import AUDIT_FILES, packed_rows, sources
from .catalog import DATASET, task_map
from .files import REPORTS, RUN, SHORT, read, records, require, sha, unique
from .packing import check_target
from .policy import GROUPS, assign, totals


def verify_manifest():
    manifest = read(REPORTS / "audit_files.json")
    require(manifest.keys() == set(AUDIT_FILES), "Incomplete report manifest")
    for name, digest in manifest.items():
        require(sha(REPORTS / name) == digest, f"{name} changed. Run audit again.")
    catalog = read(REPORTS / "catalog.json")
    require(sha(DATASET / "split_index.tsv") == catalog["index_sha256"], "Global split index changed")
    return catalog


def verify_groups(mask, entries, row_count):
    groups = mask["groups"]
    require(mask["line_base"] == 1 and groups.keys() == set(GROUPS), "Invalid mask groups")
    flattened = [line for lines in groups.values() for line in lines]
    require(
        all(type(i) is int for i in flattened) and sorted(flattened) == list(range(1, row_count + 1)),
        "Mask must partition the original training rows",
    )
    index = unique(entries, lambda x: x["line"], "training line")
    require(index.keys() == set(flattened), "Inspection index incomplete")
    for group, lines in groups.items():
        for n in lines:
            require(index[n]["policy"] == group, f"Mask disagrees at line {n}")
    return index


def checked_rows():
    """Return (review index, raw row) in original order. Never rewrite the teacher target."""
    catalog = verify_manifest()
    mask = read(REPORTS / "mask.json")
    summary = read(REPORTS / "summary.json")
    docs = read(REPORTS / "inspection.json")
    stats = read(RUN / "data/stats.json")
    split = read(RUN / "data/split.json")
    for part in ("train", "val"):
        path = RUN / f"data/agent_{part}.jsonl"
        require(
            sha(path)
            == stats[f"agent_{part}"]["sha256"]
            == mask[part + "_sha256"]
            == summary["source_sha256"][part],
            f"{part} changed",
        )
    raw = list(records(RUN / "data/agent_train.jsonl"))
    entries = packed_rows(docs, "train")
    index = verify_groups(mask, entries, len(raw))
    tasks = task_map(SHORT / "tasks_200.jsonl")
    holdout = set(read(RUN / "holdout.json"))
    held_sources = sources(tasks, holdout)
    assets = set(catalog["batch"]["shared_assets"])
    require(not set(split["train"]) & holdout and set(split["val"]) <= holdout, "Split leakage")
    require({r["task"] for r in raw} == set(split["train"]), "Train membership changed")
    require(holdout == {c["task"] for c in docs if c["holdout"]}, "Holdout changed")
    for n, row in enumerate(raw, 1):
        entry = index[n]
        tid = row["task"]
        require(tid not in holdout and entry["source_split"] == "train", f"Holdout at {n}")
        require(
            all(
                row[field] == entry[field]
                for field in ("task", "step", "stage", "kind", "target_tokens")
            )
            and row["reasoning_tokens"] == entry["thought"]
            and row["n"] == entry["length"],
            f"Target and index disagree at {n}",
        )
        check_target(row)
        shared = set(tasks[tid]["meta"]["source_ids"]) & held_sources
        expected = assign(
            "train", "", bool(shared), entry["verdict"], entry["thought"], shared_asset=tid in assets
        )
        require(entry["policy"] == expected, f"Policy mismatch at {n}")
    for group in GROUPS:
        require(
            totals([x for x in entries if x["policy"] == group]) == summary["policy"][group],
            f"Incorrect {group} totals",
        )
    return list(zip(entries, raw, strict=True))


def selected_rows(*, include_long=False, include_shared_assets=False):
    """Read original Agent snapshots. Flags are for sensitivity analyses only."""
    allowed = {"core"}
    if include_long:
        allowed.add("long")
    if include_shared_assets:
        allowed.add("asset")
    for entry, row in checked_rows():
        if entry["policy"] in allowed:
            yield row
