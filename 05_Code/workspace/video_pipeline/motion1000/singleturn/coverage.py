"""Explain the gap from prompt inventory to labelled videos without double-counting stages."""

import argparse
import json
import os
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from posttraining.files import require

from ..choose import D, canon, lookup
from ..view1k.pack import read, rows, sha
from .build import dump
from .expansion import classify, parents
from .inspection import reviewed


def inventory(folder, release):
    pool = D / "train/sft_8k/sft_8k_all.jsonl"
    summary = read(release / "summary.json")
    require(
        sha(pool) == summary["source"]
        and sha(release / "subjects.jsonl") == summary["files"]["subjects.jsonl"],
        "Source or release mismatch",
    )
    tasks = {x["task_id"]: x for x in rows(pool)}
    require(len(tasks) == 8000, "Wrong original SFT population")
    split = lookup("split_index.tsv", "split")
    included = {x["task"]: x for x in rows(release / "subjects.jsonl")}
    rejected = {x["task"]: x["reason"] for x in rows(release / "excluded.jsonl")}
    assigned = {}
    producers = {}
    used_refs = set()
    used_text = set()
    ids, refs, texts = parents(folder)
    for p in sorted([folder / "billing/js2.json", *folder.glob("billing/agent-*.json")]):
        record = read(p)
        for tid in record["attempted"]:
            require(tid in tasks and tid not in assigned, "Overlapping agent calls")
            assigned[tid] = record["cards"].get(tid)
            producers[tid] = p.stem
            used_refs.update(tasks[tid]["meta"]["source_ids"])
            used_text.add(canon(tasks[tid]["prompt"]))
    full = Counter()
    origin = defaultdict(Counter)
    matrix = defaultdict(Counter)
    for tid, r in included.items():
        partition = split[tid]
        require(
            (tid in tasks) == (partition == "sft_8k") and partition in {"sft_8k", "reserve_pool"},
            "Wrong task source",
        )
        if tid in tasks:
            require(
                tasks[tid]["prompt"] == r["brief"]
                and tasks[tid]["meta"]["source_ids"] == r["source_ids"],
                "Brief changed",
            )
        if r["batch"] != "base1500":
            require(
                assigned[tid] is True and r["batch"] == producers[tid] and r["split"] == "train",
                "Unbound training task",
            )
        else:
            require(tid not in assigned, "Paid for an existing video")
        full[r["split"]] += 1
        origin[r["split"]][partition] += 1
        matrix[partition][r["batch"]] += 1
    require(
        {key for key, v in assigned.items() if v}
        == set(rejected) | {tid for tid, v in included.items() if v["batch"] != "base1500"},
        "Not every producer result is accounted for",
    )
    status = Counter()
    breakdown = defaultdict(Counter)
    records = []
    for tid, t in tasks.items():
        reason = None
        split_ref = ""
        if tid in included:
            reason = included[tid]["split"]
            split_ref = included[tid]["batch"]
        elif tid in rejected:
            reason = rejected[tid]
            split_ref = producers[tid]
        elif tid in assigned:
            reason = "unfinished" if assigned[tid] is None else "failed_qualification"
            split_ref = producers[tid]
        else:
            reason = classify(t)
            if reason == "media":
                reason = t["mode"] if t["mode"] != "T2V" else "external_asset"
            if reason is None:
                source = set(t["meta"]["source_ids"])
                key = canon(t["prompt"])
                if tid in ids or source & refs or key in texts:
                    reason = "reserved_or_prior_source"
                elif source & used_refs or key in used_text:
                    reason = "overlapping_source"
                else:
                    reason = "not_submitted"
        status[reason] += 1
        breakdown[t["mode"]][reason] += 1
        records.append({"task": tid, "mode": t["mode"], "status": reason, "producer": split_ref})
    require(
        sum(status.values()) == 8000
        and status["train"] == origin["train"]["sft_8k"]
        and status["validation"] == origin["validation"]["sft_8k"],
        "SFT counts inconsistent",
    )
    return {
        "origin": origin,
        "by_inventory": matrix,
        "sft_status": status,
        "mode_status": breakdown,
        "all_subjects": full,
        "sources": len(tasks),
        "producer_attempts": len(assigned),
    }, records


def supplements(root, release=None):
    reviews = reviewed(root)
    db = sqlite3.connect((root / "receipts.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        paid = {
            uid: (q, c, ph)
            for uid, q, c, ph in db.execute(
                "select uid,queue,cost,prompt from calls where ended is not null"
            )
        }
        require(
            len(paid) == db.execute("select count(*) from calls").fetchone()[0],
            "Local queue not closed",
        )
    finally:
        db.close()
    eligible = {}
    stages = defaultdict(Counter)
    parts = {}
    rejections = defaultdict(Counter)
    seen = set()
    for path in sorted((root / "metadata").glob("*.json")):
        data = read(path)
        if "records" not in data:
            continue
        name = path.stem
        mode = data["stage"]
        require(
            mode in {"direct", "scene", "plan"} and data["processed"] == len(data["records"]),
            "Unexpected teacher stage",
        )
        trials = []
        for item in data["records"]:
            uid = item["id"]
            require(
                uid in paid
                and paid.pop(uid) == (data["queue"], item["cost"], item["payload"])
                and item["mode"] == mode,
                "Duplicate or mismatched teacher bill",
            )
            if item["reason"]:
                rejections[mode][item["reason"]] += 1
            else:
                trials.append(item)
        require(len(trials) == data["candidates"], "Unexplained filter")
        counts = Counter(
            calls=data["processed"],
            candidates=len(trials),
            micro_cny=sum(r["cost"] for r in data["records"]),
        )
        if trials:
            scores = root / "results" / name / "summary.json"
            result = read(scores)
            check = read(root / "checked" / path.name)
            require(
                check["source"]
                == sha(root / "attempts" / path.name)
                == data["sha256"]
                == result["source"]
                and check["evidence"] == sha(scores)
                and len(trials) == result["attempts"] == len(result["scores"]),
                "Inconsistent rendering",
            )
            frames = None
            if mode != "plan":
                proof = read(root / "verification" / path.name)
                require(
                    proof["sha256"] == check["evidence"]
                    and proof["input"] == check["source"]
                    and proof["accepted"] == result["accepted"],
                    "Missing independent decode",
                )
                frames = proof["decoded"]
            for trial, score in zip(trials, result["scores"], strict=True):
                tid = trial["task"]
                require(
                    tid == score["task"] and (frames is None or bool(frames[tid]) == score["accepted"]),
                    "Different score",
                )
                if not score["accepted"]:
                    rejections[mode]["render_" + score["verdict"]] += 1
                    continue
                counts["technical"] += 1
                if (name, tid) in reviews:
                    seen.add((name, tid))
                    if reviews[name, tid]["result"] == "remove":
                        counts["curated_out"] += 1
                        continue
                if frames is not None:
                    counts["frames"] += frames[tid]
                require((tid, mode) not in eligible, "Duplicate approved supplement")
                eligible[tid, mode] = (name, trial["answer_sha256"])
                counts["retained"] += 1
            require(
                counts["technical"] == result["accepted"] == len(check["files"]), "Acceptance mismatch"
            )
        stages[mode].update(counts)
        parts[name] = {"stage": mode, "queue": data["queue"], **counts}
    require(not paid and seen == reviews.keys(), "Missing receipt or unattached review")
    if release:
        observed = {}
        for row in rows(release / "single/train.jsonl"):
            if row.get("teacher"):
                observed[row["source"], row["mode"]] = (row["teacher"]["check"], row["answer_sha256"])
        require(observed == eligible, "Release dropped or invented a supplement")
    return {
        "stages": stages,
        "rejected": rejections,
        "parts": parts,
        "visual": Counter(x["result"] for x in reviews.values()),
    }


def main(root, release):
    data = supplements(root, release)
    print("Single", json.dumps(data["stages"]), dict(data["visual"]))
    if not release:
        return
    facts, all_rows = inventory(root, release)
    work = root / "quality"
    work.mkdir(exist_ok=True)
    p = work / "inventory.jsonl"
    dump(p, "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in all_rows))
    result = {
        "release": sha(release / "verified.json"),
        "inventory_sha256": sha(p),
        "inventory": facts,
        "supplements": data,
    }
    dump(
        work / "coverage.json", json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    print("Inventory", json.dumps(facts))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("release", nargs="?", type=Path)
    args = p.parse_args()
    main(args.root, args.release)
