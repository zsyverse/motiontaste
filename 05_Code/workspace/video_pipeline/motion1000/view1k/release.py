"""Build an immutable Qwen pack from a verified snapshot, then bind real processor lengths."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from harness import replay
from posttraining.files import require

from .audit import check_video
from .generate import atomic, queue
from .pack import LIMIT, convert, read, rows, sha, supervises_scene
from .status import percentiles


def write_line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def order(tid):
    return hashlib.sha256(("view1k-20261220:" + tid).encode()).digest()


def select(data, total):
    group, seen, sources, texts = [], set(), set(), set()
    for task in queue(data / "queue"):
        tid = task["task_id"]
        path = data / "cards" / f"{tid}.json"
        if not path.is_file():
            continue
        card = read(path)
        if not card["eligible"]:
            continue
        require(
            tid == card["task"] and card["accepted"] and not card["exclusions"], "Bad eligibility card"
        )
        ids = set(task["meta"]["source_ids"])
        text = re.sub(r"[^a-z0-9\u3400-\u9fff]", "", task["prompt"].casefold())
        digest = card["mp4_sha256"]
        require(
            text and text not in texts and ids and not sources & ids and digest not in seen,
            f"Duplicate prompt, source or video in {tid}",
        )
        texts.add(text)
        sources.update(ids)
        seen.add(digest)
        group.append((task, card))
        if len(group) == total:
            break
    require(len(group) == total, f"Need {total} distinct eligible tasks, found {len(group)}")
    return group


def partition(ids, val_count, warmup, artifacts, *, fixed=None):
    """Keep diagnostic examples on the training side of the final split."""
    counts = Counter(item for tid in ids for item in set(artifacts[tid]))
    candidates = [
        tid for tid in ids if tid not in warmup and all(counts[i] == 1 for i in artifacts[tid])
    ]
    require(len(candidates) >= val_count, "Not enough independent validation tasks")
    val = set(fixed) if fixed is not None else set(sorted(candidates, key=order)[:val_count])
    require(len(val) == val_count and val <= set(candidates), "Non-independent validation selection")
    train = set(ids) - val
    require(not train & val and val.isdisjoint(warmup), "Validation contamination")
    return {
        "max_len": LIMIT,
        "train": [x for x in ids if x in train],
        "val": [x for x in ids if x in val],
    }


def assemble(data, out, *, trial, audit, warmup):
    """Split whole source groups before assigning decisions. Never truncate any target."""
    size, dev = (32, 8) if trial else (1500, 50)
    selected = select(data, size)
    ids = [task["task_id"] for task, _ in selected]
    reports = {r["task"]: r for r in rows(audit)} if audit else {}
    if not trial:
        require(
            set(ids) == set(reports) and all(x["decoded_again"] for x in reports.values()),
            "The release needs a matching full-decode audit",
        )
    out.mkdir(parents=True, exist_ok=False)
    images = out / "pack/images"
    images.mkdir(parents=True)
    folder = out / "data"
    folder.mkdir()
    skipped, artifacts, meta = [], defaultdict(set), {}
    with (out / "candidates.jsonl").open("x") as dest, (folder / "tasks.jsonl").open("x") as prompts:
        for task, card in selected:
            tid = task["task_id"]
            d = data / "videos" / tid
            report = reports.get(tid) or check_video(d, task, card, decode=True)
            require(report["mp4_sha256"] == card["mp4_sha256"], "Wrong video digest")
            meta[tid] = report
            write_line(prompts, task)
            artifacts[tid].add(sha(d / "src/Segment_1.tsx"))
            steps = list(convert(d, images, skipped))
            require(
                any(map(supervises_scene, steps)),
                f"No positive CoT code decision in {tid}",
            )
            for row in steps:
                artifacts[tid].update(sha(images / name) for name in row["images"])
                write_line(dest, row)
            if len(meta) % 100 == 0:
                print("converted", len(meta), flush=True)
    excluded = set(ids[:5])
    fixed = None
    if not trial:
        sequence = [c["task"] for _, c in sorted(selected, key=lambda p: (p[1]["time"], p[1]["task"]))]
        trained = sequence[:500]
        fixed = sequence[500:550]
        excluded.update(trained)
        atomic(
            folder / "chronology.json",
            {"trained_500": trained, "validation_50": fixed, "later_950": sequence[550:]},
        )
    if warmup:
        prior = read(warmup)
        excluded.update(prior["train"] + prior["val"])
    require(excluded <= set(ids), "Unknown warmup IDs")
    split = partition(ids, dev, excluded, artifacts, fixed=fixed)
    atomic(folder / "split.json", split)
    atomic(folder / "images.json", {p.name: sha(p) for p in sorted(images.glob("*.jpg"))})
    atomic(folder / "skipped.json", skipped)
    atomic(folder / "eligibility.json", meta)
    atomic(
        folder / "pack.json",
        {
            "trial": trial,
            "size": size,
            "val_count": dev,
            "source": "four-tool",
            "candidate_sha256": sha(out / "candidates.jsonl"),
            "excluded_from_validation": sorted(excluded),
        },
    )
    print("ready for processor", len(ids), len(split["val"]), len(skipped), flush=True)


def finalize(out, processor_report):
    folder = out / "data"
    split = read(folder / "split.json")
    setup = read(folder / "pack.json")
    evidence = read(folder / "eligibility.json")
    cpu = read(processor_report)
    source = out / "candidates.jsonl"
    require(
        sha(source) == setup["candidate_sha256"] == cpu["summary"]["sha256"], "Processor input changed"
    )
    require(not (folder / "stats.json").exists(), "Pack already finalized")
    parts = {t: k for k in ("train", "val") for t in split[k]}
    require(len(parts) == setup["size"] == len(evidence) and set(parts) == set(evidence), "Split drift")
    for name, digest in read(folder / "images.json").items():
        require(sha(out / "pack/images" / name) == digest, "Image hash mismatch")
    stats = {}
    views = defaultdict(list)
    report = {}
    seen = set()
    for part in ("train", "val"):
        key = "agent_" + part
        path = folder / (key + ".jsonl")
        stages, kinds = Counter(), Counter()
        lengths, cot, labels, images, tasks = [], [], [], [], set()
        by_stage = defaultdict(list)
        with path.open("w") as destination:
            for row, check in zip(rows(source), cpu["checks"], strict=True):
                tid, step = row["task"], row["step"]
                if parts[tid] != part:
                    continue
                require((tid, step) not in seen, "Duplicate supervision")
                seen.add((tid, step))
                tasks.add(tid)
                require(
                    (
                        check["task"],
                        check["step"],
                        check["kind"],
                        check["stage"],
                        check["cot"],
                        check["targets"],
                    )
                    == (tid, step, row["kind"], row["stage"], row["cot_count"], row["target_tokens"]),
                    "Processor differs from teacher",
                )
                require(
                    0 < check["length"] <= LIMIT and check["images"] == len(row["images"]),
                    "Invalid length or image layout",
                )
                row["estimated_tokens"], row["n"] = row["n"], check["length"]
                row["vision_tokens"] = check["vision_tokens"]
                write_line(destination, row)
                kinds[row["kind"]] += 1
                stages[row["stage"]] += 1
                by_stage[row["stage"]].append(row["reasoning_tokens"])
                lengths.append(row["n"])
                cot.append(check["cot"])
                labels.append(row["target_tokens"])
                images.extend(row["images"])
                if part == "train":
                    decision = evidence[tid]["decisions"][step - 1]
                    ref = {"line": len(lengths), "task": tid, "step": step}
                    views["agent"].append(ref)
                    if (
                        step == 1
                        and not decision["history"]
                        and row["stage"] in ("plan_only", "plan_with_code")
                    ):
                        views["single_turn"].append(ref)
                    if (
                        decision["previous"] in ("failed", "reject")
                        and decision["feedback_visible"]
                        and decision["verdict"] == "accept"
                    ):
                        views["teacher_repair"].append(ref)
                    if row["reasoning_tokens"] <= 2048:
                        views["cot_at_most_2048"].append(ref)
        require(tasks == set(split[part]), "Every video must have a trainable row")
        serialized = replay.check_training(path)
        require(
            replay.matches_mode(serialized, "on") and serialized["rows"] == len(lengths),
            "Bad serialized tool or thinking target",
        )
        stats[key] = {
            "rows": len(lengths),
            "tasks": len(tasks),
            "kinds": dict(kinds),
            "peak": max(lengths),
            "sha256": sha(path),
            "target_tokens": sum(labels),
            "reasoning_tokens": sum(cot),
            "image_references": len(images),
            "unique_images": len(set(images)),
            "stages": dict(stages),
        }
        report[key] = {
            "tokens": percentiles(lengths),
            "cot_labels": percentiles(cot),
            "reasoning_by_stage": {s: percentiles(v) for s, v in by_stage.items()},
        }
    require(sum(g["rows"] for g in stats.values()) == cpu["summary"]["rows"], "Lost a row")
    require(sum(g["target_tokens"] for g in stats.values()) == cpu["summary"]["targets"], "Lost labels")
    atomic(folder / "reasoning.json", report)
    atomic(folder / "curriculum.json", dict(views))
    atomic(folder / "stats.json", stats)
    print(json.dumps(stats), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--warmup", type=Path)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument(
        "--finalize", type=Path, help="Bind an exact AutoProcessor report for candidates.jsonl"
    )
    opts = ap.parse_args()
    if opts.finalize:
        finalize(opts.output, opts.finalize)
    else:
        if not opts.data:
            ap.error("Pass a data directory")
        assemble(opts.data, opts.output, trial=opts.trial, audit=opts.audit, warmup=opts.warmup)


if __name__ == "__main__":
    main()
