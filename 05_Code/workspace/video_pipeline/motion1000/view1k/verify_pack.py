"""Check the exact files that train_v3 consumes, including final processor records."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from harness import replay
from posttraining.files import require

from .pack import LIMIT, read, rows, sha


def verify(root):
    data = root / "data"
    split, counts = read(data / "split.json"), read(data / "stats.json")
    manifest = read(data / "pack.json")
    images = read(data / "images.json")
    tasks = {t["task_id"]: t for t in rows(data / "tasks.jsonl")}
    roles = split["train"] + split["val"]
    require(
        len(roles) == len(set(roles)) == len(tasks) == manifest["size"] and set(roles) == set(tasks),
        "Tasks missing or shared between partitions",
    )
    require(split["max_len"] == LIMIT and len(split["val"]) == manifest["val_count"], "Wrong split")
    require(not set(split["val"]).intersection(manifest["excluded_from_validation"]), "Diagnostic leak")
    seen_sources, seen_prompts, all_images, references = set(), set(), set(), {}
    for tid, task in tasks.items():
        source_ids = set(task["meta"]["source_ids"])
        text = re.sub(r"[^a-z0-9\u3400-\u9fff]", "", task["prompt"].casefold())
        require(
            source_ids and not seen_sources & source_ids and text not in seen_prompts,
            f"Repeated prompt or provenance for {tid}",
        )
        seen_sources.update(source_ids)
        seen_prompts.add(text)
    for name, expected in images.items():
        require(
            Path(name).name == name and expected == sha(root / "pack/images" / name),
            f"Bad image {name}",
        )
    report = {"size": len(tasks), "sources": len(seen_sources), "images": len(images), "splits": {}}
    for part in ("train", "val"):
        key = "agent_" + part
        path = data / (key + ".jsonl")
        audit = replay.check_training(path)
        require(replay.matches_mode(audit, "on"), "Invalid Qwen thinking boundaries")
        processor = read(data / f"processor_{part}.json")
        meta = processor["summary"]
        stats = counts[key]
        require(meta["sha256"] == sha(path) == stats["sha256"], "Stale processor report")
        require(
            meta["rows"] == stats["rows"] == audit["rows"]
            and meta["cot"] == stats["reasoning_tokens"]
            and meta["targets"] == stats["target_tokens"],
            "Processor statistics changed",
        )
        actual, seen = Counter(), set()
        refs = set()
        for row, check in zip(rows(path), processor["checks"], strict=True):
            require(
                row["task"] == check["task"]
                and row["step"] == check["step"]
                and row["n"] == check["length"]
                and row["kind"] == check["kind"]
                and row["vision_tokens"] == check["vision_tokens"]
                and len(row["images"]) == check["images"]
                and row["cot_count"] == check["cot"]
                and row["target_tokens"] == check["targets"],
                "Training row does not match real encoding",
            )
            require(
                row["action_verdict"] in {"partial", "view", "accept", "finish"}
                and row["verdict"] == "accept"
                and row["n"] <= LIMIT,
                "Invalid training objective",
            )
            ident = row["task"], row["step"]
            require(ident not in seen, "Duplicated decision")
            seen.add(ident)
            actual[row["task"]] += 1
            refs.update(row["images"])
        require(len(seen) == audit["rows"] and set(actual) == set(split[part]), "Task list mismatch")
        require(refs <= set(images), "Unknown images")
        all_images.update(refs)
        references[part] = {images[name] for name in refs}
        report["splits"][part] = meta
    require(not references["train"] & references["val"], "Shared training and validation image bytes")
    require(all_images == set(images), "Lost image references")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    root = parser.parse_args().pack
    result = verify(root)
    (root / "data/verified.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, ensure_ascii=False))
