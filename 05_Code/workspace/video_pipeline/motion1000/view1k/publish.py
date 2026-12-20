"""Publish complete video records in chronological order, separate from SFT tensors."""

import argparse
import json
import re
import shutil
from pathlib import Path

from posttraining.files import require

from .episodes import chronological
from .generate import atomic
from .pack import read, rows, sha
from .release import write_line
from .verify_trajectories import verify


def verified_shards(shards, limit):
    expected = 1
    for folder in sorted(shards.glob("full-????-????")):
        if expected > limit:
            break
        if not folder.is_dir():
            continue
        manifest = read(folder / "manifest.json")
        proof = read(folder / "verified.json")
        require(manifest["first"] == expected and manifest["last"] <= limit, "Shard order mismatch")
        require(
            manifest["episodes_sha256"] == proof["summary"]["sha256"] == sha(folder / "episodes.jsonl")
            and manifest["audit_sha256"] == sha(folder / "audit.jsonl"),
            "Changed verified files",
        )
        for item, check, audit, tid in zip(
            rows(folder / "episodes.jsonl"),
            proof["checks"],
            rows(folder / "audit.jsonl"),
            manifest["tasks"],
            strict=True,
        ):
            require(
                item["task"] == check["task"] == audit["task"] == tid and audit["decoded_again"],
                "Changed task",
            )
            yield item, check, audit
            expected += 1
        require(expected == manifest["last"] + 1, "Wrong shard size")
    require(expected == limit + 1, "Not enough verified trajectories")


def copy_tree(source, target):
    """Keep the original files, without locks, scratch files, or derived step pairs."""
    top = {
        "task.json",
        "video_plan.json",
        "video_plan.normalized.json",
        "package.json",
        "contract.json",
        "run_summary.json",
    }
    traces = {"agent.json", "teacher.json", "calls.jsonl", "context.json", "turns.json"}
    for p in source.rglob("*"):
        require(not p.is_symlink(), "Unexpected symlink")
        parts = p.relative_to(source).parts
        if p.is_dir():
            continue
        wanted = (
            len(parts) == 1
            and p.name in top
            or parts[0] in ("src", "public", "out")
            or (parts[0] == "trace" and (parts[1] in traces | {"snaps", "decisions"}))
        )
        if not wanted:
            continue
        dest = target.joinpath(*parts)
        dest.parent.mkdir(exist_ok=True, parents=True)
        if p.suffix in {".json", ".jsonl"}:
            blob = p.read_bytes()
            require(
                not re.search(
                    rb'(?i)"(?:api_key|authorization)"\s*:\s*"[^"]+"|\bsk-[a-z0-9]{24,}\b', blob
                ),
                "Credential-like string in exported data",
            )
        shutil.copyfile(p, dest)


def build_record(task, folder, episode, check, audit, ordinal):
    tid = task["task_id"]
    raw = read(folder / "trace/agent.json")
    images = 0
    for msg in raw["messages"]:
        if isinstance(msg.get("content"), list):
            for item in msg["content"]:
                if item["type"] == "image":
                    item["file"] = f"videos/{tid}/trace/" + item["file"]
                    images += 1
    require(images == check["images"] and check["turns"] == audit["steps"], "Image/step count changed")
    return {
        "ordinal": ordinal,
        "task_id": tid,
        "task": task,
        "tools": raw["tools"],
        "messages": raw["messages"],
        "steps": episode["turns"],
        "video": f"videos/{tid}/out/final.mp4",
        "video_sha256": episode["mp4_sha256"],
        "directory": f"videos/{tid}",
        "qwen_tokens": check["length"],
        "cot_labels": check["cot"],
        "target_labels": check["targets"],
        "verified_frames": audit["frames"],
    }


def publish(data, shards, destination, count):
    selected = chronological(data)[:count]
    require(len(selected) == count, "Missing videos")
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (destination / "trajectories.jsonl").open("x") as output:
        for i, ((task, card), (item, enc, report)) in enumerate(
            zip(selected, verified_shards(shards, count), strict=True), 1
        ):
            tid = task["task_id"]
            require(
                tid == item["task"] and card["mp4_sha256"] == item["mp4_sha256"], "Changed task order"
            )
            d = destination / "videos" / tid
            copy_tree(data / "videos" / tid, d)
            write_line(output, build_record(task, d, item, enc, report, i))
            if i % 50 == 0:
                print("published", i, flush=True)
    result = verify(destination, count)
    atomic(destination / "verified.json", result)
    shutil.copyfile(
        Path(__file__).with_name("verify_trajectories.py"), destination / "verify_trajectories.py"
    )
    shutil.copyfile(Path(__file__).with_name("TRAJECTORIES.md"), destination / "README.md")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("shards", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--count", type=int, default=1500)
    opts = p.parse_args()
    publish(opts.data, opts.shards, opts.destination, opts.count)
