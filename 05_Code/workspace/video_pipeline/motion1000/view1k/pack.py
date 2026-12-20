"""Prepare image-backed Qwen3.5-9B rows without truncation or synthesized thoughts."""

import hashlib
import json
from pathlib import Path

from PIL import Image

from harness import context, replay
from harness.results import decision_verdict

LIMIT = 49152
LONG = 10000
ALLOWED = {"partial", "accept", "finish", "view"}


def supervises_scene(row):
    """A decision can contain multiple ordered file operations under the same loss mask."""
    calls = row["kind"].split("+")
    return (
        not row.get("ignore")
        and all(k in ("write", "edit") for k in calls)
        and "src/Segment_1.tsx" in row.get("files", [])
    )


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_of(kind, files):
    if kind in ("finish", "view"):
        return kind
    if "write" not in kind:
        return "repair"
    if set(files) == {"video_plan.json"}:
        return "plan_only"
    if "video_plan.json" in files:
        return "plan_with_code"
    return "segment" if any("Segment_" in f for f in files) else "shared"


def inspect_pair(row, turn):
    if row["action_verdict"] not in ALLOWED or decision_verdict(turn["ops"]) != row["action_verdict"]:
        raise ValueError("Non-positive target or inconsistent action result")
    prompt, answer = row["prompt"], row["answer"]
    thought, sep, action = answer.partition("\n</think>\n\n")
    if not (
        row["thinking"]
        and prompt.endswith("<think>\n")
        and sep
        and thought.strip()
        and thought.strip() == (turn.get("reasoning_content") or "").strip()
        and "<tool_call>" in action
        and "</tool_call>" in action
        and answer.endswith("<|im_end|>\n")
        and '"name": "view"' in prompt.split("</tools>")[0]
    ):
        raise ValueError("Incorrect Qwen thinking prefix, tool list or recorded target")
    if any(mark in thought for mark in ("<think>", "</think>", "<|im_start|>", "<|im_end|>")):
        raise ValueError("Embedded protocol marker")
    tok = context.resources()[0]
    ids = tok.encode(answer, add_special_tokens=False).ids
    end, call, stop = (tok.token_to_id(s) for s in ("</think>", "<tool_call>", "<|im_end|>"))
    if not (
        ids.count(end) == 1
        and call in ids
        and 0 < ids.index(end) < ids.index(call) < len(ids) - 2
        and ids.count(stop) == 1
        and ids[-2] == stop
    ):
        raise ValueError("Bad tokenized loss boundary")
    files = [item["path"] for op in turn["ops"] for item in op["args"].get("items", [])]
    if row["kind"] == "view" and "path" in turn["ops"][0]["args"]:
        files.append(turn["ops"][0]["args"]["path"])
    return {
        "files": files,
        "stage": stage_of(row["kind"], files),
        "index": row["step"],
        "legacy": False,
        "target_tokens": len(ids),
        "reasoning_tokens": len(tok.encode(thought, add_special_tokens=False).ids),
        "cot_count": ids.index(end),
    }


def store_image(trace, name, dest):
    src = context.image_path(trace, name)
    target = dest / (sha(src) + ".jpg")
    if not target.exists():
        with Image.open(src) as im:
            im.thumbnail((576, 576))
            im.convert("RGB").save(target, quality=92)
    return target.name


def convert(d, dest, skipped):
    trace = d / "trace"
    path = trace / "qwen_source.jsonl"
    stats = replay.check_training(path)
    if not replay.matches_mode(stats, "on"):
        raise ValueError(f"Invalid supervision in {d.name}")
    turns = read(trace / "turns.json")
    seen = set()
    for pair in rows(path):
        step = pair["step"]
        if pair["task"] != d.name or step in seen or not 1 <= step <= len(turns):
            raise ValueError("Bad task or duplicate step")
        seen.add(step)
        extra = inspect_pair(pair, turns[step - 1])
        if extra["reasoning_tokens"] > LONG or pair["n"] > LIMIT:
            skipped.append([d.name, step, "long"])
            continue
        refs = [store_image(trace, name, dest) for name in pair["images"]]
        yield {**pair, **extra, "images": refs}


def fixtures(videos, output):
    """Small format and gradient smoke test. This path never creates a training split."""
    images = output / "pack/images"
    images.mkdir(parents=True, exist_ok=True)
    skipped = []
    all_rows = []
    for d in sorted(videos.iterdir()):
        if (d / "trace/qwen_source.jsonl").exists():
            all_rows.extend(convert(d, images, skipped))
    if not all_rows:
        raise RuntimeError("No eligible test examples")
    with (output / "examples.jsonl").open("w") as file:
        for row in all_rows:
            print(
                row["task"],
                row["step"],
                row["kind"],
                row["n"],
                row["reasoning_tokens"],
                len(row["images"]),
            )
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("fixture rows", len(all_rows), "skipped", len(skipped))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixtures(args.videos, args.output)
