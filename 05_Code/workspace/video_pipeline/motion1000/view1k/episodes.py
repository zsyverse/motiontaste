"""One video = one native, causal Qwen conversation, including the full tool history.

Raw conversations and their media remain unchanged. The auxiliary per-step files
are a reference for the exact assistant targets, not independent training rows.
"""

import argparse
import hashlib
from pathlib import Path

from harness import context
from posttraining.files import require

from .audit import verified_records
from .generate import atomic, queue
from .pack import LONG, inspect_pair, read, rows, sha, store_image, supervises_scene
from .release import write_line

HEADER = "<|im_start|>assistant\n<think>\n"
STOP = "<|im_end|>\n"


def chronological(data):
    """Only completed, eligible cards, sorted by the time of their successful check."""
    manifest = {t["task_id"]: t for t in queue(data / "queue")}
    cards = [read(p) for p in (data / "cards").glob("*.json")]
    accepted = sorted((c for c in cards if c["eligible"]), key=lambda c: (c["time"], c["task"]))
    ids, videos, sources, prompts = set(), set(), set(), set()
    for card in accepted:
        tid = card["task"]
        task = manifest[tid]
        refs = set(task["meta"]["source_ids"])
        prompt = task["prompt"].strip().casefold()
        require(
            tid not in ids and refs and not refs & sources and prompt not in prompts, "Repeated source"
        )
        require(card["accepted"] and card["mp4_sha256"] not in videos, "Video duplication")
        ids.add(tid)
        sources.update(refs)
        videos.add(card["mp4_sha256"])
        prompts.add(prompt)
    return [(manifest[c["task"]], c) for c in accepted]


def make_episode(directory, task, audit, images):
    trace = directory / "trace"
    conversation = read(trace / "agent.json")
    msgs = conversation["messages"]
    turns = read(trace / "turns.json")
    pairs = {p["step"]: p for p in rows(trace / "qwen_source.jsonl")}
    require([m["role"] for m in msgs[:2]] == ["system", "user"], "Missing system or user")
    require(sum(m["role"] == "user" for m in msgs) == 1, "Unexpected extra user turn")
    require(
        msgs[-1]["role"] == "assistant" and audit["decisions"][-1]["verdict"] == "finish",
        "No terminal assistant action",
    )
    template = context.resources()[1]
    text = template.render(
        messages=msgs,
        tools=[{"type": "function", "function": t} for t in conversation["tools"]],
        enable_thinking=True,
        add_generation_prompt=False,
    )
    chunks = text.split(HEADER)
    require(
        len(chunks) - 1 == len(turns) == audit["steps"] and text.endswith(STOP), "Turn loss in template"
    )
    specs = []
    for i, (chunk, decision, turn) in enumerate(
        zip(chunks[1:], audit["decisions"], turns, strict=True), 1
    ):
        body, marker, _ = chunk.partition(STOP)
        thought, closed, _ = body.partition("\n</think>\n\n")
        require(
            marker and closed and thought == (turn.get("reasoning_content") or "").strip(),
            f"Changed thinking text in {directory.name}/{i}",
        )
        entry = {
            "step": i,
            "kind": decision["kind"],
            "verdict": decision["verdict"],
            "ignore": decision["context_only"],
            "has_reasoning": bool(thought),
        }
        if i in pairs:
            pair = pairs[i]
            info = inspect_pair(pair, turn)
            require(
                pair["answer"] == body + marker, f"Changed assistant target in {directory.name}/{i}"
            )
            entry.update(stage=info["stage"], files=info["files"])
            if info["reasoning_tokens"] > LONG:
                entry["ignore"] = "long"
            else:
                require(not entry["ignore"] and thought, "Missing thought or inconsistent mask")
                entry.update(targets=info["target_tokens"], cot=info["cot_count"])
        else:
            require(entry["ignore"], "Missing reason for masked turn")
        specs.append(entry)
    require(
        any(map(supervises_scene, specs)),
        "No supervised code action",
    )
    references = [
        store_image(trace, item["file"], images)
        for msg in msgs
        if isinstance(msg.get("content"), list)
        for item in msg["content"]
        if item["type"] == "image"
    ]
    require(text.count("<|image_pad|>") == len(references), "Image lost in conversation")
    return {
        "task": task["task_id"],
        "text": text,
        "images": references,
        "turns": specs,
        "source_ids": task["meta"]["source_ids"],
        "prompt_sha256": hashlib.sha256(task["prompt"].strip().casefold().encode()).hexdigest(),
        "code_sha256": sha(directory / "src/Segment_1.tsx"),
        "mp4_sha256": audit["mp4_sha256"],
    }


def prepare(data, destination, start, count, workers):
    selected = chronological(data)[start : start + count]
    require(start >= 0 and count > 0 and len(selected) == count, "Insufficient eligible videos")
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    images = destination / "images"
    images.mkdir()
    source = destination / "episodes.jsonl"
    work = [(data / "videos" / task["task_id"], task, card, True) for task, card in selected]
    with source.open("x") as training, (destination / "audit.jsonl").open("x") as audits:
        for i, (check, (directory, task, card, _)) in enumerate(
            zip(verified_records(work, workers), work, strict=True), 1
        ):
            require(check["task"] == task["task_id"] == card["task"], "Bad record order")
            write_line(audits, check)
            write_line(training, make_episode(directory, task, check, images))
            if i % 25 == 0:
                print("full conversations", i, flush=True)
    atomic(
        destination / "manifest.json",
        {
            "first": start + 1,
            "last": start + count,
            "tasks": [c["task"] for t, c in selected],
            "episodes_sha256": sha(source),
            "audit_sha256": sha(destination / "audit.jsonl"),
            "images": {p.name: sha(p) for p in sorted(images.iterdir())},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--start", type=int, required=True, help="Zero-based position by completion time"
    )
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    options = parser.parse_args()
    prepare(
        options.data.resolve(),
        options.destination.resolve(),
        options.start,
        options.count,
        options.workers,
    )
