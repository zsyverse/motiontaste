"""Reconcile paid decisions, applied edits, observed images and final videos."""

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from harness import context, export_steps, four, quality, run, short
from harness.results import decision_verdict
from posttraining.files import require
from posttraining.traces import check_decision, inspect_step, successful_calls

from .generate import brief_for, queue
from .pack import LIMIT, inspect_pair, read, rows, sha


def check_video(d, task, card, *, decode=False):
    trace = d / "trace"
    summary = read(d / "run_summary.json")
    settings = summary["settings"]
    gate = read(d / "out/quality_gate.json")
    canvas = task["canvas"]
    name = task["task_id"]
    require(name == d.name == card["task"] and card["eligible"], "Wrong task or card")
    require(
        summary["prompt"] == task["prompt"] and summary["model"] == "deepseek-flash", "Wrong request"
    )
    require(
        settings["thinking"]
        and settings["reasoning_effort"] == "low"
        and settings["reasoning_style"] == "short"
        and settings["context_budget"] == LIMIT,
        "Wrong reasoning policy",
    )
    require(
        summary["accepted"]
        and summary["stop"] == "finished"
        and not summary["exclusions"]
        and summary["final_verdict"] == gate["verdict"] == "accept"
        and not gate["hard"]
        and not gate["soft"],
        "Not a clean acceptance",
    )
    mp4 = d / "out/final.mp4"
    require(sha(mp4) == card["mp4_sha256"], "MP4 changed after acceptance")
    info = gate["video_stream"]
    require(
        info["width"] == canvas["width"]
        and info["height"] == canvas["height"]
        and info["avg_frame_rate"] == "30/1"
        and info["codec_name"] == "h264"
        and gate["video_motion"]["samples"] == canvas["durationInFrames"],
        "Contract mismatch",
    )
    if decode:
        second = quality.movie(
            mp4, {"verdict": "accept"}, canvas["width"], canvas["height"], canvas["durationInFrames"]
        )
        require(
            second["verdict"] == "accept" and second["video_motion"] == gate["video_motion"],
            f"Decode failed or motion changed for {name}",
        )
    turns = read(trace / "turns.json")
    receipts = successful_calls(trace, summary, turns)
    transcript = read(trace / "agent.json")
    teacher = read(trace / "teacher.json")
    tools = transcript["tools"]
    require(tools == four.TOOLS == teacher["tools"], "Tool profiles differ")
    require(teacher["system"] == four.SYSTEM + short.REASONING, "Teacher instructions changed")
    build_brief, _ = brief_for(task, teacher["brief"])
    reminder = teacher.get("repeat_edit_path", False)
    with short.profile(message=build_brief, repeat_edit_path=reminder):
        messages = run.to_messages([t for t in context.safe_turns(turns) if t["ops"]], teacher["brief"])
        messages[0]["content"] = teacher["system"]
    require(transcript["messages"] == messages, "Conversation does not replay")
    pairs = list(rows(trace / "qwen_source.jsonl"))
    kept = {r["step"]: r for r in pairs}
    require(len(pairs) == len(kept) == card["saved"], "Missing or duplicated training rows")
    reasons = {r["step"]: r["reason"] for r in card["omitted"]}
    for over in read(trace / "qwen_source.stats.json")["over_budget"]:
        reasons[over["step"]] = "over_budget"
    checks = Counter()
    files, previous = {}, None
    decision_records = []
    known = set()
    for step, ((decision, omission), receipt, turn) in enumerate(
        zip(export_steps.checked_decisions(d, summary, tools), receipts, turns, strict=True), 1
    ):
        require(decision["messages"][0]["content"] == teacher["system"], "System mismatch")
        visible = check_decision(decision, receipt, task, tools, turns[: step - 1], turn, previous)
        for message in decision["messages"]:
            if isinstance(message.get("content"), list):
                for item in message["content"]:
                    if item["type"] == "image":
                        require(item["file"] in known, "Unobserved image in history")
        paths, previews = inspect_step(trace, turn["ops"], files, checks)
        for op in turn["ops"]:
            if op["tool"] == "edit" and op.get("result", "").startswith("Saved "):
                require((short.EDIT_REMINDER in op["result"]) == reminder, "Edit reminder mismatch")
        for name_on_disk in previews:
            with Image.open(context.image_path(trace, name_on_disk)) as im:
                im.load()
        known.update(previews)
        verdict = decision_verdict(turn["ops"])
        pair = kept.get(step)
        if pair:
            require(not omission, "Excluded step in positive rows")
            metadata = inspect_pair(pair, turn)
            expected = export_steps.qwen_pair(decision, tools, True)
            require(all(pair[k] == v for k, v in expected.items()), "Prompt or answer changed")
            require(
                pair["task"] == name and pair["n"] <= LIMIT and pair["action_verdict"] == verdict,
                "Wrong training metadata",
            )
            checks["targets"] += metadata["target_tokens"]
            checks["reasoning"] += metadata["reasoning_tokens"]
        else:
            require(step in reasons, "Missing row without a reason")
        decision_records.append(
            {
                "step": step,
                "kind": "+".join(op["tool"] for op in turn["ops"]),
                "context_only": reasons.get(step),
                "has_reasoning": bool((turn.get("reasoning_content") or "").strip()),
                "verdict": verdict,
                "previous": previous,
                "history": decision["kept_steps"],
                "feedback_visible": visible,
                "files": paths,
                "saved": bool(pair),
            }
        )
        previous = verdict
    for path, text in files.items():
        require((d / path).read_text() == text, f"Final deliverable differs from replay {name}/{path}")
    require(
        {"video_plan.json", "src/Shared.tsx", "src/Segment_1.tsx"} <= files.keys(),
        "Incomplete deliverables",
    )
    return {
        "task": name,
        "edit_example": build_brief is short.brief,
        "repeat_edit_path": reminder,
        "steps": len(turns),
        "pairs": len(kept),
        "frames": gate["video_motion"]["samples"],
        "mp4_sha256": card["mp4_sha256"],
        "verified_snapshots": checks["frames"],
        "verified_states": checks["matched_state"],
        "targets": checks["targets"],
        "reasoning": checks["reasoning"],
        "decoded_again": decode,
        "decisions": decision_records,
    }


def _pin_cpu(counter, cpus, workers):
    # Each verifier starts ffmpeg. Give it only its share of the allocation.
    with counter.get_lock():
        slot = counter.value
        counter.value += 1
    if cpus:
        os.sched_setaffinity(0, cpus[slot % workers :: workers])


def _verify_one(work):
    directory, task, card, decode = work
    return check_video(directory, task, card, decode=decode)


def verified_records(work, workers):
    if workers == 1:
        yield from map(_verify_one, work)
        return
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    require(1 < workers <= (len(cpus) or os.cpu_count() or 1), "Invalid audit worker count")
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_pin_cpu,
        initargs=(ctx.Value("i", 0), cpus, workers),
    ) as pool:
        yield from pool.map(_verify_one, work)


def audit(data, output, decode=False, *, workers=1, sample=None):
    ids, movies = set(), set()
    work, results = [], []
    tasks = queue(data / "queue")
    for task in tasks:
        tid = task["task_id"]
        path = data / "cards" / f"{tid}.json"
        if not path.exists():
            continue
        card = read(path)
        if not card["eligible"]:
            continue
        require(tid not in ids and card["mp4_sha256"] not in movies, f"Duplicate video {tid}")
        ids.add(tid)
        movies.add(card["mp4_sha256"])
        work.append((data / "videos" / tid, task, card, decode))
        if len(work) == sample:
            break
    if sample is not None:
        require(0 < sample == len(work), "Incomplete audit sample")
    for result in verified_records(work, workers):
        results.append(result)
        if len(results) % 50 == 0:
            print("validated", len(results), flush=True)
    require(results, "No verified results")
    if sample is None:
        require(
            len(results) == sum(read(p)["eligible"] for p in (data / "cards").glob("*.json")),
            "A card is outside the frozen manifest or the snapshot changed",
        )
    tmp = output.with_suffix(".tmp")
    with tmp.open("w") as f:
        for record in results:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(output)
    print(
        {
            "tasks": len(results),
            **{
                k: sum(x[k] for x in results)
                for k in ("steps", "pairs", "frames", "verified_states", "verified_snapshots")
            },
        }
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--sample", type=int, help="Check the first N completed eligible videos during collection"
    )
    opts = ap.parse_args()
    audit(
        opts.data.resolve(),
        opts.output.resolve(),
        opts.decode,
        workers=opts.workers,
        sample=opts.sample,
    )
