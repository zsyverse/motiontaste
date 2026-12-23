"""Ask one local teacher for a correction of each first failure and replay in a fresh workspace."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from harness import short
from harness.results import FAILURES

from ..rl import episode
from ..view1k.score_actions import parse
from .data import digest, read, require, use_encoder, write
from .lineage import artifacts, parent_info
from .rollout import Policy, folder, pictures, task_set, template
from .tasks import REPAIR_SHA256


def student_state(task, work, parent):
    metrics = read(work / "metrics.json")
    require(
        digest(work / "rollout.json") == metrics["rollout"]
        and digest(work / "trace/turns.json") == metrics["trace"],
        "Student trace changed",
    )
    record = read(work / "rollout.json")
    require(
        record["task"] == task["task_id"]
        and record["parent"] == parent
        and record["purpose"] == "repair"
        and record["budget"] == episode.BUDGET,
        "Incompatible student rollout",
    )
    if record["stop"] != "first_failure":
        return None
    rows = record["turns"]
    require(
        rows[-1]["verdict"] in FAILURES and not any(t["verdict"] in FAILURES for t in rows[:-1]),
        "Wrong failure prefix",
    )
    if not {"write", "edit"}.intersection(rows[-1]["tools"]):
        return None
    return record


def replay(task, work, record, dest):
    """Rebuild from the raw student replies. Compare visible text and images before repair."""
    ep = episode.Episode(task, dest, **episode.BUDGET)
    for reply, step in zip(record["replies"], record["turns"], strict=True):
        ep.observe({"text": reply, "stopped": step["stopped"], "output": step["output"]})
        require(not ep.stop and step == ep.rows[-1], "Student execution changed")
    original = episode.conversation(read(work / "trace/turns.json"), task, work / "trace")
    current = episode.conversation(ep.turns, task, dest / "trace")
    require(
        template(original) == template(current)
        and list(map(digest, pictures(original))) == list(map(digest, pictures(current))),
        "Feedback or preview changed during replay",
    )
    for name in ("video_plan.json", "src/Shared.tsx", "src/Segment_1.tsx"):
        before, after = work / name, dest / name
        require(
            before.exists() == after.exists()
            and (not before.exists() or digest(before) == digest(after)),
            "Replayed workspace differs",
        )
    return ep, current


def correction(ep, messages, reply, tokenizer):
    """Build a single supervised target. No post-action diagnostics or frames enter the prompt."""
    use_encoder()
    from encode_full import HEADER, STOP

    raw = reply["text"]
    if (
        not reply["stopped"]
        or reply["output"] > ep.cap()
        or "<|" in raw
        or raw.count("</think>") != 1
    ):
        return None
    try:
        calls, _ = parse(raw.partition("</think>")[2])
    except (TypeError, ValueError, RecursionError):
        return None
    if not calls or any(c["name"] not in {"write", "edit"} for c in calls):
        return None
    prefix = template(messages)
    ep.observe(reply)
    if ep.rows[-1].get("verdict") != "accept":
        return None
    after = episode.conversation(ep.turns, ep.task, ep.directory / "trace")
    text = template(after[: len(messages) + 1], generation=False)
    require(
        text.startswith(prefix)
        and prefix.endswith(HEADER)
        and text.endswith(STOP)
        and len(text.split(HEADER)) == len(ep.turns) + 1,
        "Changed assistant boundary",
    )
    target = tokenizer.encode(text[len(prefix) :], add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("</think>")
    if target.count(end) != 1 or not 0 < target.index(end) <= 10000:
        return None
    turns = [
        {
            "step": r["step"],
            "kind": "+".join(r["tools"]),
            "verdict": r["verdict"],
            "has_reasoning": True,
            "ignore": "student_history",
        }
        for r in ep.rows
    ]
    turns[-1].update(ignore=None, cot=target.index(end), targets=len(target))
    return {
        "task": ep.task["task_id"],
        "text": text,
        "turns": turns,
        "images": [str(path.relative_to(ep.directory)) for path in pictures(messages)],
    }


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "tasks", "student", "checkpoint", "teacher", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument(
        "--run", action="store_true", help="Replay, generate one candidate and execute it"
    )
    args = p.parse_args()
    info = parent_info(args.checkpoint, "agent")
    parent = digest(args.checkpoint / "complete.json")
    tasks = task_set(args.data, args.tasks, "repair")
    meta = read(args.student / "config.json")
    require(
        info["method"] == "full"
        and meta["purpose"] == "repair"
        and meta["parent"] == parent
        and meta.get("bank_sha256") == REPAIR_SHA256
        and meta["count"] == len(tasks)
        and meta["tasks"] == digest(args.tasks),
        "Wrong tasks or S2 parent",
    )
    teacher = artifacts(args.teacher)
    require(teacher != info["files"], "Select separate teacher weights")
    config = {
        **meta,
        "teacher": hashlib.sha256(json.dumps(teacher, sort_keys=True).encode()).hexdigest(),
    }
    failures = []
    for task in tasks:
        work = folder(args.student, task)
        if student_state(task, work, parent):
            failures.append(task)
    print(json.dumps({"attempts": len(tasks), "first_failures": len(failures)}), flush=True)
    if not args.run:
        return
    require(failures, "No usable first failures")
    out = args.out.resolve()
    if out.exists():
        require(read(out / "config.json") == config, "Use a new directory for different inputs")
    else:
        out.mkdir(parents=True)
        write(out / "config.json", config)
    policy, counts, accepted = None, Counter(), {}
    with short.profile():
        for i, task in enumerate(failures, 1):
            dest = folder(out, task)
            work = folder(args.student, task)
            record = student_state(task, work, parent)
            if not dest.exists():
                if policy is None:
                    policy = Policy(args.teacher)
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    d = Path(temp) / "work"
                    ep, messages = replay(task, work, record, d)
                    candidate = policy(messages, ep.cap())
                    row = correction(ep, messages, candidate, policy.processor.tokenizer)
                    if row:
                        write(d / "target.json", row)
                    write(
                        d / "result.json",
                        {
                            "task": task["task_id"],
                            "source": digest(work / "rollout.json"),
                            "accepted": bool(row),
                            "target": digest(d / "target.json") if row else None,
                            "images": {n: digest(d / n) for n in row["images"]} if row else {},
                        },
                    )
                    d.rename(dest)
            result = read(dest / "result.json")
            require(
                result["task"] == task["task_id"]
                and result["source"] == digest(work / "rollout.json"),
                "Stale repair result",
            )
            if result["accepted"]:
                accepted[result["task"]] = digest(dest / "result.json")
            counts["accepted" if result["accepted"] else "rejected"] += 1
            print(i, len(failures), dict(counts), flush=True)
    write(
        out / "summary.json",
        {"counts": counts, "accepted": accepted, "config": digest(out / "config.json")},
    )


if __name__ == "__main__":
    main()
