"""Score free next calls against the exact saved pre-action workspace.

One independent trial per validation prefix. The prefix is copied from disk by
the scorer. The model only sees the prompt and its referenced images. All code
checks take place in the same isolated renderer used during collection.
"""

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

from harness import protocol, replay, run, short
from harness.results import decision_verdict
from posttraining.files import require
from posttraining.traces import replay as restore

from .pack import read, rows

CALL = re.compile(
    r"<tool_call>\s*<function=(write|edit|view|finish)>\s*"
    r"<parameter=(items|summary|frame|path)>\s*(.*?)\s*</parameter>"
    r"\s*</function>\s*</tool_call>",
    re.DOTALL,
)


def parse(action):
    """Do not repair truncated tags, infer paths or fill missing output fields."""
    matches = CALL.findall(action)
    if (
        not matches
        or action.count("<tool_call>") != len(matches)
        or action.count("</tool_call>") != len(matches)
    ):
        raise ValueError("Incomplete tool call")
    if not action.rstrip().endswith("</tool_call>") or action.count("<parameter=") != len(matches):
        raise ValueError("Unexpected content after tool call or extra parameter")
    batch = []
    for name, key, value in matches:
        param = json.loads(value) if key in ("items", "frame") else value
        batch.append({"function": {"name": name, "arguments": {key: param}}})
    return protocol.decode({"tool_calls": batch}, replay.WITH_VIEW)


def evaluate(task, prior, calls, stage):
    files = {}
    for turn in prior:
        for op in turn["ops"]:
            restore(files, op)
    c = task["canvas"]
    with tempfile.TemporaryDirectory(dir=os.environ["MT_TMP"]) as temp:
        d = Path(temp)
        run.setup(d, task["prompt"], c["width"], c["height"], c["durationInFrames"] // 30)
        for path, value in files.items():
            require(protocol.WRITABLE.fullmatch(path), "Invalid historical file")
            (d / path).write_text(value)
        ws = short.OriginalStudio(d, 4)
        if (d / "video_plan.json").exists():
            ws.compile_errors()
        ops = []
        for call in calls:
            name, args = call["name"], call["arguments"]
            result = ws.execute(name, args)
            ops.append({"tool": name, "args": args, **result})
        label = decision_verdict(ops)
        plan_valid = (d / "video_plan.json").exists() and not ws.compile_errors()
        if stage == "plan_only":
            issued_plan = any(
                item["path"] == "video_plan.json"
                for call in calls
                for item in call["arguments"].get("items", [])
            )
            passed = issued_plan and plan_valid and label in {"partial", "accept"}
        elif stage == "finish":
            passed = label == "finish" and read(d / "out/quality_gate.json")["verdict"] == "accept"
        else:
            # A review, another request to look, or a no-op is not an accepted preview.
            passed = label == "accept"
        return {"verdict": label, "stage_pass": passed}


def inspect(row, pred, task, data):
    tid, step = row["task"], row["step"]
    out = {
        "task": tid,
        "step": step,
        "stage": row["stage"],
        "expected": row["kind"],
        "images": len(row["images"]),
        "parsed": False,
        "same_kind": False,
        "stage_pass": False,
        **{k: pred[k] for k in ("cot", "thinking", "tokens", "stopped")},
    }
    if not pred["stopped"]:
        return dict(out, verdict="length")
    if not pred["thinking"]:
        return dict(out, verdict="no_thought")
    try:
        calls, fixes = parse(pred["action"])
    except protocol.InvalidCall as exc:
        return dict(out, verdict=exc.kind)
    except (ValueError, TypeError, RecursionError):
        return dict(out, verdict="parse_error")
    kind = "+".join(c["name"] for c in calls)
    out.update(parsed=True, kind=kind, normalized=fixes, same_kind=kind == row["kind"])
    turns = read(data / "videos" / tid / "trace/turns.json")
    require(1 <= step <= len(turns), "Missing step")
    out.update(evaluate(task, turns[: step - 1], calls, row["stage"]))
    return out


def score(pack, source, output, data):
    require(Path.cwd().is_relative_to(Path(os.environ["MT_TMP"])), "Only inside isolated job")
    require(read(pack / "data/pack.json")["trial"], "Use only the independent diagnostic split")
    tasks = {t["task_id"]: t for t in rows(pack / "data/tasks.jsonl")}
    examples = list(rows(pack / "data/agent_val.jsonl"))
    if source:
        raw = [row for path in sorted(source.glob("*.json")) for row in read(path)]
    else:
        raw = [
            {
                "task": r["task"],
                "step": r["step"],
                "cot": r["cot_count"],
                "thinking": True,
                "tokens": r["target_tokens"],
                "stopped": True,
                "prefix": r["n"] - r["target_tokens"],
                "images": len(r["images"]),
                "action": r["answer"].split("</think>")[1].split("<|im_end|>")[0],
            }
            for r in examples
        ]
    index = {(p["task"], p["step"]): p for p in raw}
    require(len(raw) == len(index) == len(examples), "Duplicate or missing actions")
    results = []
    with short.profile():
        for row in examples:
            pred = index[row["task"], row["step"]]
            require(
                pred["images"] == len(row["images"])
                and pred["prefix"] == row["n"] - row["target_tokens"],
                "Input mismatch",
            )
            record = inspect(row, pred, tasks[row["task"]], data)
            results.append(record)
            print(record["task"], record["step"], record["verdict"], flush=True)
    output.write_text(json.dumps(results, indent=2))
    print(dict(Counter(r["verdict"] for r in results)))
    if source is None:
        require(
            all(r["parsed"] and r["same_kind"] and r["stage_pass"] for r in results),
            "The scorer could not reproduce all known positive actions",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    score(args.pack, args.predictions, args.output, args.data)
