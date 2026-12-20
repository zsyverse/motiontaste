"""Offline regression against saved Agent runs. Does not execute generated code or contact a model."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from . import feedback, protocol, quality, three

REQUIRED = {t["name"]: t["parameters"]["required"] for t in three.TOOLS}
WITH_VIEW = {**REQUIRED, "view": []}


def read(path):
    return json.loads(path.read_text())


def inspect_calls(root):
    counts = Counter()
    config = root / "trace/context.json"
    required = WITH_VIEW if config.exists() and set(read(config).get("tools", [])) == protocol.VIEW_TOOLS else REQUIRED
    for line in (root / "trace/calls.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        try:
            _, repairs = protocol.decode(rec["reply"], required, finish_reason=rec["finish_reason"],
                                         tokens=rec["completion_tokens"], limit=rec.get("reply_limit"))
            counts["valid"] += 1
            if repairs:
                counts["normalized"] += 1
        except protocol.InvalidCall as exc:
            counts[exc.kind] += 1
    return counts


def inspect_loops(root):
    history = feedback.Progress()
    files, loops = {}, set()
    failures = 0
    for turn in read(root / "trace/turns.json"):
        for op in turn["ops"]:
            if op["tool"] in ("write", "edit") and str(op.get("result")).startswith("Saved "):
                failures += int(feedback.failed(op["result"]))
                for it in op["args"]["items"]:
                    path = it["path"]
                    if op["tool"] == "write":
                        files[path] = it["content"]
                    else:
                        files[path] = files[path].replace(it["old"], it["new"], 1)
                op["state_hash"] = feedback.digest(files)
            issue = history.observe(op)
            if issue:
                loops.add(issue)
    return failures, loops


def summarize(roots, evaluate_movies=False):
    counts, loops, movies = Counter(), Counter(), []
    failed_checks = 0
    for root in roots:
        counts.update(inspect_calls(root))
        failed, found = inspect_loops(root)
        failed_checks += failed
        loops.update(found)
        if found:
            loops["tasks"] += 1
        mp4 = root / "out/final.mp4"
        if evaluate_movies and mp4.is_file():
            c = read(root / "contract.json")
            gate = quality.movie(mp4, {"verdict": "accept"}, c["width"], c["height"], round(c["duration_s"] * 30))
            movies.append({"task": root.name, **gate})
    return {"tasks": len(roots), "calls": dict(counts), "loops": dict(loops),
            "saved_with_failed_checks": failed_checks, "decoded_mp4s": movies}


def check_training(data):
    """Inspect the *serialized* supervision boundary, independently of training flags."""
    stats = Counter()
    tasks = set()
    with data.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            tasks.add(row["task"])
            _check_pair(row, stats)
    return {"tasks": len(tasks), **stats}


def _check_pair(row, stats):
    prompt, answer = row["prompt"], row["answer"]
    off = prompt.endswith("<think>\n\n</think>\n\n")
    on = prompt.endswith("<think>\n")
    stats["rows"] += 1
    stats["empty_think_prefix"] += int(off)
    stats["open_think_prefix"] += int(on)
    before, end, after = answer.partition("</think>")
    thought = bool(on and end and before.strip() and "<think>" not in before and "</think>" not in after)
    stats["targets_with_reasoning"] += int(thought)
    if (not (thought or (off and not end and "<think>" not in answer))
            or ("thinking" in row and row["thinking"] != on)):
        stats["thinking_mismatch"] += 1
    if prompt.count("<|image_pad|>") != len(row.get("images", [])):
        stats["image_mismatch"] += 1
    if not answer.endswith("<|im_end|>\n"):
        stats["missing_end"] += 1
    if "n" in row:
        stats["max_estimated_tokens"] = max(stats["max_estimated_tokens"], row["n"])
    # A thought can itself quote a tool example. Only inspect the actual action.
    body = after if on and end else answer
    actions = re.findall(r"<function=(write|edit|view|finish)>\s*<parameter=(items|summary|frame|path)>\s*(.*?)\s*</parameter>", body, re.S)
    try:
        if not actions or "+".join(a[0] for a in actions) != row["kind"]:
            raise ValueError("Incomplete tool target")
        calls = [{"function": {"name": name, "arguments": {k: json.loads(v) if k in ("items", "frame") else v}}}
                 for name, k, v in actions]
        required = REQUIRED
        if any(name == "view" for name, _, _ in actions):
            if not re.search(r'"name":\s*"view"', prompt.partition("</tools>")[0]):
                raise ValueError("View missing from tool schema")
            if body.count("<parameter=") != 1 or body.count("<function=") != 1:
                raise ValueError("View must have a single argument and run alone")
            required = WITH_VIEW
        protocol.decode({"tool_calls": calls}, required)
        stats["valid_rows"] += 1
        stats["valid_batches"] += sum(name in protocol.FIELDS for name, _, _ in actions)
        stats["valid_finish"] += sum(name == "finish" for name, _, _ in actions)
        if row["kind"] == "view":
            stats["valid_view"] += 1
    except (ValueError, TypeError):
        stats["invalid_rows"] += 1


def matches_mode(stats, thinking):
    """Fail a pre-training check if even one sample has an unexpected supervision boundary."""
    rows = stats.get("rows", 0)
    if not rows or stats.get("valid_rows") != rows or any(
            stats.get(key) for key in ("missing_end", "thinking_mismatch", "image_mismatch")):
        return False
    return (stats.get("targets_with_reasoning") == rows if thinking == "on"
            else stats.get("empty_think_prefix") == rows)


def audit_motion200(base):
    data = read(base / "film_results.json")
    runs = data["runs"] + data.get("diagnostic", {}).get("runs", [])
    groups = {key: summarize([base / r["workspace"] for r in runs if r["variant"] == key], True)
              for key in sorted({r["variant"] for r in runs})}
    teachers = [base.parent / "videos" / task for task in read(base / "data/split.json")["train"]]
    return {"variants": groups, "teacher": summarize(teachers), "training": check_training(base / "data/agent_train.jsonl")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, nargs="?", help="Motion200 retrain directory containing film_results.json")
    parser.add_argument("--training", type=Path, nargs="+", help="Check Qwen Agent prompt/answer JSONL files")
    parser.add_argument("--expect-thinking", choices=["on", "off"], help="Exit nonzero on any mismatch in --training files")
    args = parser.parse_args()
    if not args.base and not args.training:
        parser.error("Supply a retrain directory or --training FILE ...")
    if args.expect_thinking and not args.training:
        parser.error("--expect-thinking requires --training FILE ...")
    result = audit_motion200(args.base) if args.base else {}
    if args.training:
        result["pairs"] = {str(f): check_training(f) for f in args.training}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.expect_thinking and not all(matches_mode(s, args.expect_thinking) for s in result["pairs"].values()):
        raise SystemExit("Training preflight failed. Check thinking mode, tool targets, images and end markers.")
