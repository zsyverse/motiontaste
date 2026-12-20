"""Check the training question and its answer against the actual renderer input."""

from collections import defaultdict
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read
from ..view1k.score_actions import parse
from .direct_pack import verified
from .inspection import reviewed
from .prompts import HEADER, STOP, TARGETS, prompt
from .single_response import content_hash


def questions(root, parts):
    by_task = defaultdict(dict)
    inspected = reviewed(root)
    for name in parts:
        require(Path(name).name == name, "Invalid part path")
        scores = read(root / "results" / name / "summary.json")
        by_id = {c["task"]["task_id"]: c for c in read(root / "attempts" / (name + ".json"))["cases"]}
        files = read(root / "checked" / (name + ".json"))["files"]
        for row in verified(root, name):
            tid = row["source"]
            if inspected.get((name, tid), {}).get("result") == "remove":
                continue
            mode = row["mode"]
            case = by_id[tid]
            require(
                mode == scores["mode"]
                and mode not in by_task[tid]
                and case["i"] == row["ordinal"]
                and case["reply"]["prefix_sha256"] == row["prefix_sha256"]
                and (mode == "plan" or "out/final.mp4" in files[tid]),
                "Invalid or repeated example",
            )
            by_task[tid][mode] = (row, case, files[tid])
    return by_task


def existing_plan(row):
    if row["mode"] != "scene":
        return None
    prefix = row["text"].partition(HEADER)[0]
    marker = "Keep the plan unchanged.\n"
    require(marker in prefix and "\n\n## Implementation\n" in prefix, "Missing input plan")
    return prefix.rsplit("\n\n## Implementation\n", 1)[0].rsplit(marker, 1)[-1]


def validate(item, row, case=None, files=None):
    mode = row["mode"]
    if case:
        require(
            case["task"] == item.task and item.split == "train" and row["source_step"] == 1,
            "Wrong teacher input or forbidden regeneration",
        )
    plan = case["plan"] if case else existing_plan(row)
    prefix = prompt(item.task, mode, plan)
    text = row["text"]
    require(text.startswith(prefix), "Different student question")
    answer = text[len(prefix) :]
    (turn,) = row["turns"]
    require(
        item.ordinal == row["ordinal"]
        and row["source"] == item.name
        and row["task"] == item.name + "@" + mode
        and row["source_ids"] == item.episode["source_ids"]
        and not row["images"]
        and (content_hash(plan) if plan else None) == row["plan_sha256"]
        and text.count(STOP) == 3
        and text.count(HEADER) == 1
        and answer.endswith(STOP)
        and content_hash(prefix) == row["prefix_sha256"]
        and content_hash(answer) == row["answer_sha256"]
        and not turn["ignore"]
        and 0 < turn["cot"] < turn["targets"]
        and turn["has_reasoning"]
        and turn["kind"] == "write"
        and turn["files"] == list(TARGETS[mode])
        and 0 < row["tokens"] <= 49152
        and turn["stage"] == mode
        and turn["verdict"] == ("partial" if mode == "plan" else "accept"),
        "Broken single-turn row",
    )
    thought, sep, body = answer.removesuffix(STOP).partition("\n</think>\n\n")
    require(sep and thought.strip(), "Teacher reasoning is missing")
    calls, fixes = parse(body)
    require(not fixes and len(calls) == 1 and calls[0]["name"] == "write", "Invalid write call")
    written = {i["path"]: content_hash(i["content"]) for i in calls[0]["arguments"]["items"]}
    require(tuple(written) == TARGETS[mode], "Unexpected artifact list")
    if files:
        require(
            all(files[k] == v for k, v in written.items()), "Rendered files differ from teacher output"
        )
        if plan is not None:
            require(
                files["video_plan.json"] == row["plan_sha256"], "Different plan used at render time"
            )
    return written


def select(item, supplements):
    extra = supplements.pop(item.name, {})
    data = {r["mode"]: (r, None, None) for r in item.single}
    require(
        len(data) == len(item.single) and not data.keys() & extra.keys(), "Duplicate teacher target"
    )
    data.update(extra)
    for mode in ("plan", "scene", "direct"):
        if mode in data:
            row, case, files = data[mode]
            written = validate(item, row, case, files)
            yield row, written, files
