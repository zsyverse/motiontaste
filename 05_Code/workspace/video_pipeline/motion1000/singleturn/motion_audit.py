"""Recover exact final source without evaluation, for targeted visual review."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from harness.changes import prepare_changes
from posttraining.files import require

from ..view1k.pack import rows
from ..view1k.score_actions import parse
from .prompts import CODE, HEADER, STOP
from .single_response import content_hash

T_FIRST = re.compile(
    r"(?:function\s+(lerp|mix|blend|linear)|(?:let|const)\s+(lerp|mix|blend|linear)\s*=)"
    r"\s*\(\s*(t|p|progress|frac|ratio|factor|amount)\b"
)


def recover(ep):
    files = {}
    for turn, raw in zip(ep["turns"], ep["text"].split(HEADER)[1:], strict=True):
        body, _, feedback = raw.partition(STOP)
        if not ("write" in turn["kind"] or "edit" in turn["kind"]):
            continue
        calls, _ = parse(body.partition("</think>")[2])
        results = feedback.split("<tool_response>\n")[1:]
        require(len(calls) == len(results), "Wrong response count")
        for call, result in zip(calls, results, strict=True):
            if result.startswith("Saved "):
                item = prepare_changes(call["name"], call["arguments"], files.get)
                files.update(item.pending)
    require(
        CODE[1] in files and content_hash(files[CODE[1]]) == ep["code_sha256"], "Scene digest mismatch"
    )
    return files


def candidates(task, src):
    m = T_FIRST.search(src)
    if m:
        name = m[1] or m[2]
        calls = re.findall(r"\b" + name + r"\s*\(([^\n]{1,74}?)\)", src)
        print(json.dumps([task, name, calls[:4]], ensure_ascii=False))
        return True
    return False


def audit(folder):
    totals = Counter()
    for ep in rows(folder / "agent/train.jsonl"):
        try:
            code = recover(ep)[CODE[1]]
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            totals["error"] += 1
            if totals["error"] < 4:
                print(ep["task"], type(exc).__name__, str(exc)[:57])
            continue
        totals["agent"] += 1
        if candidates(ep["task"], code):
            totals["agent_review"] += 1
    for row in rows(folder / "single/train.jsonl"):
        if row["mode"] == "plan":
            continue
        calls, fixes = parse(row["text"].partition("</think>")[2].removesuffix(STOP))
        require(not fixes and len(calls) == 1, "Invalid single answer")
        src = calls[0]["arguments"]["items"][-1]["content"]
        totals["single"] += 1
        if candidates(row["task"], src):
            totals["single_review"] += 1
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    audit(p.parse_args().folder)
