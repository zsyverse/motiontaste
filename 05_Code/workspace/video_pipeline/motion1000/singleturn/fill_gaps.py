"""Complete the original train-side single-turn coverage using new, standalone replies."""

import argparse
import json
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, rows, sha
from ..view1k.score_actions import parse
from .build import dump
from .prompts import PLAN, STOP
from .single_response import content_hash


def plan_file(row):
    require(row["mode"] == "plan", "Wrong input")
    action = row["text"].partition("</think>\n\n")[2].removesuffix(STOP)
    calls, fixes = parse(action)
    require(not fixes and len(calls) == 1 and calls[0]["name"] == "write", "Invalid planning answer")
    items = calls[0]["arguments"]["items"]
    require(len(items) == 1 and items[0]["path"] == PLAN, "Missing plan")
    return items[0]["content"]


def original(root):
    source = root.parent / "view1k_20261220/trajectories.jsonl"
    pack = root.parent / "sft1500/pack"
    manifest = read(pack / "manifest.json")
    require(
        sha(source) == manifest["parent_sha256"]
        and sha(pack / "train.jsonl") == manifest["train"]["sha256"],
        "Different original data",
    )
    subjects = {}
    validation = set()
    for raw in rows(source):
        n = raw["ordinal"]
        if 501 <= n <= 550:
            validation.update(raw["task"]["meta"]["source_ids"])
        else:
            subjects[n] = raw["task"]
    require(
        len(subjects) == 1450
        and not any(validation.intersection(t["meta"]["source_ids"]) for t in subjects.values()),
        "Overlapping training subject",
    )
    examples = list(rows(pack / "train.jsonl"))
    require(
        all(subjects[x["ordinal"]]["task_id"] == x["source"] for x in examples), "Misaligned subjects"
    )
    return subjects, examples


def queue(root, name, requests):
    target = root / "queues" / (name + ".jsonl")
    require(requests and len({r["uid"] for r in requests}) == len(requests), "Empty or duplicate queue")
    dump(target, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests))
    print(name, len(requests), sha(target))


def fill(root, mode, supplement):
    subjects, available = original(root)
    for part in supplement:
        path = root / "checked" / (part + ".jsonl")
        require(
            sha(path) == read(path.with_suffix(".json"))["train"]["sha256"], "Unverified supplement"
        )
        available.extend(rows(path))
    plans = {r["ordinal"]: plan_file(r) for r in available if r["mode"] == "plan"}
    scenes = {r["ordinal"] for r in available if r["mode"] == "scene"}
    wanted = []
    for n, t in subjects.items():
        task = t["task_id"]
        if mode in ("planner", "outline", "layout", "rowplan") and n not in plans:
            wanted.append(
                {
                    "uid": mode + "-" + task,
                    "ordinal": n,
                    "mode": "plan",
                    "task": t,
                    "style": mode,
                    "limit": 12288 if mode == "rowplan" else 6144,
                }
            )
        elif mode == "scene" and n in plans and n not in scenes:
            wanted.append(
                {
                    "uid": "scene-" + task,
                    "ordinal": n,
                    "mode": "scene",
                    "task": t,
                    "style": "implementation",
                    "plan": plans[n],
                    "plan_sha256": content_hash(plans[n]),
                }
            )
    queue(root, "fill-" + mode, wanted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=["planner", "outline", "layout", "rowplan", "scene"])
    p.add_argument("supplement", nargs="*")
    a = p.parse_args()
    fill(a.root, a.mode, a.supplement)
