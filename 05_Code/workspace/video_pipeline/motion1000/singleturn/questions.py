"""Commit all evaluation prompts before running either single-turn student."""

import argparse
import json
from pathlib import Path

from posttraining.files import require

from ..view1k.challenge import CLOSED, WRITES
from ..view1k.pack import read, rows, sha
from .build import dump, hashed
from .prompts import HEADER, prompt

SLOT = '{"_existing_plan_":"4c54e8"}'


def build(folder):
    pack = folder / "pack"
    manifest = read(pack / "manifest.json")
    protocol = read(folder / "protocol.json")["generation"]
    require(sha(pack / "trials.json") == manifest["trials_sha256"], "Wrong evaluation set")
    require(
        tuple(protocol["briefs"]) == CLOSED and tuple(protocol["given_plan"]) == WRITES,
        "Different development prompts",
    )
    heldout = {r["ordinal"]: r for r in rows(pack / "validation.jsonl") if r["mode"] == "scene"}
    tests = []
    for t in read(pack / "trials.json"):
        i, task = t["ordinal"], t["task"]
        spec = {"i": i, "task": task["task_id"]}
        if i in WRITES:
            text = prompt(task, "scene", t["plan"])
            require(
                hashed(text) == t["input"] == heldout[i]["prefix_sha256"]
                and heldout[i]["text"].startswith(text),
                "Wrong guided input",
            )
            spec.update(given_plan=text)
        else:
            require(i in CLOSED and "plan" not in t, "Leaked plan")
            scene = prompt(task, "scene", SLOT)
            require(scene.count(SLOT) == 1 and scene.endswith(HEADER), "Unknown scene format")
            spec.update(
                plan=prompt(task, "plan"), direct=prompt(task, "direct"), scene=scene.split(SLOT)
            )
            if i in heldout:
                require(hashed(prompt(task, "plan")) != heldout[i]["prefix_sha256"], "Incorrect phase")
        tests.append(spec)
    export = {"protocol": protocol, "cases": tests}
    dump(pack / "questions.json", json.dumps(export, ensure_ascii=False, indent=1) + "\n")
    print("Frozen", len(tests), "evaluation inputs", sha(pack / "questions.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)
