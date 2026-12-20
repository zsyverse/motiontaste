"""One intact, rendered one-call answer per eligible trial-3 training brief."""

import argparse
import json
from collections import Counter
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, rows, sha
from .build import dump, export
from .fill_gaps import queue
from .inspection import reviewed
from .prompts import HEADER, prompt


def verified(root, part):
    src = root / "checked" / (part + ".jsonl")
    meta = read(src.with_suffix(".json"))
    require(
        meta["evidence"] == sha(root / "results" / part / "summary.json")
        and meta["source"] == sha(root / "attempts" / (part + ".json"))
        and sha(src) == meta["train"]["sha256"],
        "Mismatched verified batch",
    )
    if "plan" not in meta["train"]["modes"]:
        movies = read(root / "verification" / (part + ".json"))
        require(
            movies["sha256"] == meta["evidence"] and movies["accepted"] == meta["train"]["rows"],
            "Missing independent decode",
        )
        require(
            set(meta["files"]) == {k for k, v in movies["decoded"].items() if v}, "Wrong artifact list"
        )
    for row in rows(src):
        require(
            row["source"] in meta["files"] and row["teacher"]["check"] == part, "Untraceable answer"
        )
        yield row


def source(root, parts):
    single = root.parent / "singleturn_20261220"
    paired = read(single / "pack/manifest.json")
    require(
        sha(single / "pack/train.jsonl") == paired["train"]["sha256"], "Original training set changed"
    )
    eligible = {
        x["ordinal"]: x["source"] for x in rows(single / "pack/train.jsonl") if x["mode"] == "scene"
    }
    data = list(rows(root / "queues/paired-short.jsonl"))
    require(
        {r["ordinal"]: r["task"]["task_id"] for r in data} == eligible
        and len(data) == len(eligible) == 229,
        "Not the same 229 training subjects",
    )
    specs = {r["ordinal"]: r["task"] for r in data}
    known = {}
    checks = reviewed(root)
    for part in parts:
        for row in verified(root, part):
            i = row["ordinal"]
            if checks.get((part, row["source"]), {}).get("result") == "remove":
                continue
            require(
                row["mode"] == "direct"
                and eligible[i] == row["source"]
                and i not in known
                and row["source_ids"] == specs[i]["meta"]["source_ids"]
                and row["source_step"] == 1
                and row["plan_sha256"] is None
                and row["text"].split(HEADER)[0] + HEADER == prompt(specs[i], "direct"),
                "Wrong brief or duplicate direct answer",
            )
            known[i] = row
    print("Direct subjects", len(known), "of", len(specs))
    return single, specs, known


def main(root, parts, retry):
    single, specs, known = source(root, parts)
    if retry:
        todo = [
            {
                "uid": retry + "-direct-" + t["task_id"],
                "ordinal": i,
                "task": t,
                "mode": "direct",
                "style": retry,
            }
            for i, t in specs.items()
            if i not in known
        ]
        if todo:
            queue(root, "paired-" + retry, todo)
        return
    training = [r for i, r in sorted(known.items())]
    val = list(rows(single / "pack/validation.jsonl"))
    for key in ("ordinal", "source", "prefix_sha256", "answer_sha256"):
        require({r[key] for r in training}.isdisjoint(r[key] for r in val), "Validation overlap")
    require(
        not {s for r in training for s in r["source_ids"]}.intersection(
            s for r in val for s in r["source_ids"]
        ),
        "Validation source collision",
    )
    dest = single / "direct-pack"
    dest.mkdir(exist_ok=True)
    meta = {
        "train": export(dest, "train", training),
        "validation": export(dest, "validation", val),
        "parts": {k: sha(root / "checked" / (k + ".json")) for k in parts},
        "style": dict(Counter(r["teacher"]["uid"].split("-direct-")[0] for r in training)),
        "eligible": len(specs),
        "unresolved": sorted(set(specs) - known.keys()),
    }
    require(
        meta["validation"] == read(single / "pack/manifest.json")["validation"],
        "All three models must share the same validation questions",
    )
    dump(dest / "manifest.json", json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta["train"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="+")
    p.add_argument("--retry", choices=["final-write", "precision", "grid", "legible"])
    a = p.parse_args()
    main(a.root, a.parts, a.retry)
