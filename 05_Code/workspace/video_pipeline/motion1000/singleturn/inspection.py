"""Pin visual inspection decisions to exact, independently decoded artifacts."""

import argparse
import json
import re
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, rows, sha


def reviewed(root):
    path = root / "quality/reviews.jsonl"
    known = {}
    if path.is_file():
        for record in rows(path):
            part, name = record["part"], record["task"]
            key = (part, name)
            require(
                key not in known
                and record["result"] in {"keep", "remove"}
                and record["note"].strip()
                and re.fullmatch("[a-z0-9-]+", part)
                and re.fullmatch("[a-zA-Z0-9_-]+", name),
                "Invalid visual review",
            )
            require(
                sha(root / "results" / part / name / "out/final.mp4")
                == record["sha256"]
                == read(root / "checked" / (part + ".json"))["files"][name]["out/final.mp4"],
                "Changed video after visual review",
            )
            known[key] = record
    return known


def record(root, part, name, result, note):
    inspected = reviewed(root)
    h = read(root / "checked" / (part + ".json"))["files"][name]["out/final.mp4"]
    require(
        sha(root / "results" / part / name / "out/final.mp4") == h
        and read(root / "verification" / (part + ".json"))["decoded"][name] > 0
        and note.strip(),
        "Review candidate not independently decoded",
    )
    entry = {"part": part, "task": name, "sha256": h, "result": result, "note": note}
    if (part, name) in inspected:
        require(inspected[part, name] == entry, "Duplicate review with different results")
        return
    dest = root / "quality"
    dest.mkdir(exist_ok=True)
    with (dest / "reviews.jsonl").open("a") as f:
        print(json.dumps(entry, ensure_ascii=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part")
    p.add_argument("name")
    p.add_argument("result", choices=["keep", "remove"])
    p.add_argument("note")
    args = p.parse_args()
    record(args.root, args.part, args.name, args.result, args.note)
