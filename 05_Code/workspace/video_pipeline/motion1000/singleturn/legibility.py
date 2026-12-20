"""Optional offline OCR triage on saved preview frames, never a pass/fail rule.

Build read_signs.swift on a Mac to use the on-device Vision framework.
Store words separately from the dataset. A human must inspect suspected crops.
"""

import argparse
import json
import os
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, rows, sha
from .build import dump


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def screen(expected, frames):
    """Keep only fairly long strings and flag partial matches for human review."""
    words = {normalize(t) for f in frames for t in f if len(normalize(t)) >= 2}
    full = [normalize(" ".join(f)) for f in frames]
    missing, fragments = [], []
    for label in expected:
        key = normalize(label)
        if len(key) < 4 or any(key in line for line in full):
            continue
        missing.append(label)
        for w in words:
            if (key.startswith(w) or key.endswith(w)) and len(w) * 2 >= len(key):
                fragments.append(w)
    return {"absent": missing, "partial": sorted(set(fragments))}


def scan(root, exe, parts):
    dest = root / "quality/legibility"
    dest.mkdir(exist_ok=True, parents=True)
    with subprocess.Popen(
        [exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    ) as p:
        for part in parts:
            require(re.fullmatch("[a-z0-9-]+", part), "Invalid part")
            check = read(root / "checked" / (part + ".json"))
            out = dest / (part + ".jsonl")
            cache = {r["task"]: r for r in rows(out)} if out.is_file() else {}
            records = []
            count = Counter()
            for task, files in sorted(check["files"].items()):
                require(re.fullmatch("[a-zA-Z0-9_-]+", task), "Invalid video id")
                folder = root / "results" / part / task
                plan = folder / "video_plan.json"
                require(sha(plan) == files["video_plan.json"], "Plan changed")
                required = [
                    label["text"]
                    for seg in read(plan)["segments"]
                    for shot in seg["shots"]
                    for label in shot.get("required_texts", [])
                    if len(normalize(label["text"])) >= 4
                ]
                if not required:
                    continue
                snaps = sorted(
                    path for path in files if re.fullmatch(r"trace/snaps/[\w-]+\.jpeg", path)
                )
                require(snaps, "Missing preview frames")
                hashes = [files[path] for path in snaps]
                record = {
                    "task": task,
                    "part": part,
                    "movie": files["out/final.mp4"],
                    "images": hashes,
                    "required": required,
                }
                if task in cache:
                    r = cache[task]
                    require(all(r[k] == v for k, v in record.items()), "Cached inputs changed")
                    frames = r["words"]
                else:
                    frames = []
                    for file, h in zip(snaps, hashes, strict=True):
                        path = folder / file
                        require(sha(path) == h, "Changed preview")
                        print(
                            json.dumps({"id": h, "path": str(path.resolve())}), file=p.stdin, flush=True
                        )
                        row = json.loads(p.stdout.readline())
                        require(row["id"] == h and not row["error"], "Frame not recognized")
                        frames.append(row["words"])
                require(len(frames) == len(snaps), "Missing text scans")
                record.update(words=frames, **screen(required, frames))
                records.append(record)
                count.update(
                    videos=1,
                    frames=len(frames),
                    possible_crop=int(bool(record["partial"])),
                    partial_coverage=int(bool(record["absent"])),
                )
            dump(out, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
            print(part, dict(count), flush=True)
        p.stdin.close()
        require(p.wait(timeout=60) == 0, "Reader failed")


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("reader", type=Path)
    ap.add_argument("parts", nargs="+")
    args = ap.parse_args()
    scan(args.root, args.reader, args.parts)
