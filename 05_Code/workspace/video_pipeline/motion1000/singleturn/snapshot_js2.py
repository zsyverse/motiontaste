"""Read-only copy of a closed slice of JS2's audited records as a private tar stream."""

import argparse
import gzip
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def item(archive, path, data):
    head = tarfile.TarInfo(path)
    head.mode = 0o600
    head.size = len(data)
    archive.addfile(head, io.BytesIO(data))


def snapshot(root, skip, count, expected):
    data = root / "data"
    base = root / "sft"
    raw = gzip.decompress((root / "queue.gz").read_bytes())
    check(digest(raw) == expected, "Changed source queue")
    queue = {x["task_id"]: x for x in map(json.loads, raw.splitlines())}
    cards = [read(p) for p in (data / "cards").glob("*.json")]
    successes = sorted((c for c in cards if c["eligible"]), key=lambda x: (x["time"], x["task"]))
    names = [c["task"] for c in successes]
    check(0 <= skip < skip + count <= len(names) == len(set(names)), "Invalid range")
    output = io.BytesIO()
    images = set()
    total = single = 0
    for card in successes[skip : skip + count]:
        tid = card["task"]
        check(re.fullmatch("[A-Za-z0-9_-]+", tid) and tid in queue, "Unknown task")
        record = read(base / "records" / (tid + ".json"))
        episode = record["episode"]
        audit = record["audit"]
        check(
            card["accepted"]
            and tid == audit["task"] == episode["task"]
            and audit["decoded_again"]
            and card["mp4_sha256"] == audit["mp4_sha256"] == episode["mp4_sha256"]
            and episode["source_ids"] == queue[tid]["meta"]["source_ids"]
            and audit["frames"] == queue[tid]["canvas"]["durationInFrames"],
            "Unaudited video",
        )
        check(all(x["source"] == tid for x in record["single"]), "Wrong single-turn source")
        total += audit["frames"]
        single += len(record["single"])
        images.update(episode["images"])
        output.write((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    src = output.getvalue()
    meta = {
        "name": "js2",
        "queue": expected,
        "tasks": names[skip : skip + count],
        "prefix": names[:skip],
        "sha256": digest(src),
        "frames": total,
        "single": single,
        "images": {},
    }
    with tarfile.open(mode="w|gz", fileobj=sys.stdout.buffer) as dest:
        item(dest, "records.jsonl", src)
        for f in sorted(images):
            check(re.fullmatch("[a-f0-9]{64}[.]jpg", f), "Invalid snapshot name")
            path = base / "images" / f
            check(path.resolve() == path and path.is_file(), "Unsafe image")
            blob = path.read_bytes()
            meta["images"][f] = digest(blob)
            item(dest, "images/" + f, blob)
        item(dest, "receipt.json", (json.dumps(meta, indent=1) + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("skip", type=int)
    p.add_argument("count", type=int)
    p.add_argument("sha256")
    args = p.parse_args()
    snapshot(Path.cwd().resolve(), args.skip, args.count, args.sha256)
