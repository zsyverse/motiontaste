"""Write an anonymized, read-only final charge inventory for a stopped teacher job."""

import fcntl
import hashlib
import json
import sys
from pathlib import Path


def snapshot(folder, name):
    base = folder / "data"
    with (base / "queue.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = (base / "usage.jsonl").read_bytes()
        events = {}
        for row in map(json.loads, raw.splitlines()):
            key = row["id"]
            if row["pending"] and key in events:
                raise ValueError("Duplicate hold")
            if not row["pending"] and (
                key not in events or not events[key]["pending"] or events[key]["task"] != row["task"]
            ):
                raise ValueError("Mismatched call")
            events[key] = {
                k: row.get(k)
                for k in (
                    "task",
                    "pending",
                    "uncertain",
                    "micro_cny",
                    "end",
                    "input",
                    "output",
                    "reasoning",
                    "hit",
                )
            }
        cards = {}
        for f in (base / "cards").glob("*.json"):
            r = json.loads(f.read_bytes())
            if f.stem != r["task"] or f.stem in cards:
                raise ValueError("Bad card")
            cards[f.stem] = bool(r["eligible"])
        attempted = sorted(p.name for p in (base / "videos").iterdir() if p.is_dir())
        if not set(cards).issubset(attempted) or not {x["task"] for x in events.values()}.issubset(
            attempted
        ):
            raise ValueError("Missing attempted task")
        return {
            "batch": name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "calls": list(events.values()),
            "cards": cards,
            "attempted": attempted,
            "unfinished": sorted(set(attempted) - cards.keys()),
            "spent_or_reserved": sum(x["micro_cny"] for x in events.values()),
        }


if __name__ == "__main__":
    print(json.dumps(snapshot(Path.cwd(), sys.argv[1]), separators=(",", ":")))
