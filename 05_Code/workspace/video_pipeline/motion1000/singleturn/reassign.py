"""Allocate unstarted source groups after a producer stops. Do not replay its partial bills."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from posttraining.files import require

from ..choose import canon
from ..view1k.pack import read, rows, sha
from .build import dump
from .expansion import classify, parents


def allocate(root, name, previous, count):
    source = root.parent / "sft_remaining/queue.jsonl"
    require(sha(source) == read(root / "queues/expansion.json")["parent"], "Changed task pool")
    pool = {t["task_id"]: t for t in rows(source)}
    used = set()
    for previous_name in previous:
        bill = root / "billing" / (previous_name + ".json")
        if bill.exists():
            m = read(bill)
            require(
                m["batch"] == previous_name
                and m["calls"]
                and m["spent_or_reserved"] == sum(c["micro_cny"] for c in m["calls"]),
                "Charge mismatch",
            )
            attempted = set(m["attempted"])
            require(
                {c["task"] for c in m["calls"]}.issubset(attempted) and set(m["cards"]) <= attempted,
                "Unknown producer task",
            )
        else:
            p = root / "queues" / (previous_name + ".jsonl")
            attempted = {t["task_id"] for t in rows(p)}
        require(attempted and attempted <= pool.keys(), "Missing producer queue")
        used.update(attempted)
    ids, sources, prompts = parents(root)

    def exclude(t):
        ids.add(t["task_id"])
        sources.update(t["meta"]["source_ids"])
        prompts.add(canon(t["prompt"]))

    for k in used:
        exclude(pool[k])
    todo = []
    for tid, t in pool.items():
        if (
            tid in ids
            or classify(t)
            or set(t["meta"]["source_ids"]) & sources
            or canon(t["prompt"]) in prompts
        ):
            continue
        if re.search(
            r"(?i)\b(?:actor|public figure|famous athlete|franchise|ransomware|bypass|private key|factorisation|prime factors|malware|microbe|embryo|cultivation|viral vector|pathogen)\b",
            t["prompt"],
        ):
            continue
        exclude(t)
        todo.append(t)
    random.Random(1217).shuffle(todo)
    todo.sort(key=lambda t: t["meta"]["licence_class"] != "open")
    print("available", len(todo), "selected", Counter(t["meta"]["licence_class"] for t in todo[:count]))
    chosen = todo[:count]
    require(chosen and 0 < count <= 1500, "Empty or oversized allocation")
    dst = root / "queues" / (name + ".jsonl")
    data = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in chosen)
    dump(dst, data)
    print(name, len(chosen), sha(dst))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("count", type=int)
    p.add_argument("previous", nargs="+")
    a = p.parse_args()
    allocate(a.root, a.name, a.previous, a.count)
