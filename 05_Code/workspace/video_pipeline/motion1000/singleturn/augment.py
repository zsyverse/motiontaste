"""Prepare new, non-overlapping teacher questions from approved training trajectories."""

import argparse
import random
import sqlite3
from collections import Counter
from pathlib import Path

from posttraining.files import require

from .fill_gaps import plan_file, queue
from .intake import joined
from .single_response import content_hash, fingerprint
from .targets import questions, select
from .teacher import payload

STYLES = {
    "plan": ["outline", "layout", "rowplan", "planner"],
    "scene": ["implementation", "readable", "final-write"],
    "direct": ["precision", "grid", "studio", "final-write"],
}


def derive(subject, available, mode, style, limit=None):
    require(
        subject.split == "train" and mode in STYLES and style in STYLES[mode], "Ineligible question"
    )
    if mode in available or (mode == "scene" and "plan" not in available):
        return
    row = {
        "uid": f"extra-{style}-{mode}-{subject.name}",
        "task": subject.task,
        "ordinal": subject.ordinal,
        "mode": mode,
        "style": style,
    }
    if mode == "plan":
        row["limit"] = 6144 if style != "rowplan" else 12288
    if mode == "scene":
        row["plan"] = plan_file(available["plan"])
        row["plan_sha256"] = content_hash(row["plan"])
        if style == "readable":
            row["focus"] = "timing"
    if limit:
        row["limit"] = limit
    return row


def prepare(root, name, mode, style, parts, cohort, count=0, limit=None):
    approved = questions(root, parts)
    db = sqlite3.connect((root / "receipts.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    known = {ph for (ph,) in db.execute("select prompt from calls")}
    submitted = {uid for (uid,) in db.execute("select uid from calls")}
    seen = Counter()
    todo = []
    for item in joined(root):
        candidates = {r["mode"]: r for r, _, _ in select(item, approved)}
        if (
            item.split != "train"
            or (cohort == "original" and item.ordinal > 1500)
            or (cohort == "new" and item.ordinal <= 1500)
        ):
            continue
        row = derive(item, candidates, mode, style, limit)
        if not row:
            seen["present_or_needs_plan"] += 1
            continue
        key = fingerprint(payload(row))
        if row["uid"] in submitted or key in known:
            seen["attempted"] += 1
            continue
        known.add(key)
        todo.append(row)
    db.close()
    require(not approved, "Unrecognised single-turn supplement")
    random.Random(1217).shuffle(todo)
    todo.sort(key=lambda r: r["task"]["meta"]["licence_class"] != "open")
    print("remaining", len(todo), "skipped", dict(seen))
    if todo:
        queue(root, name, todo[:count] if count else todo)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("mode", choices=STYLES)
    p.add_argument("style")
    p.add_argument("parts", nargs="+")
    p.add_argument("--cohort", choices=["all", "original", "new"], default="new")
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    prepare(a.root, a.name, a.mode, a.style, a.parts, a.cohort, a.count, a.limit)
