"""Reconcile immutable teacher records, preserving the original video-level split."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from posttraining.files import require

from ..choose import canon
from ..view1k.pack import read, rows, sha, supervises_scene
from .eligible import Split, groups, original, stash
from .expansion import classify, parents
from .motion_audit import recover
from .prompts import CODE, HEADER, PLAN, STOP
from .single_response import content_hash


@dataclass(frozen=True)
class Subject:
    ordinal: int
    task: dict
    batch: str
    episode: dict
    audit: dict
    single: list
    previous: dict | None = None

    @property
    def split(self):
        return "validation" if 501 <= self.ordinal <= 550 else "train"

    @property
    def name(self):
        return self.task["task_id"]


def repair_steps(episode, audit):
    """An accepted code change immediately following visible failure feedback."""
    previous = None
    for i, (turn, proof) in enumerate(zip(episode["turns"], audit["decisions"], strict=True), 1):
        require(
            turn["step"] == proof["step"] == i
            and proof["previous"] == previous
            and all(turn[k] == proof[k] for k in ("kind", "verdict", "has_reasoning"))
            and (
                turn["ignore"] == proof["context_only"]
                or (turn["ignore"] == "long" and proof["saved"] and not proof["context_only"])
            ),
            "Changed action or feedback order",
        )
        if not turn["ignore"]:
            require(
                proof["saved"]
                and turn["has_reasoning"]
                and 0 < turn["cot"] < turn["targets"]
                and turn["verdict"] in {"partial", "accept", "finish", "view"},
                "Ill-formed supervision",
            )
        if (
            previous in {"review", "failed", "error", "reject"}
            and proof["feedback_visible"]
            and supervises_scene(turn)
            and turn["verdict"] == "accept"
        ):
            yield {
                "step": i,
                "after": previous,
                "kind": turn["kind"],
                "targets": turn["targets"],
                "cot": turn["cot"],
            }
        previous = turn["verdict"]


def check(item):
    ep = item.episode
    require(
        ep["task"] == item.name == item.audit["task"]
        and ep["source_ids"] == item.task["meta"]["source_ids"]
        and ep["prompt_sha256"] == content_hash(item.task["prompt"].strip().casefold())
        and ep["mp4_sha256"] == item.audit["mp4_sha256"]
        and item.audit["frames"] == item.task["canvas"]["durationInFrames"]
        and item.audit["decoded_again"]
        and ep["turns"][-1]["verdict"] == "finish"
        and ep["text"].endswith(STOP)
        and ep["text"].count(HEADER) == len(ep["turns"]) == item.audit["steps"]
        and ep["text"].count("<|image_pad|>") == len(ep["images"])
        and any(map(supervises_scene, ep["turns"])),
        "Not a complete verified video",
    )
    list(repair_steps(ep, item.audit))
    final = recover(ep)
    require({PLAN, *CODE} <= final.keys(), "Incomplete final workspace replay")
    for row in item.single:
        step = row["source_step"]
        require(1 <= step <= 2 and not ep["turns"][step - 1]["ignore"], "Masked source")
        response = ep["text"].split(HEADER)[step].partition(STOP)[0] + STOP
        require(
            row["source"] == item.name
            and row["source_ids"] == ep["source_ids"]
            and row["ordinal"] == item.ordinal
            and row["text"].partition(HEADER)[2] == response
            and row["answer_sha256"] == content_hash(response),
            "Teacher response changed",
        )
    return item


def initial(root, images):
    source = root.parent / "view1k_20261220"
    singles = root.parent / "sft1500/pack"
    ref = read(singles / "manifest.json")
    master = source / "trajectories.jsonl"
    require(
        sha(master) == read(source / "verification/master.json")["sha256"] == ref["parent_sha256"],
        "Changed master",
    )
    index = {}
    for split in ("train", "validation"):
        file = singles / (split + ".jsonl")
        require(sha(file) == ref[split]["sha256"], "Changed initial pack")
        for row in rows(file):
            require((501 <= row["ordinal"] <= 550) == (split == "validation"), "Changed split")
            index.setdefault(row["source"], []).append(row)
    for raw, (n, ep, receipt, audit) in zip(rows(master), original(source, images), strict=True):
        task = raw["task"]
        require(
            raw["task_id"] == receipt["task"] == task["task_id"]
            and n == raw["ordinal"]
            and raw["steps"] == ep["turns"]
            and raw["video_sha256"] == ep["mp4_sha256"]
            and raw["qwen_tokens"] == receipt["length"] <= 49152
            and raw["target_labels"] == receipt["targets"]
            and raw["cot_labels"] == receipt["cot"]
            and raw["verified_frames"] == audit["frames"],
            "Old label drift",
        )
        yield check(Subject(n, task, "base1500", ep, audit, index.pop(raw["task_id"], []), receipt))
    require(not index, "Missing original trajectory")


def joined(root, *, images=None, excluded=None, omit=None):
    split = Split(set())
    for item in initial(root, images):
        require(not split.reserve(item.task, item.episode), "Original split has a duplicate")
        yield item
    # A task's ordinal does not change when new snapshots arrive.
    queue = root.parent / "sft_remaining/queue.jsonl"
    require(read(root / "queues/expansion.json")["parent"] == sha(queue), "Changed expansion inventory")
    pos = {t["task_id"]: (i, t) for i, t in enumerate(rows(queue), 1501)}
    ids, refs, keys = parents(root)
    for batch, t, data, part in groups(root):
        tid = t["task_id"]
        n, source = pos[tid]
        require(t == source, "Mismatched original brief")
        reason = None
        if tid in ids or set(t["meta"]["source_ids"]) & refs or canon(t["prompt"]) in keys:
            reason = "reserved_source"
        if omit and tid in omit:
            reason = omit[tid]
        reason = reason or classify(t) or split.reserve(t, data["episode"])
        if reason:
            if excluded is not None:
                excluded.append({"task": tid, "ordinal": n, "from": batch, "reason": reason})
            continue
        ep = data["episode"]
        item = Subject(n, t, batch, ep, data["audit"], [{**r, "ordinal": n} for r in data["single"]])
        if images is not None:
            for name in set(ep["images"]):
                path = part / "images" / name
                stash(images, name, path.read_bytes(), sha(path))
        yield check(item)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    dropped = []
    keep = Counter()
    for item in joined(args.root, excluded=dropped):
        keep[item.batch] += 1
        keep[item.split] += 1
        keep["frames"] += item.audit["frames"]
        keep["single"] += len(item.single)
        keep["repairs"] += len(list(repair_steps(item.episode, item.audit)))
    print(json.dumps({"verified": keep, "excluded": Counter(x["reason"] for x in dropped)}))
