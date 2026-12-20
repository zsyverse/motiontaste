"""Assemble two training streams and a separately masked, overlapping repair subset."""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, sha
from .build import dump, export
from .inspection import reviewed
from .intake import joined, repair_steps
from .prompts import HEADER, STOP
from .targets import questions, select


def line(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def emit(path, obj):
    dump(path, json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return sha(path)


def repair_row(ep, fixes):
    """Mask unrelated turns, and stop after the last real repair, without adding feedback."""
    steps = [x["step"] for x in fixes]
    require(
        steps and steps == sorted(set(steps)) and 1 < steps[0] <= steps[-1] <= len(ep["turns"]),
        "Bad repair index",
    )
    end = steps[-1]
    pieces = ep["text"].split(HEADER)
    text = HEADER.join(pieces[:end] + [pieces[end].partition(STOP)[0] + STOP])
    turns = []
    for t in ep["turns"][:end]:
        if t["step"] in steps:
            require(t["verdict"] == "accept" and not t["ignore"], "Non-accepted repair")
            turns.append(t)
        elif t["ignore"]:
            turns.append(t)
        else:
            turns.append(
                {
                    **{k: v for k, v in t.items() if k not in ("targets", "cot")},
                    "ignore": "repair_context",
                }
            )
    require(
        ep["text"].startswith(text) and text.endswith(STOP) and text.count(HEADER) == end,
        "Future context included",
    )
    return {
        "task": ep["task"] + "@repair",
        "source": ep["task"],
        "source_ids": ep["source_ids"],
        "text": text,
        "turns": turns,
        "images": ep["images"][: text.count("<|image_pad|>")],
        "repairs": fixes,
    }


def agent_export(path, rows):
    summary = Counter()
    masks = Counter()
    ids = set()
    with path.open("x") as out:
        for ep in rows:
            require(ep["task"] not in ids, "Duplicate episode")
            ids.add(ep["task"])
            out.write(line(ep))
            summary["images"] += len(ep["images"])
            summary["turns"] += len(ep["turns"])
            for turn in ep["turns"]:
                if turn["ignore"]:
                    masks[turn["ignore"]] += 1
                else:
                    summary["supervised"] += 1
                    for k in ("targets", "cot"):
                        summary[k] += turn[k]
    return {"rows": len(ids), **summary, "masks": dict(masks), "sha256": sha(path)}


def describe(item, fixes, singles, streams):
    t = item.task
    m = t["meta"]
    details = {}
    for row, outputs, files in singles:
        streams[item.split].append(row)
        details[row["mode"]] = {
            "source": row.get("teacher", {}).get("check", "agent"),
            "answer_sha256": row["answer_sha256"],
            "plan_sha256": row["plan_sha256"],
            "files": outputs,
            "movie": files.get("out/final.mp4") if files else None,
        }
    exact = None
    if "scene" in details and "plan" in details:
        exact = details["scene"]["plan_sha256"] == details["plan"]["files"]["video_plan.json"]
    return {
        "task": item.name,
        "ordinal": item.ordinal,
        "split": item.split,
        "batch": item.batch,
        "source_ids": m["source_ids"],
        "licence_class": m["licence_class"],
        "language": m["language"],
        "video_type": m["video_type"],
        "canvas": t["canvas"],
        "brief": t["prompt"],
        "frames": item.audit["frames"],
        "video_sha256": item.episode["mp4_sha256"],
        "agent_code_sha256": item.episode["code_sha256"],
        "steps": len(item.episode["turns"]),
        "repairs": fixes,
        "single": details,
        "same_plan": exact,
    }


def separate(rows):
    train = rows["train"]
    val = rows["validation"]
    for key in ("task", "ordinal", "source", "prefix_sha256", "answer_sha256"):
        require(
            not {x[key] for x in train}.intersection(x[key] for x in val), "Validation overlap: " + key
        )
    require(
        not {s for x in train for s in x["source_ids"]}.intersection(
            s for x in val for s in x["source_ids"]
        ),
        "Validation source overlap",
    )


def summary(items):
    return {
        "subjects": len(items),
        "frames": sum(x["frames"] for x in items),
        **{
            k: dict(Counter(str(x[k]) for x in items))
            for k in ("licence_class", "language", "batch", "video_type")
        },
        "repair_videos": sum(bool(x["repairs"]) for x in items),
        "repair_steps": sum(len(x["repairs"]) for x in items),
        "matched_plans": sum(x["same_plan"] is True for x in items),
        "independent_plans": sum(x["same_plan"] is False for x in items),
        "missing_plan": sum("plan" not in x["single"] for x in items),
        "missing_scene": sum("scene" not in x["single"] for x in items),
    }


def assemble(root, out, parts, omit=None):
    supplied = questions(root, parts)
    single = out / "single"
    agent = out / "agent"
    images = agent / "images"
    single.mkdir()
    images.mkdir(parents=True)
    excluded = []
    all_items = sorted(
        joined(root, images=images, excluded=excluded, omit=omit), key=lambda item: item.ordinal
    )
    require(len(all_items) == len({s.ordinal for s in all_items}), "Ordinal collision")
    streams = {"train": [], "validation": []}
    trajectories = {"train": [], "validation": [], "repair": []}
    subjects = []
    previous = []
    for s in all_items:
        fixes = list(repair_steps(s.episode, s.audit))
        subjects.append(describe(s, fixes, select(s, supplied), streams))
        trajectories[s.split].append(s.episode)
        if fixes and s.split == "train":
            trajectories["repair"].append(repair_row(s.episode, fixes))
        if s.previous:
            previous.append(s.previous)
    require(
        not supplied and len(previous) == 1500 and len(trajectories["validation"]) == 50,
        "Teacher supplements or split mismatch",
    )
    separate(streams)
    require(
        read(root.parent / "sft1500/pack/manifest.json")["validation"]["rows"]
        == len(streams["validation"])
        == 52,
        "Changed validation count",
    )
    packs = {k: export(single, k, v) for k, v in streams.items()}
    require(
        read(root.parent / "sft1500/pack/manifest.json")["validation"] == packs["validation"],
        "Original questions changed",
    )
    data = {k: agent_export(agent / (k + ".jsonl"), v) for k, v in trajectories.items()}
    observed = {p.name: sha(p) for p in sorted(images.iterdir())}
    require(
        {img for rows in trajectories.values() for ep in rows for img in ep["images"]} == set(observed),
        "Unexpected or missing observation",
    )
    original = emit(agent / "original_checks.json", previous)
    agents = emit(agent / "manifest.json", {**data, "images": observed, "original_checks": original})
    singles = emit(single / "manifest.json", packs)
    dump(out / "subjects.jsonl", "".join(map(line, subjects)))
    dump(out / "excluded.jsonl", "".join(map(line, excluded)))
    manifest = {
        "version": 1,
        "visual_checks": [v for (k, t), v in reviewed(root).items() if k in parts],
        "model": "Qwen3.5-9B",
        "context": 49152,
        "teacher": "deepseek-flash",
        "agent": data,
        "single": packs,
        "image_files": len(observed),
        "split": {k: summary([x for x in subjects if x["split"] == k]) for k in streams},
        "excluded": dict(Counter(x["reason"] for x in excluded)),
        "files": {
            "subjects.jsonl": sha(out / "subjects.jsonl"),
            "excluded.jsonl": sha(out / "excluded.jsonl"),
            "single/manifest.json": singles,
            "agent/manifest.json": agents,
        },
        "batches": {k: sha(root / "checked" / (k + ".json")) for k in parts},
        "prior": sha(root.parent / "view1k_20261220/trajectories.jsonl"),
        "source": read(root / "queues/expansion.json")["sft"],
        "snapshots": {
            str(p.relative_to(root)): sha(p)
            for p in sorted((root / "snapshots").glob("*/*/receipt.json"))
            if not p.parent.name.startswith(".")
        },
    }
    emit(out / "summary.json", manifest)
    print(
        json.dumps(
            {
                "train": manifest["split"]["train"],
                "single": packs["train"],
                "agent": data["train"],
                "excluded": manifest["excluded"],
            }
        ),
        flush=True,
    )
    return manifest


def create(root, dest, parts, omit=None):
    require(
        not dest.exists() and len(parts) == len(set(parts)), "Choose a fresh output and unique parts"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".bundle-") as path:
        out = Path(path) / "content"
        out.mkdir()
        manifest = assemble(root, out, parts, omit)
        out.rename(dest)
    return manifest


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("parts", nargs="*")
    p.add_argument(
        "--omit", type=Path, help="Map of rejected training IDs to processor failure reasons"
    )
    a = p.parse_args()
    create(a.folder, a.destination, a.parts, read(a.omit) if a.omit else None)
