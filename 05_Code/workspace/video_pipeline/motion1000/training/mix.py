"""Pack each accepted correction from an independent student brief exactly once."""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from harness import context
from harness.results import FAILURES

from ..rl import episode
from ..singleturn.reader import MotionSFT
from .data import CONTEXT, ENCODER, digest, read, records, require, use_encoder, write
from .lineage import parent_info
from .rollout import folder, task_set, template
from .tasks import REPAIR_SHA256, repair_subjects, short_task


def repair_metadata(data, path, config, accepted):
    """Keep only tasks actually attempted on this S2 run. No reuse of S1/S2 examples."""
    attempted = task_set(data, path, "repair")
    require(
        digest(path) == config["tasks"] and len(attempted) == config["count"],
        "The task list must match the student run",
    )
    ids = {r["task_id"] for r in attempted}
    require(set(accepted) <= ids, "Repair outside the attempted tasks")
    return {s["task"]: s for s in repair_subjects(data) if s["task"] in ids}


def verify_selection(data, root, facts):
    """Recheck the selected briefs before S3, including on resume."""
    rows = list(records(root / "subjects.jsonl"))
    allowed = {s["task"]: s for s in repair_subjects(data)}
    require(
        rows
        and facts.get("bank_sha256") == REPAIR_SHA256
        and facts["counts"] == {"student": len(rows)}
        and len({s["task"] for s in rows}) == len(rows)
        and all(s == allowed.get(s["task"]) for s in rows),
        "Only distinct replayed repairs from the independent bank can enter S3",
    )


def attach(row, sources, dest, hashes):
    names = []
    for path, sha in sources:
        require(path.is_file() and digest(path) == sha, "Changed source image")
        name = sha + path.suffix.lower()
        if name not in hashes:
            shutil.copyfile(path, dest / "images" / name)
            hashes[name] = sha
        names.append(name)
    require(len(names) == len(row["images"]), "Incomplete observations")
    return {**row, "images": names}


def examples(root, accepted, dest, hashes):
    for tid, signature in sorted(accepted.items()):
        d = folder(root, {"task_id": tid})
        require(digest(d / "result.json") == signature, "Repair receipt changed")
        result = read(d / "result.json")
        require(
            result["accepted"] and digest(d / "target.json") == result["target"],
            "Unverified target",
        )
        row = read(d / "target.json")
        turns = row["turns"]
        require(
            row["task"] == tid == result["task"]
            and len(turns) > 1
            and turns[-2]["verdict"] in FAILURES
            and turns[-1]["verdict"] == "accept"
            and not turns[-1]["ignore"]
            and all(t["ignore"] for t in turns[:-1]),
            "Expected exactly one repair target",
        )
        paths = [
            (context.image_path(d / "trace", n.removeprefix("trace/")), result["images"][n])
            for n in row["images"]
        ]
        yield attach(row, paths, dest, hashes)


def pack(root, rows, metadata, hashes, settings):
    use_encoder()
    import encode_full

    dest = root / "agent"
    data = dest / "repair.jsonl"
    checks, ids, counts = [], set(), Counter()
    proc = encode_full.processor()
    with data.open("x") as output, (root / "subjects.jsonl").open("x") as subjects_file:
        for row in rows:
            tid = row["task"]
            require(
                tid in metadata and metadata[tid]["split"] == "train" and tid not in ids,
                "Only distinct training subjects can enter S3",
            )
            initial = template(episode.conversation([], short_task(metadata[tid])))
            require(row["text"].startswith(initial), "Repair belongs to a different prompt")
            _, check = encode_full.encode(row, dest, proc)
            require(check["supervised"] == 1, "Unexpected repair label")
            ids.add(tid)
            counts["student"] += 1
            checks.append(check)
            print(json.dumps({**row, "origin": "student"}, ensure_ascii=False), file=output)
            print(json.dumps(metadata[tid], ensure_ascii=False), file=subjects_file)
    require(counts == Counter(settings["counts"]) and counts["student"], "Missing student targets")
    info = {
        k: sum(c[k] for c in checks)
        for k in ("length", "targets", "cot", "supervised", "vision_tokens", "images")
    }
    info.update(
        rows=len(ids), videos=len(ids), peak=max(c["length"] for c in checks), sha256=digest(data)
    )
    write(dest / "manifest.json", {"repair": info, "images": hashes})
    write(dest / "verified.json", {"repair": {"sha256": info["sha256"], "checks": checks}})
    write(
        root / "summary.json",
        {
            "model": "Qwen3.5-9B",
            "context": CONTEXT,
            "files": {n: digest(root / n) for n in ("subjects.jsonl", "agent/manifest.json")},
            "agent": {"repair": info},
        },
    )
    write(
        root / "verified.json",
        {
            "summary": digest(root / "summary.json"),
            "files": {"agent/verified.json": digest(dest / "verified.json")},
            "encode_full": digest(ENCODER / "encode_full.py"),
        },
    )
    write(root / "mix.json", {**settings, "receipt": digest(root / "verified.json")})
    dataset = MotionSFT(root, "agent", "repair")
    for i in sorted({0, len(dataset) - 1}):
        dataset[i]
    return info


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "checkpoint", "tasks", "repairs", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument(
        "--approved", type=Path, help="Optional text file of reviewed task IDs, one per line"
    )
    args = p.parse_args()
    parent_info(args.checkpoint, "agent")
    parent = digest(args.checkpoint / "complete.json")
    config = read(args.repairs / "config.json")
    summary = read(args.repairs / "summary.json")
    require(
        config["purpose"] == "repair"
        and config.get("bank_sha256") == REPAIR_SHA256
        and config["parent"] == parent
        and summary["config"] == digest(args.repairs / "config.json"),
        "Wrong S2 repair batch",
    )
    accepted = summary["accepted"]
    metadata = repair_metadata(args.data, args.tasks, config, accepted)
    if args.approved:
        approved = set(args.approved.read_text().splitlines())
        require(approved <= accepted.keys(), "Only verified students may be approved")
        accepted = {k: accepted[k] for k in sorted(approved)}
    require(accepted, "No replay-verified student repairs")
    settings = {
        "parent": parent,
        "teacher": config["teacher"],
        "bank_sha256": REPAIR_SHA256,
        "tasks_sha256": config["tasks"],
        "attempts": config["count"],
        "counts": {"student": len(accepted)},
        "source": digest(args.repairs / "summary.json"),
        "approved": digest(args.approved) if args.approved else None,
    }
    out = args.out.resolve()
    require(not out.exists(), "Choose a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "checked"
        dest = root / "agent"
        (dest / "images").mkdir(parents=True)
        hashes = {}
        rows = examples(args.repairs, accepted, dest, hashes)
        info = pack(root, rows, metadata, hashes, settings)
        verify_selection(args.data, root, settings)
        root.rename(out)
    print(json.dumps({"counts": settings["counts"], "data": info}))


if __name__ == "__main__":
    main()
