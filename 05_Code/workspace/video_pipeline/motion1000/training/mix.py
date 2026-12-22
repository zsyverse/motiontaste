"""Pack replayed student repairs, teacher corrections and ordinary trajectories ending promptly."""

import argparse
import json
import math
import os
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from harness import context
from harness.results import FAILURES

from ..singleturn.reader import MotionSFT
from .data import CONTEXT, ENCODER, digest, load, read, require, use_encoder, write
from .lineage import parent_info
from .rollout import folder
from .tasks import subjects


def teacher_index(turns):
    for i, t in enumerate(turns):
        if (
            i
            and turns[i - 1]["verdict"] in FAILURES
            and t["verdict"] == "accept"
            and not t["ignore"]
            and set(t["kind"].split("+")) <= {"edit", "write"}
        ):
            return i
    return None


def prefix(row, index):
    """Keep everything seen before the teacher action. Exclude later messages and images."""
    use_encoder()
    from encode_full import HEADER, STOP

    require(index is not None and teacher_index(row["turns"]) == index, "Not an immediate recovery")
    pieces = row["text"].split(HEADER)
    first, sep, _ = pieces[index + 1].partition(STOP)
    require(sep, "Incomplete assistant turn")
    text = HEADER.join([*pieces[: index + 1], first + sep])
    turns = [dict(t, ignore="teacher_history") for t in row["turns"][:index]]
    return {
        "task": row["task"],
        "text": text,
        "images": row["images"][: text.count("<|image_pad|>")],
        "turns": [*turns, row["turns"][index]],
    }


def pools(dataset, exclude):
    teacher, regular = [], []
    for i in range(len(dataset)):
        row = dataset.row(i)
        if row["task"] in exclude:
            continue
        turns = row["turns"]
        index = teacher_index(turns)
        if index is not None:
            teacher.append((i, index))
        elif (
            len(turns) >= 2
            and [t["verdict"] for t in turns[-2:]] == ["accept", "finish"]
            and all(not t["ignore"] for t in turns)
        ):
            regular.append(i)
    return teacher, regular


def choose(dataset, accepted, seed):
    teacher, regular = pools(dataset, set(accepted))
    rng = random.Random(seed)
    # By row, approximately 7:3 among repairs. Ordinary trajectories are a quarter of the final set.
    n = len(accepted)
    corrections = rng.sample(teacher, min(len(teacher), round(3 * n / 7)))
    controls = rng.sample(regular, min(len(regular), math.ceil((n + len(corrections)) / 3)))
    return (
        corrections,
        controls,
        {"student": n, "teacher": len(corrections), "regular": len(controls)},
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


def examples(root, dataset, selected, accepted, dest, hashes):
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
        yield "student", attach(row, paths, dest, hashes)
    teacher, regular, _ = selected
    for i, j in [*teacher, *((i, None) for i in regular)]:
        row = dataset.row(i)
        if j is not None:
            row = prefix(row, j)
        paths = [(dataset.folder / "images" / n, dataset.hashes[n]) for n in row["images"]]
        yield "regular" if j is None else "teacher", attach(row, paths, dest, hashes)


def pack(root, rows, metadata, hashes, settings):
    use_encoder()
    import encode_full

    dest = root / "agent"
    data = dest / "repair.jsonl"
    checks, ids, counts = [], set(), Counter()
    proc = encode_full.processor()
    with data.open("x") as output, (root / "subjects.jsonl").open("x") as subjects_file:
        for kind, row in rows:
            tid = row["task"]
            require(
                tid in metadata and metadata[tid]["split"] == "train" and tid not in ids,
                "Only distinct training subjects can enter S3",
            )
            _, check = encode_full.encode(row, dest, proc)
            require(kind == "regular" or check["supervised"] == 1, "Unexpected repair label")
            ids.add(tid)
            counts[kind] += 1
            checks.append(check)
            print(json.dumps({**row, "origin": kind}, ensure_ascii=False), file=output)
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
    for field in ("data", "checkpoint", "repairs", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--seed", type=int, default=1217)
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
        and config["parent"] == parent
        and summary["config"] == digest(args.repairs / "config.json"),
        "Wrong S2 repair batch",
    )
    accepted = summary["accepted"]
    if args.approved:
        approved = set(args.approved.read_text().splitlines())
        require(approved <= accepted.keys(), "Only verified students may be approved")
        accepted = {k: accepted[k] for k in sorted(approved)}
    require(accepted, "No replay-verified student repairs")
    dataset = load(args.data, "agent")
    metadata = {t["task"]: t for t in subjects(args.data, "agent")}
    selected = choose(dataset, accepted, args.seed)
    settings = {
        "parent": parent,
        "teacher": config["teacher"],
        "seed": args.seed,
        "counts": selected[-1],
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
        rows = examples(args.repairs, dataset, selected, accepted, dest, hashes)
        info = pack(root, rows, metadata, hashes, settings)
        root.rename(out)
    print(json.dumps({"counts": settings["counts"], "data": info}))


if __name__ == "__main__":
    main()
