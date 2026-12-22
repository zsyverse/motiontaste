"""Verify and unpack the frozen two-stream SFT release. Execute only repository code."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from ..singleturn.reader import MotionSFT

ARCHIVES = {
    "single": "159e31e3df6ae99e56b3acc76c4bd52da9914a3303fb8bb4108eef3c5a0f2870",
    "agent": "1e714727834cbaa048852e00fb64a7c65ba0ac00208e707df59995a93b6906b5",
}
RECEIPTS = {
    "single": "59dac02cd2a3453c9d91fbe69e26bcbef2e667e3edde019745835041d1a6d97a",
    "agent": "e492e38056aeecbd65179f2b59e4ff62d196c3da426208fc8b2b51c76c232ab3",
}
STREAMS = tuple(ARCHIVES)
CONTEXT = 49152
ROOT = Path(__file__).resolve().parents[2]
ENCODER = ROOT / "motion1000/view1k"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(prompt):
    return re.sub("[^a-z0-9一-鿿]", "", prompt.casefold())


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def use_encoder():
    # The archived reader also runs as a standalone script. Pin its two flat imports
    # to the checked-in copies, never to a module unpacked from a data directory.
    if str(ENCODER) not in sys.path:
        sys.path.insert(0, str(ENCODER))
    for name in ("qwen_check", "encode_full"):
        if name in sys.modules:
            path = Path(sys.modules[name].__file__).resolve()
            require(path == ENCODER / (name + ".py"), f"Conflicting module {name}")


def load(root, stream, split="train", **selection):
    use_encoder()
    require(digest(root / stream / "verified.json") == RECEIPTS[stream], "Wrong release receipt")
    return MotionSFT(root / stream, stream, split=split, **selection)


def unpack(path, dest, stream):
    """Verify the archive before reading it. Do not extract its Python runtime."""
    require(
        digest(path) == ARCHIVES[stream], f"Unexpected {stream}.zip. Check the release revision."
    )
    with zipfile.ZipFile(path) as archive:
        allowed = {"summary.json", "verified.json", "subjects.jsonl"}
        allowed.update(
            f"{stream}/{s}"
            for s in ("manifest.json", "verified.json", "train.jsonl", "validation.jsonl")
        )
        for item in archive.infolist():
            name = item.filename
            if name.startswith("runtime/"):
                continue
            require(
                name in allowed
                or re.fullmatch(r"agent/images/[a-zA-Z0-9_.-]+\.(?:png|jpg|jpeg|webp)", name),
                f"Unexpected entry {name}",
            )
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def subject_keys(rows):
    ids, refs, prompts = set(), set(), set()
    for row in rows:
        key, prompt = row["task"], canonical(row["brief"])
        require(key and key not in ids and prompt, "Empty or duplicate subject")
        ids.add(key)
        refs.update(row["source_ids"])
        prompts.add(prompt)
    return ids, refs, prompts


def disjoint(left, right, scope):
    for key, x, y in zip(("task", "source", "prompt"), left, right, strict=True):
        require(not x & y, f"{scope} overlap in {key} ({len(x & y)})")


def audit(root, *, encode="none"):
    result = {}
    keys = {}
    for name in STREAMS:
        folder = root / name
        subjects = list(records(folder / "subjects.jsonl"))
        summary = read(folder / "summary.json")[name]
        verified = read(folder / name / "verified.json")
        result[name] = {}
        for split in ("train", "validation"):
            ds = load(root, name, split)
            rows = [x for x in subjects if x["split"] == split]
            keys[name, split] = subject_keys(rows)
            checks = verified[split]["checks"]
            spec = summary[split]
            require(
                len(rows) == spec["videos"] and len(ds) == len(checks) == spec["rows"],
                f"Incorrect {name}/{split} counts",
            )
            require(name != "agent" or len(ds) == len(rows), "Expected whole videos")
            seen = set()
            for row, check in zip(records(ds.path), checks, strict=True):
                tid = row.get("source", row["task"])
                require(tid in keys[name, split][0], "Unknown subject or wrong split")
                require(name != "agent" or tid not in seen, "More than one trajectory for a video")
                seen.add(tid)
                spans = check["spans"]
                turns = row["turns"]
                require(
                    0 < check["cot"] < check["targets"] < check["length"] <= CONTEXT
                    and len(row["images"]) == check["images"]
                    and len(turns) == check["turns"]
                    and len(spans) == check["supervised"] == sum(not t["ignore"] for t in turns)
                    and all(0 < a < b < c <= check["length"] for a, b, c in spans)
                    and all(u[2] <= v[0] for u, v in zip(spans, spans[1:], strict=False))
                    and sum(b - a for a, b, _ in spans) == check["cot"]
                    and sum(c - a for a, _, c in spans) == check["targets"],
                    f"Invalid supervision in {name}/{split}",
                )
            require(seen == keys[name, split][0], "Subject without training row")
            require(
                ds.labels == spec["targets"] and ds.reasoning == spec["cot"], "Bad target totals"
            )
            peak = max(range(len(ds)), key=lambda i: checks[i]["length"])
            require(checks[peak]["length"] == spec["peak"], "Wrong context maximum")
            if encode != "none":
                indices = range(len(ds)) if encode == "all" else sorted({0, len(ds) - 1, peak})
                for i in indices:
                    ds[i]  # Rebuild image features, token IDs and the exact assistant-only mask.
            result[name][split] = spec
            print(
                name,
                split,
                "rows",
                len(ds),
                "subjects",
                len(rows),
                "peak",
                spec["peak"],
                flush=True,
            )
    disjoint(keys["single", "train"], keys["agent", "train"], "single/agent training")
    for x in STREAMS:
        for y in STREAMS:
            disjoint(keys[x, "train"], keys[y, "validation"], "training/validation")
    return {
        "archives": ARCHIVES,
        "checks": result,
        "encode": encode,
        "unique_train": sum(len(keys[k, "train"][0]) for k in STREAMS),
        "unique_validation": len(keys["single", "validation"][0] | keys["agent", "validation"][0]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, help="Directory containing single.zip and agent.zip")
    p.add_argument(
        "--data", type=Path, required=True, help="New unpack directory or checked release"
    )
    p.add_argument("--encode", choices=("none", "sample", "all"), default="sample")
    args = p.parse_args()
    os.umask(0o077)
    root = args.data.resolve()
    if args.archives:
        require(not root.exists(), "Use a new directory or omit --archives for a read-only check")
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as temp:
            dest = Path(temp) / "checked"
            for s in STREAMS:
                unpack(args.archives / f"{s}.zip", dest / s, s)
            info = audit(dest, encode=args.encode)
            write(dest / "audit.json", info)
            dest.rename(root)
    else:
        info = audit(root, encode=args.encode)
        frozen = read(root / "audit.json")
        require(frozen | {"encode": args.encode} == info, "Audit changed")
    print("Unique train/validation:", info["unique_train"], info["unique_validation"])


if __name__ == "__main__":
    main()
