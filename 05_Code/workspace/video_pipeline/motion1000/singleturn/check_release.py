"""CPU-only verification with the same AutoProcessor and loss spans used by the GPU trainer."""

import argparse
import json
import os
from pathlib import Path

import torch
from encode_full import CONTEXT, digest, encode, processor, read, require


def save(path, data):
    if path.is_file():
        require(read(path) == data, "Processor output differs from the pinned receipt")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n")
    tmp.replace(path)


def packed(root, path, expected):
    path = root / path
    require(path.absolute() == path.resolve() and digest(path) == expected, "Changed " + path.name)
    return path


def check_row(row, key, check, parent):
    turns = [r for r in row["turns"] if not r["ignore"]]
    require(
        check["length"] <= CONTEXT
        and check["turns"] == len(row["turns"])
        and check["images"] == len(row["images"])
        and check["supervised"] == len(turns)
        and check["cot"] == sum(t["cot"] for t in turns)
        and check["targets"] == sum(t["targets"] for t in turns)
        and all(t["has_reasoning"] and t["cot"] > 0 for t in turns),
        "Unsupervised example",
    )
    if key == "single":
        start = check["length"] - check["targets"]
        require(
            check["length"] == row["tokens"]
            and not row["images"]
            and check["supervised"] == check["turns"] == 1
            and check["spans"] == [[start, start + check["cot"], check["length"]]],
            "Single-turn loss includes question or missing tokens",
        )
    elif key == "repair":
        require(row["source"] in parent and row["task"] == row["source"] + "@repair", "Orphan repair")
        source = parent[row["source"]]
        require(
            [t["step"] for t in turns] == [p["step"] for p in row["repairs"]]
            and all(t["verdict"] == "accept" for t in turns)
            and check["spans"][-1][2] == check["length"]
            and all(s in source["spans"] for s in check["spans"])
            and check["length"] < source["length"]
            and check["images"] <= source["images"],
            "Mismatched repair labels",
        )


def verify(root):
    info = read(root / "summary.json")
    for path, expected in info["files"].items():
        packed(root, path, expected)
    require(info["model"] == "Qwen3.5-9B" and info["context"] == CONTEXT == 49152, "Unexpected runtime")
    split = {}
    sources = set()
    videos = set()
    other_sources = set()
    with (root / "subjects.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            k = r["task"]
            refs = set(r["source_ids"])
            require(
                k not in split and refs and not refs & sources and r["video_sha256"] not in videos,
                "Repeated video, ID or source",
            )
            split[k] = r["split"]
            sources.update(refs)
            videos.add(r["video_sha256"])
            if split[k] == "validation":
                other_sources.update(refs)
    proc = processor()
    checks = {}
    parent = {}
    for name, parts in (
        ("agent", ("train", "validation", "repair")),
        ("single", ("train", "validation")),
    ):
        folder = root / name
        manifest = read(folder / "manifest.json")
        old = {}
        if name == "agent":
            for filename, expected in manifest["images"].items():
                require(Path(filename).name == filename, "Unsafe image name")
                packed(folder, "images/" + filename, expected)
            old = {
                r["task"]: r
                for r in read(packed(folder, "original_checks.json", manifest["original_checks"]))
            }
            require(len(old) == 1500, "Wrong original receipt count")
        used = set()
        receipt = {}
        for part in parts:
            header = manifest[part]
            require(header == info[name][part], "Changed manifest")
            path = packed(folder, part + ".jsonl", header["sha256"])
            items = []
            ids = set()
            with path.open() as file:
                for line in file:
                    row = json.loads(line)
                    key = row["task"]
                    source = row.get("source", key)
                    phase = "train" if part == "repair" else part
                    require(
                        key not in ids
                        and phase == split[source]
                        and (
                            (phase == "validation")
                            == bool(other_sources.intersection(row["source_ids"]))
                        ),
                        "Wrong partition or duplicate",
                    )
                    ids.add(key)
                    used.update(row["images"])
                    _, check = encode(row, folder, proc)
                    check_row(row, part if part == "repair" else name, check, parent)
                    if key in old:
                        require(check == old.pop(key), "Original labels or input tokens changed")
                    if name == "agent" and part == "train":
                        parent[key] = check
                    items.append(check)
                    if len(items) % 250 == 0:
                        print("checked", name, part, len(items), flush=True)
            require(len(items) == header["rows"] and len(items) > 0, "Wrong count")
            for k in ("targets", "cot", "images", "turns", "supervised"):
                if k in header:
                    require(sum(c[k] for c in items) == header[k], "Inconsistent " + k)
            if name == "single":
                require(
                    sum(c["length"] for c in items) == header["inputs"]
                    and max(c["length"] for c in items) == header["peak"],
                    "Different token sizes",
                )
            out = {
                "rows": len(items),
                "tokens": sum(c["length"] for c in items),
                "peak": max(c["length"] for c in items),
                "sha256": header["sha256"],
                **{
                    k: sum(c[k] for c in items)
                    for k in ("vision_tokens", "targets", "cot", "supervised")
                },
            }
            checks[name + "/" + part] = out
            receipt[part] = {"sha256": header["sha256"], "checks": items}
            print(name, part, json.dumps(out), flush=True)
        require(not old and used == set(manifest.get("images", {})), "Unverified data or orphan image")
        save(folder / "verified.json", receipt)
    results = {
        "summary": digest(root / "summary.json"),
        "encode_full": digest(Path(__import__("encode_full").__file__)),
        "files": {
            k + "/verified.json": digest(root / k / "verified.json") for k in ("single", "agent")
        },
        "checks": checks,
    }
    save(root / "verified.json", results)
    print("VERIFIED", digest(root / "verified.json"), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    verify(args.root.resolve())
