"""CPU validation and exact per-example masking for the independent single-turn runs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from encode_full import HEADER, STOP, digest, encode, processor, read, require
from full_model import atomic_json

MODES = {"mixed": ("plan", "scene"), "code": ("scene",), "direct": ("direct",)}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_rows(folder, stem):
    meta = read(folder / "manifest.json")[stem]
    path = folder / (stem + ".jsonl")
    require(digest(path) == meta["sha256"], "Single-turn data changed")
    data = [json.loads(line) for line in path.read_text().splitlines()]
    require(len(data) == len({r["task"] for r in data}) == meta["rows"], "Duplicate example")
    require(len({r["source"] for r in data}) == meta["videos"], "Wrong number of training briefs")
    return data, meta


def validate(folder, reference):
    proc = processor()
    all_sources = set()
    checked = {}
    for stem, cohort in (("train", "train"), ("validation", "heldout")):
        rows, meta = load_rows(folder, stem)
        partition = reference[cohort]
        checks = []
        sources = set()
        for row in rows:
            i = row["ordinal"] - partition["first"]
            require(
                0 <= i < len(partition["tasks"]) and partition["tasks"][i] == row["source"],
                "Split mismatch",
            )
            require(
                row["task"] == row["source"] + "@" + row["mode"] and row["source_ids"],
                "Wrong sample ID",
            )
            sources.update(row["source_ids"])
            prefix, sep, answer = row["text"].partition(HEADER)
            prefix += sep
            require(
                sep
                and row["text"].count(HEADER) == 1
                and row["text"].count(STOP) == 3
                and row["text"].count("<|im_start|>") == 3
                and "<tool_response>" not in prefix
                and hashlib.sha256(prefix.encode()).hexdigest() == row["prefix_sha256"]
                and hashlib.sha256(answer.encode()).hexdigest() == row["answer_sha256"]
                and answer.endswith(STOP)
                and answer.count("<tool_call>") == 1
                and "<function=write>" in answer
                and (row["mode"] == "scene") == bool(row["plan_sha256"]),
                "Broken input or target",
            )
            _, check = encode(row, folder, proc)
            require(
                check["length"] == row["tokens"]
                and check["images"] == 0
                and check["turns"] == check["supervised"] == 1
                and check["spans"]
                == [
                    [
                        check["length"] - check["targets"],
                        check["length"] - check["targets"] + check["cot"],
                        check["length"],
                    ]
                ],
                "Expected a single intact assistant span",
            )
            checks.append(check)
        require(not sources & all_sources, "Shared sources")
        all_sources |= sources
        for key in ("targets", "cot"):
            require(sum(c[key] for c in checks) == meta[key], "Wrong total " + key)
        require(
            sum(c["length"] for c in checks) == meta["inputs"]
            and max(c["length"] for c in checks) == meta["peak"],
            "Wrong lengths",
        )
        checked[stem] = {"sha256": meta["sha256"], "checks": checks}
        print(json.dumps({"verified": stem, **meta}), flush=True)
    receipt = folder / "verified.json"
    if receipt.exists():
        require(read(receipt) == checked, "Changed processor output")
    else:
        atomic_json(receipt, checked)


def examples(folder, stem, modes):
    rows, meta = load_rows(folder, stem)
    checked = read(folder / "verified.json")[stem]
    require(meta["sha256"] == checked["sha256"], "Unverified examples")
    selected = []
    for row, check in zip(rows, checked["checks"], strict=True):
        require(check["task"] == row["task"], "Mismatched receipt")
        if row["mode"] in modes:
            selected.append((folder, row, check))
    require(selected and set(modes) == {r["mode"] for _, r, _ in selected}, "Missing task type")
    manifest = {
        "tasks": [r["task"] for _, r, _ in selected],
        "rows": len(selected),
        "videos": len({r["source"] for _, r, _ in selected}),
        "modes": list(modes),
        "pack": meta["sha256"],
        "peak": max(c["length"] for _, _, c in selected),
        "inputs": sum(c["length"] for _, _, c in selected),
        **{k: sum(c[k] for _, _, c in selected) for k in ("targets", "cot")},
        "masked_sequences": fingerprint([c for _, _, c in selected]),
    }
    manifest["sha256"] = fingerprint(manifest)
    return selected, manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack", type=Path)
    ap.add_argument("cohorts", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    validate(args.pack, read(args.cohorts))
