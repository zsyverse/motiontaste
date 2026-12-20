"""CPU encoding shared by the pack validator and full-conversation GPU trainer."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from PIL import Image
from qwen_check import EXPECTED, log, require
from transformers import AutoProcessor

HEADER = "<|im_start|>assistant\n<think>\n"
STOP = "<|im_end|>\n"
CONTEXT = 49152


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def processor():
    base = Path(os.environ["QWEN_BASE"])
    for file, expected in EXPECTED.items():
        require(digest(base / file) == expected, "Unexpected Qwen base file " + file)
    return AutoProcessor.from_pretrained(base, local_files_only=True)


def load_shard(folder):
    manifest = read(folder / "manifest.json")
    source = folder / "episodes.jsonl"
    require(
        digest(source) == manifest["episodes_sha256"]
        and digest(folder / "audit.jsonl") == manifest["audit_sha256"],
        "Changed episode or audit",
    )
    for filename, sha in manifest["images"].items():
        require(
            Path(filename).name == filename and digest(folder / "images" / filename) == sha, "Bad image"
        )
    records = [json.loads(line) for line in source.read_text().splitlines()]
    ids = [r["task"] for r in records]
    require(
        ids == manifest["tasks"]
        and len(set(ids)) == len(ids) == manifest["last"] - manifest["first"] + 1,
        "Wrong video count",
    )
    require(
        {name for r in records for name in r["images"]} == set(manifest["images"]),
        "Image list mismatch",
    )
    return records, manifest


def encode(row, folder, proc):
    tok = proc.tokenizer
    images = []
    for name in row["images"]:
        with Image.open(folder / "images" / name) as im:
            images.append(im.convert("RGB"))
    text = row["text"]
    params = {"text": [text], "return_tensors": "pt", "add_special_tokens": False}
    if images:
        params["images"] = images
    inputs = proc(**params)
    ids = inputs.input_ids
    x = {"input_ids": ids}
    image_tok = tok.convert_tokens_to_ids("<|image_pad|>")
    patches = int((ids == image_tok).sum())
    if images:
        grid = inputs.image_grid_thw
        require(
            image_tok == 248056
            and grid.shape == (len(images), 3)
            and int(grid.prod(dim=-1).sum()) == inputs.pixel_values.size(0) == patches * 4,
            "Bad visual grid",
        )
        x.update(
            pixel_values=inputs.pixel_values,
            image_grid_thw=grid,
            mm_token_type_ids=(ids == image_tok).int(),
        )
    require(text.count("<|image_pad|>") == len(images) and patches >= len(images), "Wrong image count")
    sequence = ids[0].tolist()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    think_end = tok.convert_tokens_to_ids("</think>")
    call = tok.convert_tokens_to_ids("<tool_call>")
    boundaries = [i for i, t in enumerate(sequence) if t == end]
    pieces = text.split(HEADER)
    require(
        len(pieces) == len(row["turns"]) + 1 and text.count(STOP) == len(boundaries),
        "Bad chat structure",
    )
    cursor = pieces[0].count(STOP)
    spans = []
    for turn, body in zip(row["turns"], pieces[1:], strict=True):
        part, sep, _ = body.partition(STOP)
        require(sep and cursor < len(boundaries), "No message boundary")
        last = boundaries[cursor] + 2
        cursor += body.count(STOP)
        if turn["ignore"]:
            continue
        target = tok.encode(part + STOP, add_special_tokens=False)
        start = last - len(target)
        require(
            turn["verdict"] in {"accept", "partial", "finish", "view"}
            and turn["has_reasoning"]
            and target.count(think_end) == 1
            and len(target) == turn["targets"]
            and target[-2] == end
            and 0 < turn["cot"] == target.index(think_end) < target.index(call)
            and image_tok not in target
            and sequence[start:last] == target,
            f"Wrong labels for {row['task']}/{turn['step']}",
        )
        require(start > 0 and (not spans or start > spans[-1][-1]), "Overlapping supervision")
        spans.append([start, start + turn["cot"], last])
    require(spans and cursor == len(boundaries), "Missing or extra turns")
    require(
        len(sequence) <= CONTEXT, f"Full video {row['task']} has {len(sequence)} tokens; no truncation"
    )
    check = {
        "task": row["task"],
        "length": len(sequence),
        "images": len(images),
        "vision_tokens": patches,
        "turns": len(row["turns"]),
        "supervised": len(spans),
        "spans": spans,
        "cot": sum(b - a for a, b, c in spans),
        "targets": sum(c - a for a, b, c in spans),
        "input_sha256": hashlib.sha256(ids.long().numpy().tobytes()).hexdigest(),
    }
    return x, check


def validate(folder):
    items, manifest = load_shard(folder)
    proc = processor()
    checks = []
    for row in items:
        _, check = encode(row, folder, proc)
        checks.append(check)
    summary = {
        key: sum(c[key] for c in checks)
        for key in ("images", "vision_tokens", "turns", "supervised", "cot", "targets")
    }
    summary.update(
        first=manifest["first"],
        last=manifest["last"],
        size=len(items),
        peak=max(c["length"] for c in checks),
        labels_peak=max(c["targets"] for c in checks),
        sha256=manifest["episodes_sha256"],
    )
    report = folder / "verified.json"
    data = {"summary": summary, "checks": checks}
    if report.exists():
        require(read(report) == data, "Changed processor encoding")
    else:
        report.write_text(json.dumps(data, indent=1))
    log(phase="verified_conversations", **summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    torch.set_num_threads(2)
    validate(p.parse_args().folder)
