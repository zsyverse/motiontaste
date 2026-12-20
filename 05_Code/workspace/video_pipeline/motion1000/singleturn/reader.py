"""Read a checked release one complete, unpadded Qwen example at a time.

No model download, no generation, no execution of the target code. Use a local
QWEN_BASE and loop over batch(i) or use a DataLoader with batch_size=None.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def checked_json(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Changed file: {path.name}")
    return json.loads(raw)


class MotionSFT:
    """Each item is a batch of one. Label shifting happens in the causal model."""

    def __init__(
        self,
        root,
        stream,
        split="train",
        *,
        modes=None,
        licences=None,
        max_response=None,
        max_cot=None,
        max_context=None,
        paired=False,
    ):
        root = Path(root).resolve()
        require(
            stream in {"single", "agent"}
            and split in {"train", "validation", "repair"}
            and not (stream == "single" and split == "repair"),
            "Invalid stream or split",
        )
        require(
            modes is None
            or (stream == "single" and modes and set(modes) <= {"plan", "scene", "direct"}),
            "Unexpected mode selection",
        )
        require(not isinstance(licences, str), "Pass a set of licence classes")
        require(
            not paired or stream == "single" and (not modes or "direct" not in modes),
            "Pairing needs single plan or scene examples",
        )
        for cap in (max_response, max_cot, max_context):
            require(
                cap is None or (isinstance(cap, int) and cap > 0), "Expected a positive token budget"
            )
        self.folder = root / stream
        self.path = self.folder / (split + ".jsonl")
        self.proc = None
        self.stream = stream
        self.split = split
        receipt = json.loads((root / "verified.json").read_bytes())
        summary = checked_json(root / "summary.json", receipt["summary"])
        require(
            summary["model"] == "Qwen3.5-9B" and summary["context"] == 49152, "Wrong base or context"
        )
        spec = summary["files"]
        key = stream + "/verified.json"
        verified = checked_json(root / key, receipt["files"][key])[split]
        manifest = checked_json(self.folder / "manifest.json", spec[stream + "/manifest.json"])
        self.hashes = manifest.get("images", {})
        self.encoder = receipt["encode_full"]
        info = manifest[split]
        require(
            info == summary[stream][split] and info["sha256"] == verified["sha256"], "Wrong partition"
        )
        source = (root / "subjects.jsonl").read_bytes()
        require(hashlib.sha256(source).hexdigest() == spec["subjects.jsonl"], "Changed metadata")
        index = {x["task"]: x for x in map(json.loads, source.splitlines())}
        self.items = []
        self.labels = 0
        self.reasoning = 0
        passing = {}
        if paired:
            # Apply limits to both sides even when only one of them is requested.
            for result in verified["checks"]:
                task, _, mode = result["task"].rpartition("@")
                if (
                    mode in {"plan", "scene"}
                    and index[task]["same_plan"] is True
                    and within_budget(result, max_response, max_cot, max_context)
                ):
                    passing.setdefault(task, set()).add(mode)
        h = hashlib.sha256()
        with self.path.open("rb") as f:
            for result in verified["checks"]:
                start = f.tell()
                line = f.readline()
                h.update(line)
                row = json.loads(line)
                subject = index[row.get("source", row["task"])]
                require(
                    subject["split"] == ("train" if split == "repair" else split)
                    and result["task"] == row["task"],
                    "Changed order or partition",
                )
                if modes and row["mode"] not in modes:
                    continue
                if paired and (
                    row["mode"] == "direct" or passing.get(row["source"]) != {"plan", "scene"}
                ):
                    continue
                if licences is not None and subject["licence_class"] not in licences:
                    continue
                if not within_budget(result, max_response, max_cot, max_context):
                    continue
                self.labels += result["targets"]
                self.reasoning += result["cot"]
                self.items.append((start, len(line), hashlib.sha256(line).digest(), result))
            require(not f.read(1) and h.hexdigest() == info["sha256"], "Data changed or truncated")
        require(self.items, "No rows for this selection")

    def __len__(self):
        return len(self.items)

    def row(self, i):
        start, n, h, _ = self.items[i]
        with self.path.open("rb") as f:
            f.seek(start)
            raw = f.read(n)
        require(hashlib.sha256(raw).digest() == h, "Training row changed")
        return json.loads(raw)

    def __getitem__(self, i):
        import encode_full
        import torch

        if self.proc is None:
            require(
                hashlib.sha256(Path(encode_full.__file__).read_bytes()).hexdigest() == self.encoder,
                "Use the encoder supplied with the dataset",
            )
            self.proc = encode_full.processor()
        row = self.row(i)
        for name in set(row["images"]):
            image = self.folder / "images" / name
            require(
                name == Path(name).name
                and image.resolve() == image
                and hashlib.sha256(image.read_bytes()).hexdigest() == self.hashes[name],
                "Changed observation",
            )
        x, result = encode_full.encode(row, self.folder, self.proc)
        require(result == self.items[i][-1], "Qwen input or target boundaries changed")
        ids = x["input_ids"]
        labels = torch.full_like(ids, -100)
        for a, b, c in result["spans"]:
            require(0 < a < b < c <= ids.size(1), "Missing reasoning or action")
            labels[:, a:c] = ids[:, a:c]
        require(int((labels != -100).sum()) == result["targets"], "Wrong target length")
        x.update(attention_mask=torch.ones_like(ids), labels=labels)
        return x


def within_budget(result, max_response=None, max_cot=None, max_context=None):
    """Keep or skip a complete example. Never rewrite a thought, span or observation."""
    if max_context is not None and result["length"] > max_context:
        return False
    for first, middle, end in result["spans"]:
        if max_cot is not None and middle - first > max_cot:
            return False
        # The line break after the EndOfTurn symbol is in loss but not decoded at evaluation.
        if max_response is not None and end - first - 1 > max_response:
            return False
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stream", choices=["single", "agent"])
    p.add_argument("--split", default="train")
    p.add_argument("--mode", action="append")
    p.add_argument("--licence", action="append")
    p.add_argument("--max-response", type=int)
    p.add_argument("--max-cot", type=int, help="Maximum reasoning tokens per supervised turn")
    p.add_argument("--max-context", type=int, help="Maximum tokens including all targets and images")
    p.add_argument("--paired", action="store_true", help="Keep only matched plan + scene pairs")
    p.add_argument("--tensor", action="store_true")
    a = p.parse_args()
    ds = MotionSFT(
        a.root,
        a.stream,
        a.split,
        modes=a.mode,
        licences=a.licence,
        max_response=a.max_response,
        max_cot=a.max_cot,
        max_context=a.max_context,
        paired=a.paired,
    )
    print(json.dumps({"rows": len(ds), "targets": ds.labels, "cot": ds.reasoning}))
    if a.tensor:
        require("QWEN_BASE" in os.environ, "Set QWEN_BASE to the local Qwen3.5-9B directory")
        for i in sorted({0, len(ds) // 2, len(ds) - 1}):
            x = ds[i]
            print(
                json.dumps(
                    {
                        "i": i,
                        "fields": {k: list(v.shape) for k, v in x.items()},
                        "target_tokens": int((x["labels"] != -100).sum()),
                    }
                )
            )
