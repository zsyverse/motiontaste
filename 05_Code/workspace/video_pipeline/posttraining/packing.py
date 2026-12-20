"""Reconstruct the original Qwen supervision and verify both frozen partitions."""

from dataclasses import dataclass

from PIL import Image

from harness import context
from harness.export_steps import qwen_pair

from .files import RUN, local, read, records, require, sha, unique


@dataclass
class Pack:
    split: dict
    metadata: dict
    rows: dict
    skipped: dict
    image_count: int

    @classmethod
    def load(cls, holdout):
        folder = RUN / "data"
        split = read(folder / "split.json")
        stats = read(folder / "stats.json")
        skip = unique(records_in(read(folder / "skipped.json")), lambda r: r[:2], "skip index")
        skipped = {k: item[2] for k, item in skip.items()}
        require(
            not set(split["train"]) & holdout and set(split["val"]) <= holdout,
            "Holdout leakage or validation drift",
        )
        images = {}
        rows = {}
        for mode in ("train", "val"):
            meta = stats["agent_" + mode]
            path = folder / f"agent_{mode}.jsonl"
            require(sha(path) == meta["sha256"], f"Data hash changed: {path}")
            batch = list(records(path))
            tasks = {r["task"] for r in batch}
            require(
                len(batch) == meta["rows"] and tasks == set(split[mode]),
                f"{mode}: row or split mismatch",
            )
            require(
                len(tasks) == len(split[mode]) == meta["tasks"],
                f"{mode}: duplicated task or wrong count",
            )
            images[mode] = {f for r in batch for f in r["images"]}
            for line, row in enumerate(batch, 1):
                key = (row["task"], row["step"])
                require(
                    key not in rows and key not in skipped and row["step"] == row["index"],
                    f"{mode}:{line}: duplicate or skipped index {key}",
                )
                require(row["n"] <= split["max_len"], f"{key}: exceeds training budget")
                rows[key] = (line, row)
        hashes = read(folder / "images.json")
        require(not images["train"] & images["val"], "Training and validation share a snapshot")
        require(images["train"] | images["val"] <= hashes.keys(), "Unknown packed image")
        for name, digest in hashes.items():
            file = local(RUN / "pack/images", name)
            require(sha(file) == digest, f"Corrupt packed image: {name}")
            with Image.open(file) as image:
                image.verify()
        return cls(split, stats, rows, skipped, len(hashes))

    def partition(self, task):
        if task in self.split["train"]:
            return "train"
        if task in self.split["val"]:
            return "val"
        return "excluded"


def records_in(skipped):
    for task, step, reason, *_ in skipped:
        yield (task, step, reason)


def check_target(row):
    """No teacher inputs or earlier reasoning may enter the supervised suffix."""
    label = f"{row['task']}:{row['step']}"
    thought, marker, action = row["answer"].partition("\n</think>\n\n")
    require(
        row["thinking"] is True and row["prompt"].endswith("<think>\n"),
        f"{label}: missing thinking prefix",
    )
    require(
        marker
        and thought.strip()
        and row["answer"].count("</think>") == 1
        and row["reasoning_tokens"] > 0,
        f"{label}: missing or ambiguous reasoning",
    )
    require(
        "<tool_call>" in action and "</tool_call>" in action and action.endswith("<|im_end|>\n"),
        f"{label}: incomplete action",
    )


def verify_row(row, decision, tools, trace, tokenizer):
    """Rebuild in memory only. Count the closing boundary as post-CoT, as in train_v3."""
    label = f"{row['task']}:{row['step']}"
    check_target(row)
    pair = qwen_pair(decision, tools, True)
    for key in ("prompt", "answer", "kind", "thinking"):
        require(row[key] == pair[key], f"{label}: Qwen {key} mismatch")
    refs = [sha(context.image_path(trace, name)) + ".jpg" for name in pair["images"]]
    require(refs == row["images"], f"{label}: image order or digest mismatch")
    paths = [
        item["path"]
        for call in decision["target"]["tool_calls"]
        for item in call["arguments"].get("items", [])
    ]
    require(paths == row["files"], f"{label}: target file mismatch")

    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    ids = tokens(row["answer"])
    end, action = tokenizer.token_to_id("</think>"), tokenizer.token_to_id("<tool_call>")
    require(
        len(ids) == row["target_tokens"]
        and ids.count(end) == 1
        and action in ids
        and 0 < ids.index(end) < ids.index(action) < len(ids) - 1,
        f"{label}: token boundaries changed",
    )
    thought = decision["target"]["reasoning_content"]
    require(len(tokens(thought)) == row["reasoning_tokens"], f"{label}: thought length mismatch")
    # Historical packing used an upper estimate. Actual labels are checked from the run log.
    estimate = len(tokens(row["prompt"])) + 400 * len(refs) + len(ids)
    require(row["n"] == estimate, f"{label}: historical packing length mismatch")
    return ids.index(end)


def verify_supervision(mode, rows):
    logged = read(RUN / "results/agent/supervision.json")[mode]
    require(
        len(rows) == logged["rows"]
        and sum(r["cot_labels"] for r in rows) == logged["cot_tokens"]
        and sum(r["target_tokens"] for r in rows) == logged["labels"],
        f"{mode}: supervision differs from actual training log",
    )
