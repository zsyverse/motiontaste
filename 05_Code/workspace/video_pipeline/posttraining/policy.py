"""One ordered policy for teacher decisions, not a verdict on semantic quality."""

from collections import Counter

from harness.results import FAILURES, FEEDBACK, POSITIVE

from .files import require

LONG_THOUGHT = 10_000
GROUPS = ("core", "long", "review", "context", "source", "asset")


def assign(split, skipped, shared_source, result, thought_tokens, *, shared_asset=False):
    require(split in ("train", "val", "excluded"), f"Unknown split: {split}")
    require(result in (*POSITIVE, *FEEDBACK, "view"), f"Unknown result: {result}")
    if split == "val":
        return "validation"
    if split == "excluded":
        return "excluded"
    if skipped:
        return "previous_skip"
    require(thought_tokens > 0, "Training target has no reasoning")
    if shared_source:
        return "source"
    if shared_asset:
        return "asset"
    if result in FAILURES:
        return "context"
    if result == "review":
        return "review"
    return "long" if thought_tokens > LONG_THOUGHT else "core"


def totals(rows):
    return dict(
        rows=len(rows),
        tasks=len({r["task"] for r in rows}),
        stage=dict(Counter(r["stage"] for r in rows)),
        outcomes=dict(Counter(r["verdict"] for r in rows)),
        target_tokens=sum(r["target_tokens"] for r in rows),
        thought_tokens=sum(r["thought"] for r in rows),
        supervised_cot=sum(r["cot_labels"] for r in rows),
        max_length=max((r["length"] for r in rows), default=0),
    )
