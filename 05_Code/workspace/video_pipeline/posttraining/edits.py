"""Diagnose student edit failures from the exact versions present at each action."""

import re
from collections import Counter

from harness.changes import EditMismatch, prepare_changes
from harness.results import verdict

from .files import require


def absent_reason(items, index, current, history):
    """Relate the first missing string to earlier sources. Never actually perform a fuzzy edit."""
    path, needle = items[index]["path"], items[index]["old"]
    if needle in current.get(path, ""):
        return "earlier_item_in_batch"
    staged = current.copy()
    if index:
        changes = prepare_changes("edit", {"items": items[:index]}, current.get)
        staged.update(changes.pending)
    if any(needle in text for name, text in staged.items() if path != name):
        return "other_file"
    if any(needle in older.get(path, "") for older in history):
        return "older_version"
    compact = re.sub(r"\s+", "", needle)
    if compact and compact in re.sub(r"\s+", "", staged.get(path, "")):
        return "only_after_removing_space"
    return "other"


def visible_inputs(messages):
    """Look at prior tool arguments and feedback. Never look at reasoning or target text."""
    for message in messages:
        if message["role"] in ("user", "tool"):
            content = message["content"]
            if isinstance(content, str):
                yield content
            else:
                for item in content:
                    if item["type"] == "text":
                        yield item["text"]
        for call in message.get("tool_calls", []):
            for item in call["arguments"].get("items", []):
                for key in ("content", "old", "new"):
                    if key in item:
                        yield item[key]


def edit_event(step, op, current, history, snapshot):
    """Inspect the pre-action source, before any part of this batch commits."""
    args = op["args"]
    items = args["items"]
    require(
        snapshot["step"] == step
        and any(
            c["name"] == "edit" and c["arguments"] == args for c in snapshot["target"]["tool_calls"]
        ),
        f"Edit does not match decision {step}",
    )
    event = dict(step=step, items=len(items), check=verdict(op))
    try:
        changes = prepare_changes("edit", args, current.get)
    except EditMismatch as exc:
        require(
            op["result"].startswith("error:") and f"items[{exc.index}].old matches " in op["result"],
            f"Unexpected reason for rejected edit at {step}",
        )
        chunks = list(visible_inputs(snapshot["messages"]))
        content = current.get(exc.path, "")
        event.update(
            outcome="missing" if exc.hits == 0 else "ambiguous",
            first_bad_item=exc.index,
            path=exc.path,
            full_current_source_retained=bool(content) and any(content in text for text in chunks),
            attempted_string_retained=any(exc.old in text for text in chunks),
        )
        if exc.hits == 0:
            event["cause"] = absent_reason(items, exc.index, current, history)
        return event
    if not changes.pending:
        require(op["result"].startswith("error:"), "No-op marked committed")
        return dict(event, outcome="unchanged")
    require(op["result"].startswith("Saved "), "Unexpected rejection of a unique edit")
    return dict(event, outcome="saved")


def edit_summary(runs, logged):
    events = [event for row in runs for event in row["edit_events"]]
    sizes = {}
    for name, low, high in (("one", 1, 1), ("two_or_three", 2, 3), ("four_plus", 4, float("inf"))):
        selected = [e for e in events if low <= e["items"] <= high]
        sizes[name] = dict(edits=len(selected), saved=sum(e["outcome"] == "saved" for e in selected))
    missing = [e for e in events if e["outcome"] == "missing"]
    causes = dict(Counter(e["cause"] for e in missing))
    require(causes == logged["missing_details"], "Missing-string diagnosis changed")
    require(sizes == logged["by_batch_size"], "Batch size breakdown changed")
    return dict(
        by_batch_size=sizes,
        missing_details=causes,
        missing_with_complete_source=sum(e["full_current_source_retained"] for e in missing),
        missing_with_literal_in_history=sum(e["attempted_string_retained"] for e in missing),
        missing_from_older_source_and_retained=sum(
            e["cause"] == "older_version" and e["attempted_string_retained"] for e in missing
        ),
        saved_outcomes=dict(Counter(e["check"] for e in events if e["outcome"] == "saved")),
    )
