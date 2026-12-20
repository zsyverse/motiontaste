"""Verify the historical one-call repair controls. No inference or tool execution."""

import hashlib
import json
from types import SimpleNamespace

from harness import context, feedback, run, three

from .files import RUN, read, records, require, unique, workspace


def state_input(root, index):
    """Reconstruct the exact text-only request sent at the first unparsed step."""
    trace = root / "trace"
    turns = read(trace / "turns.json")
    calls = records(trace / "calls.jsonl")
    original = next((c for c in calls if c["step"] == len(turns) + 1), None)
    require(
        original and original["call"] == index and original["error_kind"] == "missing_call",
        f"Control is not a base-model failure: {root}",
    )
    cfg = read(trace / "context.json")
    args = SimpleNamespace(
        context_budget=cfg["budget"],
        max_steps=cfg["max_steps"],
        model=cfg["model"],
        max_tokens=cfg["max_tokens"],
        max_images=cfg["max_images"],
        history_steps=cfg["history"],
        no_thinking=not cfg["thinking"],
    )

    def build(history, user, limit):
        messages = run.snapshot(history, user, limit)
        messages[0]["content"] = run.AGENT_SYSTEM + run.SHORT_REASONING
        return messages

    with three.profile():
        user = run.first_user(read(root / "task.json"))
        messages, stats = context.select(turns, user, trace, args, build)
    require(all(isinstance(m["content"], str) for m in messages), "Unexpected image in text control")
    require(stats["qwen_prompt_estimate"] == original["prompt_tokens"], "Prompt length changed")
    payload = json.dumps(run.wire(messages, trace), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest(), original["prompt_tokens"]


def fixed_states(models, tasks):
    """Validate prompt identities and real file changes. Gate progress is from the recorded check."""
    raw = read(RUN / "repair_probe.json")["results"]
    results = unique(raw, lambda row: (row["model"], row["task"]), "repair controls")
    selected = sorted({r["task"] for r in raw})
    require(selected and set(selected) <= set(tasks), "Unexpected control task")
    require(set(results) == {(m, t) for t in selected for m in models}, "Unpaired control")
    checks = {model: [] for model in models}
    for task in selected:
        source = workspace(RUN / "paired/qwen-base", task)
        base = results["qwen-base", task]
        request = state_input(source, base["base_failed_call"])
        for model in models:
            record = results[model, task]
            clone = workspace(RUN / "repair_diagnostic" / model, task)
            require(record == read(clone / "diagnostic.json"), f"Repair result mismatch: {clone}")
            require(
                request == (record["prompt_sha256"], record["prompt_tokens"])
                and all(record[k] == base[k] for k in ("issue", "base_failed_call"))
                and record["cap"] == 4096
                and record["output_tokens"] <= record["cap"],
                f"Repair conditions differ: {clone}",
            )
            changed = feedback.fingerprint(clone) != feedback.fingerprint(source)
            require(
                changed == record["applied"] and (not changed or record["valid"]),
                f"Edit drift: {clone}",
            )
            require(not record["passed_stage"] or changed, f"Progress without change: {clone}")
            checks[model].append(
                {
                    k: record.get(k)
                    for k in (
                        "task",
                        "issue",
                        "base_failed_call",
                        "prompt_sha256",
                        "valid",
                        "applied",
                        "passed_stage",
                        "feedback",
                        "error",
                    )
                }
            )
    return {
        "cap": raw[0]["cap"],
        "cases": len(selected),
        "models": {
            model: {
                "tasks": rows,
                "totals": {k: sum(r[k] for r in rows) for k in ("valid", "applied", "passed_stage")},
            }
            for model, rows in checks.items()
        },
    }
