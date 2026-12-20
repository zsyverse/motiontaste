"""Reconstruct each of the fixed student runs without calling any model server."""

from collections import Counter

from harness import feedback
from harness.results import decision_verdict

from .catalog import task_map
from .edits import edit_event, edit_summary
from .files import RUN, SHORT, read, require, sha, workspace
from .probes import fixed_states
from .traces import replay, successful_calls


def inspect_rollout(folder, model, task, expected):
    root = workspace(folder, task["task_id"])
    info = read(root / "run_summary.json")
    require(
        info["settings"] == expected and info["model"] == model and info["prompt"] == task["prompt"],
        f"Paired rollout mismatch: {root}",
    )
    trace = root / "trace"
    turns = read(trace / "turns.json") if (trace / "turns.json").exists() else []
    successful_calls(trace, info, turns)
    source, edits, outcomes = {}, Counter(), Counter()
    wrote, preview, accepted, finish = 0, False, False, False
    history, events = [], []
    for step, turn in enumerate(turns, 1):
        ops = turn["ops"]
        label = decision_verdict(ops)
        outcomes[label] += 1
        for op in ops:
            if op["tool"] == "edit":
                decision = read(trace / f"decisions/{step:04d}.json")
                event = edit_event(step, op, source, history, decision)
                edits[event["outcome"]] += 1
                events.append(event)
            before = source.copy()
            if replay(source, op):
                wrote += 1
                history.append(before)
            preview |= bool(op.get("images"))
            accepted |= feedback.outcome(op.get("result", "")).startswith("verdict: ACCEPT")
            finish |= op["tool"] == "finish"
    require(feedback.fingerprint(root) == feedback.digest(source), f"Source mismatch: {root}")
    require(info["rendered"] == bool(list((root / "out").glob("*.mp4"))), f"Movie mismatch: {root}")
    return dict(
        task=task["task_id"],
        calls=info["model_calls"],
        steps=len(turns),
        stop=info["stop"],
        format_errors=info["format_errors"],
        tool_errors=info["tool_errors"],
        saved=wrote,
        wrote_segment=any(path.startswith("src/Segment_") and text for path, text in source.items()),
        previewed=preview,
        preview_accepted=accepted,
        called_finish=finish,
        rendered=info["rendered"],
        technical_pass=info["accepted"] and info["final_verdict"] == "accept",
        completion_tokens=info["llm_usage"]["completion_tokens"],
        outcomes=dict(outcomes),
        edits=dict(edits),
        edit_events=events,
    )


def paired():
    tasks = task_map(SHORT / "eval_tasks.jsonl")
    logged = read(RUN / "video_audit.json")
    edit_log = read(RUN / "edit_audit.json")["models"]
    require(sha(SHORT / "eval_tasks.jsonl") == logged["tasks_sha256"], "Paired task list changed")
    report = {"settings": logged["settings"], "models": {}}
    for model in ("qwen-base", "qwen-archive", "qwen-short"):
        folder = RUN / "paired" / model
        runs = [inspect_rollout(folder, model, t, logged["settings"]) for t in tasks.values()]
        totals = {}
        for key in (
            "calls",
            "steps",
            "format_errors",
            "tool_errors",
            "saved",
            "wrote_segment",
            "previewed",
            "preview_accepted",
            "called_finish",
            "rendered",
            "technical_pass",
            "completion_tokens",
        ):
            value = sum(r[key] for r in runs)
            if key != "saved":
                require(value == logged["models"][model][key], f"{model}: {key} count mismatch")
            totals[key] = value
        edits = sum((Counter(r["edits"]) for r in runs), Counter())
        require(
            edits == Counter(edit_log[model]["totals"]["outcomes"]), f"{model}: edit replay mismatch"
        )
        require(
            totals["steps"] + totals["format_errors"] == totals["calls"], f"{model}: unassigned calls"
        )
        report["models"][model] = dict(
            edit_diagnostics=edit_summary(runs, edit_log[model]["totals"]),
            totals=totals,
            tasks=runs,
            edits=dict(edits),
            stops=dict(Counter(t["stop"] for t in runs)),
        )
    report["fixed_states"] = fixed_states(report["models"], tasks)
    return report
