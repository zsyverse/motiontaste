"""Reconcile the closed acquisition ledger without accessing a model endpoint."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from posttraining.files import require

from .generate import PROBE_IDS, atomic, queue
from .meter import charges, records
from .pack import read
from .status import percentiles, status


def reconcile(data, output, expected):
    calls = charges(data / "usage.jsonl")
    require(not any(x["pending"] for x in calls), "Unsettled teacher calls")
    costs = Counter()
    tokens = Counter()
    reasoning = defaultdict(list)
    for x in calls:
        costs[x["task"]] += x["micro_cny"]
        if x.get("model"):
            require(x["model"] == "deepseek-flash", "Unexpected teacher")
            n = x["input"] - x["hit"] + (x["hit"] + 49) // 50 + 4 * x["output"]
            require(x["micro_cny"] == n, "Usage amount mismatch")
            for key in ("input", "hit", "output", "reasoning"):
                tokens[key] += x.get(key) or 0
            reasoning[x["task"]].append(x.get("reasoning"))
    cards = {c["task"]: c for c in (read(p) for p in (data / "cards").glob("*.json"))}
    prompt_pool = queue(data / "queue")
    ids = [p["task_id"] for p in prompt_pool]
    require(
        set(costs) - set(cards) == set(PROBE_IDS) and not set(cards) & set(PROBE_IDS), "Probe overlap"
    )
    require(set(cards) == set(ids[: len(cards)]), "Unexpected skipped or additional candidate")
    require(
        set(cards) == {p.name for p in (data / "videos").iterdir() if p.is_dir()}, "Unfinished videos"
    )
    require(
        all(costs[t] == c["micro_cny"] for t, c in cards.items()), "Cost differs from task receipts"
    )
    ok = sorted([c for c in cards.values() if c["eligible"]], key=lambda c: (c["time"], c["task"]))
    require(len(ok) == expected and len({c["mp4_sha256"] for c in ok}) == expected, "Wrong video count")
    require(sum(costs.values()) < 200_000_000, "Batch ceiling exceeded")
    jobs = list(records(data / "jobs.jsonl"))
    require(
        jobs[-1]["eligible"] == expected
        and jobs[-1]["micro_cny"] == sum(costs.values())
        and not jobs[-1]["paused"],
        "Open ledger",
    )
    versions = defaultdict(Counter)
    by_stage = defaultdict(list)
    positive = 0
    unaligned = 0
    for i, tid in enumerate(ids[: len(cards)]):
        card = cards[tid]
        trace = data / "videos" / tid / "trace"
        profile = read(trace / "teacher.json")
        variant = (
            "v3"
            if profile.get("repeat_edit_path")
            else "v2"
            if "Exact edit syntax:" in profile["brief"]
            else "v1"
        )
        groups = [versions[variant], versions["extension" if i >= 1350 - len(PROBE_IDS) else "initial"]]
        for metrics in groups:
            metrics["attempts"] += 1
            metrics["eligible"] += int(card["eligible"])
            metrics["format_errors"] += int(card["stop"] == "bad_format")
            metrics["micro_cny"] += card["micro_cny"]
        seen_edit = False
        logs = list(records(trace / "calls.jsonl"))
        for note in logs:
            acts = (note.get("reply") or {}).get("tool_calls") or []
            if len(acts) == 1 and (acts[0].get("function") or {}).get("name") == "edit":
                if seen_edit:
                    for metrics in groups:
                        metrics["subsequent_edits"] += 1
                        metrics["subsequent_schema_errors"] += int(note.get("error_kind") == "schema")
                seen_edit = True
        if not card["eligible"]:
            continue
        if len(logs) != len(reasoning[tid]) or any(x is None for x in reasoning[tid]):
            unaligned += 1
        else:
            for log, n in zip(logs, reasoning[tid], strict=True):
                names = "+".join(c["function"]["name"] for c in log["reply"].get("tool_calls", []))
                by_stage[names].append(n)
        positive += costs[tid]
    probe = sum(costs[t] for t in PROBE_IDS)
    report = {
        "attempts": len(cards),
        "qualified": len(ok),
        "calls": len(calls),
        "probes": len(PROBE_IDS),
        "pending": sum(x["pending"] for x in calls),
        "uncertain": sum(x["uncertain"] for x in calls),
        "requests_by_status": dict(Counter(str(x.get("status")) for x in calls)),
        "estimated_micro_cny": sum(costs.values()),
        "probe_micro_cny": probe,
        "included_micro_cny": positive,
        "excluded_micro_cny": sum(costs.values()) - probe - positive,
        "provider_usage": dict(tokens),
        "provider_thought_by_action": {k: percentiles(x) for k, x in by_stage.items()},
        "unaligned_videos": unaligned,
        "versions": {k: dict(v) for k, v in versions.items()},
        "jobs": jobs,
    }
    output.mkdir(parents=True, exist_ok=True)
    atomic(output / "billing.json", report)
    atomic(output / "ledger.json", status(data, expected))
    print(json.dumps({k: v for k, v in report.items() if isinstance(v, int)}), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expected", type=int, default=1500)
    args = p.parse_args()
    reconcile(args.data, args.output, args.expected)
