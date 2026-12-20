"""Read a progress snapshot. This command has no model client and makes no changes."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def percentiles(numbers):
    values = sorted(numbers)
    if not values:
        return {}
    return {
        "n": len(values),
        "median": median(values),
        "p90": values[(9 * len(values) - 1) // 10],
        "max": max(values),
        "total": sum(values),
    }


def status(data, goal=1500):
    cards = {p.stem: json.loads(p.read_text()) for p in (data / "cards").glob("*.json")}
    examples = [p.name for p in (data / "videos").iterdir() if p.is_dir()]
    ledger = {}
    if (data / "usage.jsonl").is_file():
        with (data / "usage.jsonl").open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    row = json.loads(line)
                    ledger[row["id"]] = row
    billed = [row for row in ledger.values() if not row["pending"]]
    totals = Counter()
    by_task = defaultdict(list)
    for event in billed:
        totals[event["task"]] += event["micro_cny"]
        by_task[event["task"]].append(event)
    approved = {k for k, c in cards.items() if c["eligible"]}
    invalid = Counter(c.get("why") or c["stop"] for c in cards.values() if not c["eligible"])
    use = sum(sum(e["micro_cny"] for e in by_task[k]) for k in cards)
    calibration = sum(v for k, v in totals.items() if k not in set(examples))
    projection = (use / len(approved) * goal + calibration) / 1e6 if approved else None
    return {
        "goal": goal,
        "started": len(examples),
        "completed": len(cards),
        "in_progress": len(set(examples) - set(cards)),
        "accepted": sum(c["accepted"] for c in cards.values()),
        "eligible": len(approved),
        "excluded": dict(invalid),
        "saved_steps": sum(cards[k]["saved"] for k in approved),
        "calls_including_probes": len(billed),
        "unsettled": len(ledger) - len(billed),
        "uncertain": sum(x["uncertain"] for x in billed),
        "estimated_cny": sum(totals.values()) / 1e6,
        "finished_cny": use / 1e6,
        "projected_cny": round(projection, 2) if projection else None,
        "steps": percentiles([cards[k]["steps"] for k in approved]),
        "provider_reasoning_per_call": percentiles(
            [x["reasoning"] for k in approved for x in by_task[k] if x.get("reasoning") is not None]
        ),
        "provider_reasoning_per_video": percentiles(
            [sum(x.get("reasoning") or 0 for x in by_task[k]) for k in approved]
        ),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--goal", type=int, default=1500)
    args = ap.parse_args()
    print(json.dumps(status(args.data, args.goal), ensure_ascii=False))
