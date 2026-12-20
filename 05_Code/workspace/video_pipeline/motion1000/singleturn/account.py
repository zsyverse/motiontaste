"""Reconcile frozen producer batches with local responses and a read-only balance query.

All costs are integer millionths of a yuan. Ambiguous calls stay reserved; balance
change and the estimate from API usage are two different measurements.
"""

import argparse
import json
import os
import re
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, sha
from .teacher import CEILING, balance

START = datetime.fromisoformat("2026-12-20T07:32:52+00:00")
BILLING = "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/"
PROOF = "https://api-docs.deepseek.com/zh-cn/api/get-user-balance/"


def check_call(rec, multiplier=1):
    fee = rec["micro_cny"]
    require(multiplier in {1, 2} and isinstance(fee, int) and fee >= 0, "Bad debit")
    if rec["uncertain"] or rec.get("pending"):
        return Counter(requests=1, uncertain=1, held_micro=fee)
    if rec.get("input") is None:
        require(fee == 0, "Unresolved charge")
        return Counter(requests=1, unbilled=1)
    p, h, c, r = (rec[k] or 0 for k in ("input", "hit", "output", "reasoning"))
    require(0 <= h <= p <= 65536 and 0 <= r <= c <= 12288, "Out-of-bounds usage")
    require(fee == multiplier * (p - h + (h + 49) // 50 + 4 * c), "Tariff/usage mismatch")
    return Counter(
        requests=1,
        observed=1,
        known_micro=fee,
        input_tokens=p,
        cache_hit=h,
        output_tokens=c,
        reasoning_tokens=r,
    )


def local(root):
    totals = Counter()
    breakdown = {}
    db = sqlite3.connect((root / "receipts.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    query = "select queue,started,ended,cost,receipt, response is not null from calls order by started"
    last = 0
    try:
        for queue, t, e, cost, raw, ok in db.execute(query):
            require(
                t >= START.timestamp() and e is not None and raw is not None,
                "Local job is still active",
            )
            receipt = json.loads(raw)
            require(receipt["cost"] == cost and ok == ("usage" in receipt), "Mismatched local cost")
            if ok:
                usage = receipt["usage"]
                require(
                    usage["model"] == "deepseek-flash"
                    and usage["micro_cny"] * receipt["tariff"] == cost,
                    "Unexpected price",
                )
                data = check_call({**usage, "micro_cny": cost}, receipt["tariff"])
            else:
                data = check_call({"micro_cny": cost, "uncertain": receipt["uncertain"]})
            totals.update(data)
            breakdown.setdefault(queue, Counter()).update(data)
            last = max(last, e)
    finally:
        db.close()
    return totals, breakdown, last


def frozen(root, path, used, require_all):
    doc = read(path)
    name = path.stem
    require(doc["batch"] == name and re.fullmatch(r"js2|agent-[0-9]+", name), "Unexpected producer")
    attempted = set(doc["attempted"])
    retained = {tid for tid, good in doc["cards"].items() if good}
    require(len(doc["attempted"]) == len(attempted) and not used & attempted, "Repeated agent task")
    require(
        set(doc["cards"]) <= attempted and attempted - doc["cards"].keys() == set(doc["unfinished"]),
        "Bad terminal state",
    )
    require({r["task"] for r in doc["calls"]} <= attempted, "Unknown charge")
    if name != "js2":
        with (root / "queues" / (name + ".jsonl")).open() as f:
            require(
                attempted <= {json.loads(line)["task_id"] for line in f}, "Unassigned producer task"
            )
    used.update(attempted)
    copied = set()
    for part in sorted((root / "snapshots" / name).glob("*/receipt.json")):
        if part.parent.name.startswith("."):
            continue
        packet = read(part)
        require(packet["name"] == name and not set(packet["tasks"]) & copied, "Duplicated snapshot")
        copied.update(packet["tasks"])
    require(
        copied <= retained and (not require_all or copied == retained),
        "Missing or unexpected saved task",
    )
    before = Counter()
    current = Counter()
    last = 0
    for call in doc["calls"]:
        end = call["end"] or 0
        last = max(last, end)
        which = before if end and end < START.timestamp() else current
        which.update(check_call(call))
    total = before + current
    require(total["known_micro"] + total["held_micro"] == doc["spent_or_reserved"], "Debit mismatch")
    return (
        current,
        before,
        last,
        {
            "sha256": sha(path),
            "attempted": len(attempted),
            "resolved": len(doc["cards"]),
            "unfinished": len(doc["unfinished"]),
            "eligible": len(retained),
            "retrieved": len(copied),
            "period": current,
            "prior": before,
        },
    )


def summarize(root, closing=False, observe=False):
    known, breakdown, last = local(root)
    all_calls = known.copy()
    earlier = Counter()
    detail = {}
    used = set()
    billing = root / "billing"
    if closing:
        queues = {p.stem for p in (root / "queues").glob("agent-*.jsonl")}
        require(
            queues and all((billing / (k + ".json")).is_file() for k in queues | {"js2"}),
            "Producer not frozen",
        )
    for path in sorted([billing / "js2.json", *billing.glob("agent-*.json")]):
        current, prior, end, record = frozen(root, path, used, closing)
        detail[path.stem] = record
        last = max(last, end)
        earlier.update(prior)
        all_calls.update(current)
    total = all_calls["known_micro"] + all_calls["held_micro"]
    require(total <= CEILING, "Original credit envelope exceeded")
    result = {
        "unit": "micro_cny",
        "initial": CEILING,
        "start_utc": START.isoformat(),
        "last_known_response_utc": datetime.fromtimestamp(last, UTC).isoformat(),
        "period": all_calls,
        "prior": earlier,
        "period_with_holds": total,
        "local": known,
        "local_queues": breakdown,
        "agents": detail,
        "tariff_url": BILLING,
        "balance_url": PROOF,
        "observed_only": not closing,
    }
    if closing or observe:
        available = balance()
        measured = datetime.now(UTC).isoformat()
        require(0 <= available <= CEILING, "Credit changed outside initial envelope")
        result.update(balance_at=measured, remaining=available, balance_change=CEILING - available)
    if closing:
        dest = billing / "summary.json"
        with dest.open("x") as f:
            json.dump(result, f, sort_keys=True, indent=2)
            f.write("\n")
    return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--close", action="store_true")
    p.add_argument("--balance", action="store_true")
    args = p.parse_args()
    output = summarize(args.root, args.close, args.balance)
    print(
        json.dumps(
            {
                k: v
                for k, v in output.items()
                if k not in ("agents", "local_queues", "balance_url", "tariff_url")
            }
        )
    )
    for name, meta in output["agents"].items():
        print(
            name,
            meta["attempted"],
            meta["eligible"],
            meta["retrieved"],
            meta["period"]["known_micro"] / 1e6,
        )
