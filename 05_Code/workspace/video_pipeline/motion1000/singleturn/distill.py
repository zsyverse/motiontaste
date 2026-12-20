"""Verify one raw teacher completion, then export it only after isolated rendering."""

import argparse
import gzip
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from harness import protocol, replay
from posttraining.files import require

from ..view1k.meter import estimate
from ..view1k.pack import read, rows, sha
from ..view1k.score_actions import parse
from .build import dump, example, export
from .prompts import HEADER, STOP
from .single_response import content_hash, fingerprint
from .teacher import MODEL, payload


def normalize(r, data):
    a = data["choices"][0]
    if a["finish_reason"] != "tool_calls":
        return None, "stop_" + str(a["finish_reason"])
    m = a["message"]
    if not (m.get("reasoning_content") or "").strip():
        return None, "missing_thought"
    try:
        calls, fixes = protocol.decode(m, replay.WITH_VIEW, finish_reason=a["finish_reason"])
        if fixes:
            return None, "normalization"
        reply = {
            "role": "assistant",
            "content": m.get("content") or "",
            "reasoning_content": m["reasoning_content"],
            "tool_calls": calls,
        }
        row = example(r["task"], r["ordinal"], r["mode"], reply, plan=r.get("plan"))
    except protocol.InvalidCall as exc:
        return None, exc.kind
    except (ValueError, TypeError, KeyError, RecursionError, IndexError) as exc:
        if "thinking span" in str(exc):
            return None, "thought_limit"
        return None, "invalid_target"
    if row["turns"][0]["targets"] - 1 > 12288:
        return None, "over_decode_budget"
    return row, None


def case_for(r, row):
    turn = row["turns"][0]
    text = row["text"].partition(HEADER)[2].removesuffix(STOP)
    action = text.partition("</think>")[2]
    require(action and row["source"] == r["task"]["task_id"], "Wrong action identity")
    answer = {
        "task": row["source"],
        "i": row["ordinal"],
        "input": row["tokens"] - turn["targets"],
        "output": turn["targets"] - 1,
        "cot": turn["cot"],
        "stopped": True,
        "thinking": True,
        "action": action,
        "prefix_sha256": row["prefix_sha256"],
        "action_sha256": content_hash(action),
    }
    return {
        "i": row["ordinal"],
        "task": r["task"],
        "plan": r.get("plan"),
        "planner": None,
        "reply": answer,
    }


def candidates(root, name, first, last, partial=False):
    db = sqlite3.connect((root / "receipts.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    queue = list(rows(root / "queues" / (name + ".jsonl")))
    stop = last or len(queue)
    require(1 <= first <= stop <= len(queue), "Invalid closed range")
    for spec in queue[first - 1 : stop]:
        entry = db.execute(
            "select identity,prompt,ended,cost,receipt,response from calls where uid=?", (spec["uid"],)
        ).fetchone()
        if not entry or not entry[2]:
            if partial:
                continue
            raise ValueError("Queue has not completed: " + spec["uid"])
        identity, ph, _, charge, receipt, raw = entry
        require(identity == fingerprint(spec) and ph == fingerprint(payload(spec)), "Request changed")
        receipt = json.loads(receipt)
        rec = {
            "id": spec["uid"],
            "task": spec["task"]["task_id"],
            "ordinal": spec["ordinal"],
            "cost": charge,
            "payload": ph,
            "mode": spec["mode"],
        }
        if raw is None:
            yield {**rec, "reason": receipt["kind"]}, None, None
            continue
        data = json.loads(gzip.decompress(raw))
        require(
            estimate(data) == receipt["usage"]
            and data["model"] == MODEL
            and receipt["tariff"] * receipt["usage"]["micro_cny"] == charge,
            "Inconsistent receipt",
        )
        row, problem = normalize(spec, data)
        rec.update(
            reason=problem,
            provider_id=data["id"],
            raw_sha256=hashlib.sha256(raw).hexdigest(),
            completion_tokens=receipt["usage"]["output"],
            reasoning_tokens=receipt["usage"]["reasoning"],
        )
        if row is not None:
            row["teacher"] = {
                "model": MODEL,
                "uid": spec["uid"],
                "prompt_sha256": ph,
                "receipt_sha256": rec["raw_sha256"],
            }
            rec.update(
                cot=row["turns"][0]["cot"],
                targets=row["turns"][0]["targets"],
                answer_sha256=row["answer_sha256"],
            )
        yield rec, row, case_for(spec, row) if row is not None else None
    db.close()


def write(path, value):
    dump(path, json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def stage(root, queue, name, first, last, partial=False):
    records = []
    cases = []
    for rec, row, case in candidates(root, queue, first, last, partial):
        records.append(rec)
        if row:
            cases.append(case)
    require(records and len({r["mode"] for r in records}) == 1, "Empty queue or mixed contracts")
    mode = records[0]["mode"]
    require(len(cases) == len({r["task"]["task_id"] for r in cases}), "Duplicate subject")
    summary = {
        "queue": queue,
        "first": first,
        "last": last,
        "stage": mode,
        "processed": len(records),
        "candidates": len(cases),
        "cost_cny": sum(r["cost"] for r in records) / 1e6,
        "filtered": dict(Counter(r["reason"] for r in records if r["reason"])),
    }
    if not partial:
        folder = root / "attempts"
        folder.mkdir(exist_ok=True)
        if cases:
            doc = {"model": "deepseek", "mode": mode, "cases": cases}
            path = folder / (name + ".json")
            write(path, doc)
            summary["sha256"] = sha(path)
        write(root / "metadata" / (name + ".json"), {**summary, "records": records})
    print(json.dumps(summary), flush=True)


def reconcile(root, name):
    metadata = read(root / "metadata" / (name + ".json"))
    packet = root / "attempts" / (name + ".json")
    report = root / "results" / name / "summary.json"
    scores = read(report)
    require(
        sha(packet) == metadata["sha256"] == scores["source"] and scores["mode"] == metadata["stage"],
        "Wrong renderer inputs",
    )
    cases = read(packet)["cases"]
    ready = []
    evidence = {}
    pos = 0
    source = candidates(root, metadata["queue"], metadata["first"], metadata["last"])
    for before, (rec, row, case) in zip(metadata["records"], source, strict=True):
        require(rec == before, "Raw teacher receipt changed")
        if row is None:
            continue
        score = scores["scores"][pos]
        require(
            case == cases[pos]
            and score["input"] == fingerprint(case)
            and score["i"] == row["ordinal"]
            and score["task"] == row["source"],
            "Unpaired result",
        )
        pos += 1
        if not score["accepted"]:
            continue
        if row["mode"] == "plan":
            require(score["plan_pass"] and score["verdict"] == "partial", "Plan failed")
        else:
            require(
                score["preview"]
                and score["gate"] == "accept"
                and score["verdict"] == "accept"
                and score["files"]["out/final.mp4"],
                "Clean render missing",
            )
        calls, fixes = parse(case["reply"]["action"])
        require(not fixes and len(calls) == 1, "Changed tool protocol")
        for item in calls[0]["arguments"]["items"]:
            require(
                score["files"].get(item["path"]) == content_hash(item["content"]),
                "Rendered file differs from teacher response",
            )
        row["teacher"]["check"] = name
        ready.append(row)
        evidence[row["source"]] = score["files"]
    require(
        pos == len(cases) == len(scores["scores"]) and len(ready) == scores["accepted"],
        "Count mismatch",
    )
    folder = root / "checked"
    meta = {
        "source": metadata["sha256"],
        "evidence": sha(report),
        "counts": scores["counts"],
        "files": evidence,
    }
    if ready:
        meta["train"] = export(folder, name, ready)
    write(folder / (name + ".json"), meta)
    print(name, len(ready), "of", metadata["processed"], "render outcomes", scores["counts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--queue")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int)
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()
    if a.queue:
        stage(a.root, a.queue, a.name, a.first, a.last, a.inspect)
    else:
        reconcile(a.root, a.name)
