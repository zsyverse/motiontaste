"""Run a frozen four-tool queue on one Slurm allocation, counting eligible videos."""

import argparse
import concurrent.futures as cf
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import signal
import time
import traceback
from pathlib import Path

from harness import context, export_steps, four, jobs, replay, run, short

from .meter import Meter, append, records
from .pack import LONG, inspect_pair

MAX_BATCH_CNY = 200  # User ceiling across restarts, including compatibility probes.
TARGET = 1500
EXTENSION_SIZE = 879
EXTENSION_SHA = "619b578ec02c5fe495f747f53f82779cd85d9cea6e8bd18f496d2a630cc48f51"
HASHES = {
    "main": "59219a259d8cb647e7345ea80cfefd25cc78d2de266bf255cd4e030fb4513e72",
    "reserve": "facb97f6f216c7f42b145f8025d17b5f311fa77879476e756925b93dfe5e54e9",
}
# Infrastructure probes and development briefs never enter the released dataset.
PROBE_IDS = (
    "pp-v66-0266",
    "pp-v151-H421",
    "pp-v10-0348",
    "pp-v44-0082v",
    "pp-v80-0248",
    "pp-v110-1772",
    "pp-v46-0013",
    "pp-v18-0206",
    "pp-v154-M137",
    "pp-v151-H322",
)
SETTINGS = [
    "--base-url",
    "https://api.deepseek.com/v1",
    "--model",
    "deepseek-flash",
    "--max-steps",
    "12",
    "--max-tokens",
    "12288",
    "--context-budget",
    "49152",
    "--history-steps",
    "4",
    "--max-images",
    "4",
    "--thinking",
    "--reasoning-effort",
    "low",
    "--reasoning-style",
    "short",
]


def queue(directory):
    tasks = []
    manifests = dict(HASHES)
    count = 1350
    if (directory / "extension.jsonl").exists():
        manifests["extension"] = EXTENSION_SHA
        count += EXTENSION_SIZE
    for name, digest in manifests.items():
        path = directory / (name + ".jsonl")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected {name} manifest")
        tasks.extend(records(path))
    if len(tasks) != count or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Queue size or task IDs changed")
    if [t["task_id"] for t in tasks[: len(PROBE_IDS)]] != list(PROBE_IDS):
        raise ValueError("Compatibility tasks changed")
    return tasks[len(PROBE_IDS) :]


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(path)


def initialize(meter, data, key, counter, cpus, workers):
    global usage, root, args
    with counter.get_lock():
        slot = counter.value
        counter.value += 1
    os.sched_setaffinity(0, cpus[slot % workers :: workers])
    usage, root = meter, data
    run.requests = usage
    args = jobs.parser(studio=True).parse_args(SETTINGS)
    args.api_key = key
    args.stop_on_format_error = True
    context.resources()


def check_result(d, summary):
    result = {
        "task": d.name,
        "eligible": False,
        "accepted": summary["accepted"],
        "steps": summary["steps"],
        "exclusions": summary["exclusions"],
        "stop": summary["stop"][:80],
        "with_reasoning": summary["steps_with_reasoning"],
        "verdict": summary["final_verdict"],
    }
    if not summary["accepted"] or summary["exclusions"]:
        return result
    gate = json.loads((d / "out/quality_gate.json").read_text())
    if (
        not summary["rendered"]
        or not (d / "out/final.mp4").stat().st_size
        or summary["final_verdict"] != "accept"
        or gate["verdict"] != "accept"
    ):
        raise ValueError(f"Inconsistent accepted video {d.name}")
    trace = d / "trace"
    stats = export_steps.export(d, 49152, summary, pairs=True, thinking="source")
    pairs = trace / "qwen_source.jsonl"
    checks = replay.check_training(pairs)
    result.update(saved=stats["saved"], peak=stats["peak_saved"], omitted=stats["omitted"])
    if not replay.matches_mode(checks, "on"):
        result["why"] = "no_valid_thinking_pairs"
        return result
    turns = json.loads((trace / "turns.json").read_text())
    code = False
    for row in records(pairs):
        turn = turns[row["step"] - 1]
        metadata = inspect_pair(row, turn)
        if metadata["reasoning_tokens"] > LONG:
            continue
        for op in turn["ops"]:
            if op["tool"] in ("write", "edit"):
                code |= any(item["path"].startswith("src/Segment_") for item in op["args"]["items"])
        for rel in row["images"]:
            path = (trace / rel).resolve()
            if not path.is_relative_to((trace / "snaps").resolve()) or not path.stat().st_size:
                raise ValueError(f"Invalid training image {d.name}")
    result["eligible"] = bool(code)
    if not code:
        result["why"] = "no_supervised_segment_action"
    result["mp4_sha256"] = hashlib.sha256((d / "out/final.mp4").read_bytes()).hexdigest()
    return result


def brief_for(task, saved=None):
    c = task["canvas"]
    inputs = (task["prompt"], c["width"], c["height"], c["durationInFrames"] // 30)
    for fn in (short.brief, short.brief_v1):
        text = fn(*inputs)
        if saved is None or text == saved:
            return fn, text
    raise ValueError("Unexpected user instruction. Keep the original teacher for resumed tasks.")


def collect(task):
    tid, c = task["task_id"], task["canvas"]
    usage.task = tid
    if shutil.disk_usage(root).free < 10 * 1024**3:
        usage.stop.set()
    if usage.stop.is_set():
        return None
    d = root / "videos" / tid
    d.mkdir(exist_ok=True)
    trace = d / "trace"
    manifest = trace / "teacher.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    message, brief = brief_for(task, saved["brief"] if saved else None)
    repeat_edit_path = saved is None or saved.get("repeat_edit_path", False)
    teacher = {
        "system": four.SYSTEM + short.REASONING,
        "settings": SETTINGS,
        "stop_on_format_error": args.stop_on_format_error,
        "tools": four.TOOLS,
        "brief": brief,
    }
    if repeat_edit_path:
        teacher["repeat_edit_path"] = True
    run.setup(d, task["prompt"], c["width"], c["height"], c["durationInFrames"] // 30)
    if saved is not None and saved != teacher:
        raise RuntimeError("Do not mix teacher configurations")
    atomic(manifest, teacher)
    report = d / "run_summary.json"
    if report.exists():
        previous = json.loads(report.read_text())
        if previous["stop"].startswith("model_error") and "task cost limit" not in previous["stop"]:
            report.rename(trace / f"interrupted-{time.time_ns()}.json")
    with short.profile(message=message, repeat_edit_path=repeat_edit_path):
        summary = json.loads(report.read_text()) if report.exists() else run.run_one(d, args)
        result = check_result(d, summary)
    result.update(micro_cny=usage.by_task[tid], time=time.time())
    if summary["stop"].startswith("model_error") and "task cost limit" not in summary["stop"]:
        usage.stop.set()
        return None
    return result


def inbox():
    path = Path("/tmp") / ("zsy-motion-inbox-" + os.environ["SLURM_JOB_ID"]) / "key"
    os.mkfifo(path, 0o600)
    print("READY", os.environ["SLURM_JOB_ID"], flush=True)
    signal.alarm(1200)
    try:
        with path.open() as channel:
            key = channel.readline(512).strip()
    finally:
        signal.alarm(0)
        path.unlink(missing_ok=True)
    if not key or not key.isascii() or any(ch.isspace() for ch in key):
        raise RuntimeError("Missing API authorization")
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", required=True, type=int)
    parser.add_argument("--limit", required=True, type=int)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--cap", required=True, type=float)
    options = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if not (
        1 <= options.goal <= TARGET
        and options.goal <= options.limit
        and 1 <= options.workers <= min(len(cpus), 32)
        and 0 < options.cap <= MAX_BATCH_CNY
    ):
        parser.error("Invalid quantity, budget or CPU allocation")
    if not os.environ.get("MT_TMP") or not Path.cwd().is_relative_to(Path(os.environ["MT_TMP"])):
        parser.error("Run only in the isolated Slurm environment")
    data = Path(os.environ["MT_ROOT"]) / "data"
    for sub in ("videos", "cards"):
        (data / sub).mkdir(exist_ok=True, parents=True)
    lock = (data / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tasks = queue(data / "queue")
    if options.limit > len(tasks):
        parser.error("Requested limit exceeds the verified manifest")
    tasks = tasks[: options.limit]
    ctx = mp.get_context("fork")
    meter = Meter(ctx, data / "usage.jsonl", round(options.cap * 1e6))
    cards = [json.loads(path.read_text()) for path in sorted((data / "cards").glob("*.json"))]
    done = {card["task"] for card in cards}
    if len(done) != len(cards) or not done <= {t["task_id"] for t in tasks}:
        raise ValueError("Refusing a shrinking or duplicate queue")
    accepted = sum(card["eligible"] for card in cards)
    pending = iter(t for t in tasks if t["task_id"] not in done)
    print("BATCH", vars(options), "finished", len(done), "eligible", accepted, flush=True)
    if accepted >= options.goal:
        return
    context.resources()
    key = inbox()
    inflight = {}
    with cf.ProcessPoolExecutor(
        max_workers=options.workers,
        mp_context=ctx,
        initializer=initialize,
        initargs=(meter, data, key, ctx.Value("i", 0), cpus, options.workers),
    ) as pool:
        while True:
            while (
                not meter.stop.is_set()
                and len(inflight) < options.workers
                and accepted + len(inflight) < options.goal
            ):
                task = next(pending, None)
                if not task:
                    break
                inflight[pool.submit(collect, task)] = task["task_id"]
            if not inflight:
                break
            for future in cf.wait(inflight, return_when=cf.FIRST_COMPLETED).done:
                tid = inflight.pop(future)
                if failure := future.exception():
                    meter.stop.set()
                    traceback.print_exception(failure)
                    continue
                card = future.result()
                if card is None:
                    continue
                atomic(data / "cards" / (tid + ".json"), card)
                accepted += card["eligible"]
                done.add(tid)
                print(
                    "RESULT",
                    tid,
                    card["eligible"],
                    card["exclusions"],
                    "qualified",
                    accepted,
                    "attempts",
                    len(done),
                    "spent",
                    round(meter.spent.value / 1e6, 5),
                    flush=True,
                )
    final = {
        "eligible": accepted,
        "attempts": len(done),
        "micro_cny": meter.spent.value,
        "paused": meter.stop.is_set(),
        "job": os.environ["SLURM_JOB_ID"],
        "time": time.time(),
    }
    append(data / "jobs.jsonl", final)
    print("COMPLETE", final, flush=True)
    if meter.stop.is_set():
        raise SystemExit(2)


if __name__ == "__main__":
    main()
