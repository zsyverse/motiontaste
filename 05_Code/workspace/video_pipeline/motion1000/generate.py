"""Run an explicit Motion1000 queue with the existing three-tool harness. Read only an environment key."""

import argparse
import fcntl
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import requests

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import run, three

if __package__:
    from .choose import M, records
else:
    from choose import M, records

H = Path(__file__).resolve().parent
P = H.parent
EXTRA = """\nFor this short single-segment brief, be economical. Aim at 100-350 reasoning tokens on a plan (decisions and timing only), 50-180 on code and 20-100 on a repair. Think briefly before each action. No code drafts in reasoning. Act immediately after the decision.
Use an efficient complete plan, just the required schema, short strings and one continuous shot where appropriate. Make the animation readable and polished, preserving every action in the brief. First write video_plan.json. Then write both src/Shared.tsx (export {}; if unnecessary) and a complete, self-contained src/Segment_1.tsx together in the next write. Aim at 100-150 concise readable TSX lines using loops, reusable shapes and data. Prefer typed numbers, ordinary SVG and positioned text. Use one or two precise substitutions from the latest file when correcting a specific problem. Verify the path. After ACCEPT, use finish promptly."""
ledger = H / "teacher_usage.jsonl"
local = threading.local()
lock = threading.Lock()
stop = threading.Event()


class Meter:
    RequestException = requests.RequestException

    def __init__(self, cap):
        self.cap = cap
        self.reserved = 0
        self.expense = 0
        self.per_task = {}
        for r in records(ledger) if ledger.exists() else []:
            self.expense += r["micro_cny"]
            self.per_task[r["task"]] = self.per_task.get(r["task"], 0) + r["micro_cny"]

    def post(self, url, **kw):
        body = kw["json"]
        if url != "https://api.deepseek.com/v1/chat/completions" or body["model"] != "deepseek-flash":
            raise ValueError("Unmetered endpoint or model")
        if body.get("reasoning_effort") != "low" or body.get("thinking", {}).get("type") == "disabled":
            raise ValueError("This pilot requires thinking and low effort")
        t = local.task
        reserve = 65536 + 4 * body["max_tokens"]
        with lock:
            if stop.is_set() or (self.expense + self.reserved + reserve) > self.cap:
                stop.set()
                raise run.ModelError("api", "HTTP 400: local budget pause")
            if self.per_task.get(t, 0) > 300000:
                raise run.ModelError("api", "HTTP 400: per-task cost pause")
            self.reserved += reserve
        info = dict(task=t, time=time.strftime("%F %T"), micro_cny=reserve, uncertain=True)
        try:
            r = requests.post(url, **kw)
            info["status"] = r.status_code
            if r.status_code == 200:
                data = r.json()
                usage = data["usage"]
                prompt = int(usage["prompt_tokens"])
                comp = int(usage["completion_tokens"])
                hit = int(usage.get("prompt_cache_hit_tokens") or 0)
                if not (prompt >= hit >= 0 and comp >= 0):
                    raise ValueError("Invalid usage counters")
                info.update(
                    model=data.get("model"),
                    input=prompt,
                    output=comp,
                    hit=hit,
                    reasoning=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    micro_cny=prompt - hit + 4 * comp + (hit + 49) // 50,
                    uncertain=False,
                )
            else:
                info.update(micro_cny=0, uncertain=False)
                if r.status_code in (401, 402, 403):
                    stop.set()
            return r
        finally:
            with lock:
                self.reserved -= reserve
                self.expense += info["micro_cny"]
                self.per_task[t] = self.per_task.get(t, 0) + info["micro_cny"]
                with ledger.open("a") as f:
                    f.write(json.dumps(info) + "\n")
                    f.flush()
                    os.fsync(f.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("queue", type=Path)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument(
        "--cap",
        type=float,
        required=True,
        help="Cumulative project ceiling, CNY at Dec 19 weekend rates",
    )
    parser.add_argument("--retry", action="store_true")
    opt = parser.parse_args()
    if not (0 < opt.cap <= 74 and 1 <= opt.parallel <= 16):
        parser.error("Use a cap in (0, 74] and 1-16 workers")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("Missing DEEPSEEK_API_KEY")
    guard = (H / "queue.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    q = opt.queue.resolve()
    rows = list(records(q))
    ids = {t["task_id"] for t in rows}
    if len(rows) != len(ids) or ids & {t["task_id"] for t in records(M / "tasks_200.jsonl")}:
        parser.error("Duplicate or existing tasks")
    source = H / "extra800.jsonl" if (H / "extra800.jsonl").is_file() else H / "pilot16.jsonl"
    allowed = {t["task_id"]: t for t in records(source)}
    if not ids or any(allowed.get(t["task_id"]) != t for t in rows):
        parser.error("Queue does not match the reviewed manifest")
    os.chdir(P)
    os.environ.pop("HARNESS_API_KEY", None)
    os.environ["RENDER_CONCURRENCY"] = "1"
    old = run.run_one
    meter = Meter(round(1e6 * opt.cap))
    run.requests = meter

    def guarded(d, args):
        local.task = d.name
        if shutil.disk_usage(H).free < 2.5 * 1024**3:
            stop.set()
        if stop.is_set():
            raise RuntimeError("Dispatch paused, inspect API status, disk and usage ledger")
        manifest = {
            "instruction": EXTRA,
            "system": three.SYSTEM + run.SHORT_REASONING,
            "teacher_model": "deepseek-flash",
        }
        path = d / "trace" / "teacher.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError(f"Pilot configuration changed: {d.name}")
        else:
            path.write_text(json.dumps(manifest, indent=2))
        try:
            s = old(d, args)
        except Exception:
            stop.set()
            raise
        print(
            time.ctime(),
            d.name,
            s["stop"][:80],
            s["accepted"],
            s["steps"],
            s["llm_usage"]["completion_tokens"],
            round(meter.expense / 1e6, 3),
            flush=True,
        )
        return s

    run.run_one = guarded
    with three.profile():
        run.SHORT_REASONING += EXTRA
        run.main(
            [
                "--tasks",
                str(q),
                "--batch-dir",
                str(H / "videos"),
                "--parallel",
                str(opt.parallel),
                "--base-url",
                "https://api.deepseek.com/v1",
                "--model",
                "deepseek-flash",
                "--max-steps",
                "15",
                "--max-tokens",
                "16384",
                "--context-budget",
                "49152",
                "--history-steps",
                "4",
                "--thinking",
                "--reasoning-effort",
                "low",
                "--reasoning-style",
                "short",
            ]
            + (["--retry-model-errors"] if opt.retry else [])
        )


if __name__ == "__main__":
    main()
