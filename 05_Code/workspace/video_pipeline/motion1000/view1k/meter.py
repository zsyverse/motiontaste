"""Shared, crash-conservative spend accounting for the weekend Flash batch."""

import json
import os
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone

import requests

from harness.run import ModelError

URL = "https://api.deepseek.com/v1/chat/completions"
CST = timezone(timedelta(hours=8))


def records(path):
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def append(path, row):
    with path.open("a") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def charges(path):
    """A pending call remains charged at its upper bound across process restarts."""
    events = {}
    for row in records(path):
        key = row["id"]
        before = events.get(key)
        if row["pending"]:
            if before:
                raise ValueError("Duplicate reservation")
        elif not before or not before["pending"] or before["task"] != row["task"]:
            raise ValueError("Unmatched call in usage log")
        events[key] = row
    return list(events.values())


def estimate(data):
    usage = data["usage"]
    prompt = int(usage["prompt_tokens"])
    output = int(usage["completion_tokens"])
    hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    if not (0 <= hit <= prompt <= 65536 and 0 <= output <= 12288):
        raise ValueError("Usage outside reservation")
    return {
        "model": data["model"],
        "input": prompt,
        "output": output,
        "hit": hit,
        "reasoning": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "micro_cny": prompt - hit + (hit + 49) // 50 + 4 * output,
        "uncertain": False,
    }


class Meter:
    """Only one process owns each video. All processes share the same cap."""

    RequestException = requests.RequestException

    def __init__(self, ctx, path, cap):
        self.path = path
        self.condition = ctx.Condition()
        self.stop = ctx.Event()
        self.by_task = Counter()
        for entry in charges(path):
            self.by_task[entry["task"]] += entry["micro_cny"]
        self.spent = ctx.Value("q", sum(self.by_task.values()), lock=False)
        self.held = ctx.Value("q", 0, lock=False)
        self.cap = cap
        self.task = None

    def reserve(self, amount):
        with self.condition:
            while True:
                now = datetime.now(CST)
                if now.date().isoformat() != "2026-12-20" or (self.path.parent / "PAUSE").exists():
                    self.stop.set()
                if self.stop.is_set() or self.spent.value + amount > self.cap:
                    self.stop.set()
                    raise ModelError("api", "HTTP 400: batch paused")
                if self.by_task[self.task] >= 180000:
                    raise ModelError("api", "HTTP 400: task cost limit")
                if self.spent.value + self.held.value + amount <= self.cap:
                    break
                self.condition.wait(timeout=15)
            row = {
                "id": uuid.uuid4().hex,
                "task": self.task,
                "pending": True,
                "time": now.isoformat(),
                "micro_cny": amount,
                "uncertain": True,
            }
            append(self.path, row)
            self.held.value += amount
            return row

    def post(self, url, **kw):
        data = kw["json"]
        if (
            url != URL
            or data["model"] != "deepseek-flash"
            or data.get("reasoning_effort") != "low"
            or data.get("thinking", {}).get("type") == "disabled"
            or not 1 <= data["max_tokens"] <= 12288
        ):
            raise ValueError("Unexpected endpoint, model or reasoning configuration")
        amount = 65536 + 4 * data["max_tokens"]
        row = self.reserve(amount)
        kw.update(timeout=(20, 420), allow_redirects=False)
        try:
            response = requests.post(url, **kw)
            status = row["status"] = response.status_code
            if status == 200:
                try:
                    row.update(estimate(response.json()))
                except (KeyError, TypeError, ValueError):
                    self.stop.set()
                    raise ModelError("api", "HTTP 400: incomplete billing metadata") from None
            elif 400 <= status < 500:
                row.update(micro_cny=0, uncertain=False)
                if status not in (408, 429):
                    self.stop.set()
            return response
        finally:
            with self.condition:
                row.update(pending=False, end=time.time())
                append(self.path, row)
                self.held.value -= amount
                self.spent.value += row["micro_cny"]
                self.by_task[self.task] += row["micro_cny"]
                self.condition.notify_all()
