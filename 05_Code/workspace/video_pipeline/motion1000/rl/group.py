"""From single rollouts to a scored group.

verl asks for the reward of each rollout as soon as it ends, but preference needs all
delivered movies of the group. Groups.join() holds a rollout until its group is complete,
Guard stops a run whose judge no longer answers, and score() turns failures into a group
without a gradient.
"""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from posttraining.files import require

from . import reward


def score(members, ask, *, opponents=None):
    """Rows for one complete group, saved next to each rollout as reward.json.

    `members` holds {"task", "directory", "stop", "state", "error"}. When a rollout lost its
    environment or the judge fails, every rollout of the group gets 0: equal rewards
    give no advantage, so a missing judgement is never read as a bad movie.
    """
    task = members[0]["task"]
    try:
        failed = [m["error"] for m in members if m.get("error")]
        require(not failed, f"environment: {failed[0] if failed else ''}")
        rows = reward.score_group(
            task, [(m["directory"], m) for m in members], ask, opponents=opponents
        )
        skipped = ""
    except Exception as exc:  # noqa: BLE001  whatever the judge client raises
        skipped = f"{type(exc).__name__}: {str(exc)[:300]}"
        rows = [{"delivered": False, "why": "", "reward": 0.0} for _ in members]
    names = [Path(m["directory"]).name for m in members]
    for member, row in zip(members, rows, strict=True):
        row["skipped"] = skipped
        if Path(member["directory"]).is_dir():
            saved = {**row, "task": task["task_id"], "group": names, "opponents": opponents}
            Path(member["directory"], "reward.json").write_text(
                json.dumps(saved, ensure_ascii=False, indent=1)
            )
    return rows


class Guard:
    """Stops the run when the judge has failed for `limit` groups in a row, e.g. on a used-up quota.

    Without it every later group is skipped and the trainer goes on without learning.
    """

    def __init__(self, score, limit=3):
        self.score, self.limit = score, limit
        self.failures, self.lock = 0, threading.Lock()

    def __call__(self, members):
        rows = self.score(members)
        if any(m.get("error") for m in members) or not (
            rows[0]["skipped"] or any(r["delivered"] for r in rows)
        ):
            return rows  # the judge was not asked
        with self.lock:
            self.failures = self.failures + 1 if rows[0]["skipped"] else 0
            if self.failures >= self.limit:
                raise RuntimeError(
                    f"Reward judge failed for {self.failures} groups in a row: {rows[0]['skipped']}"
                )
        return rows


class Groups:
    """Holds the rollouts of a brief until all `size` have ended, then scores them together."""

    def __init__(self, size, score, *, jobs=4, wait=6 * 3600):
        self.size, self.score, self.wait = size, score, wait
        self.pool = ThreadPoolExecutor(jobs)
        self.open = {}

    async def join(self, key, member):
        loop = asyncio.get_running_loop()
        members, done = self.open.setdefault(key, ([], loop.create_future()))
        place = len(members)
        members.append(member)
        if len(members) == self.size:
            del self.open[key]
            try:
                done.set_result(await loop.run_in_executor(self.pool, self.score, members))
            except Exception as exc:  # noqa: BLE001  every waiting rollout must see the failure
                done.set_exception(exc)
        try:
            rows = await asyncio.wait_for(asyncio.shield(done), self.wait)
        except TimeoutError:
            raise RuntimeError(
                f"Only {len(members)} of {self.size} rollouts of {key} arrived"
            ) from None
        return rows[place]
