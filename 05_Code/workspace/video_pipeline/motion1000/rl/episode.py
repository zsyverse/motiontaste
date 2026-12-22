"""One rollout in the four-tool environment, run in its own process.

The trainer keeps the token stream. This side keeps the workspace: it reads each raw
reply, applies the stop rules of the closed-loop evaluation, runs the tools and
returns the messages the model reads next.

    python3 -B -m motion1000.rl.episode        (started by Remote, one JSON object per line)
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from harness import context, four, run, short
from harness.jobs import _seconds
from harness.results import decision_verdict, verdict
from harness.task import ROOT
from posttraining.files import require

from ..view1k.score_actions import parse

BUDGET = {"steps": 6, "total": 24576, "reply": 12288}  # the closed-loop evaluation budget
CONTEXT = 49152
END = "<|im_end|>"
TOOLS = [{"type": "function", "function": tool} for tool in four.TOOLS]


def atomic(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(path)


def settled(state, ops):
    """State of the workspace after `ops`: the last automatic check of a saved change.

    A rejected call changes no file and a view checks nothing, so both leave the state alone.
    "failed" is code that does not pass its checks. Before any plan has passed it stays None.
    """
    for op in ops:
        if op["tool"] not in ("write", "edit") or not op.get("result", "").startswith("Saved "):
            continue
        try:
            label = verdict(op)
        except ValueError:
            label = "failed"
        if label == "partial":
            state = "plan"
        elif label != "failed" or state:
            state = label
    return state


def layout(task):
    c = task["canvas"]
    return c["width"], c["height"], _seconds(c["durationInFrames"] / c["fps"])


def conversation(turns, task, trace=None):
    """The stored conversation in the form the chat template renders. Images become file paths."""
    messages = run.to_messages(turns, short.brief(task["prompt"], *layout(task)))
    messages[0]["content"] = four.SYSTEM + short.REASONING
    for message in messages:
        if message["role"] == "assistant":
            message["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for c in message["tool_calls"]
            ]
        elif isinstance(message["content"], list):
            message["content"] = [
                {"type": "image", "image": str(context.image_path(trace, part["file"]))}
                if part["type"] == "image"
                else part
                for part in message["content"]
            ]
    return messages


class Episode:
    """Use short.profile(). observe() returns new messages or None after the last turn."""

    def __init__(self, task, directory, *, steps, total, reply, images=4):
        self.task, self.directory = task, Path(directory)
        self.steps, self.total, self.reply = steps, total, reply
        run.setup(self.directory, task["prompt"], *layout(task))
        self.workspace = short.Studio(self.directory, images)
        self.turns, self.rows, self.replies = [], [], []
        self.stop = self.state = None

    def spent(self):
        return sum(row["output"] for row in self.rows)

    def cap(self):
        return min(self.total - self.spent(), self.reply)

    def observe(self, reply):
        require(not self.stop, "The rollout has ended")
        raw = reply["text"]
        row = {"step": len(self.rows) + 1, "output": reply["output"], "stopped": reply["stopped"]}
        self.rows.append(row)
        self.replies.append(raw)
        if not reply["stopped"]:
            self.stop = "length" if reply["output"] else "context_limit"
            return None
        thought, closed, body = raw.partition("</think>")
        if not closed or not thought.strip() or "</think>" in body:
            self.stop = "no_thought"
            return None
        try:
            calls, _ = parse(body)
        except (ValueError, TypeError, RecursionError):
            self.stop = "bad_format"
            return None
        ops = []
        for call in calls:
            result = self.workspace.execute(call["name"], call["arguments"])
            ops.append({"tool": call["name"], "args": call["arguments"], **result})
        known = len(conversation(self.turns, self.task, self.directory / "trace"))
        self.turns.append(
            {
                "content": body.partition("<tool_call>")[0].strip(),
                "ops": ops,
                "reasoning_content": thought.strip(),
                "text": thought.strip(),
            }
        )
        row["tools"] = [op["tool"] for op in ops]
        self.state = settled(self.state, ops)
        try:
            row["verdict"] = decision_verdict(ops)
        except ValueError:
            row["verdict"] = "error"
        if row["verdict"] == "finish":
            self.stop = json.loads((self.directory / "out/quality_gate.json").read_text())[
                "verdict"
            ]
            self.state = self.stop
        elif self.spent() >= self.total:
            self.stop = "total_limit"
        elif len(self.rows) >= self.steps:
            self.stop = "step_limit"
        if self.stop:
            return None
        new = conversation(self.turns, self.task, self.directory / "trace")[known:]
        require(len(new) >= 2 and new[-1]["role"] == "tool", "A tool call returned nothing to read")
        return new

    def record(self, **extra):
        require(self.stop and self.rows, "The rollout has not ended")
        result = {
            **extra,
            "task": self.task["task_id"],
            "stop": self.stop,
            "state": self.state,
            "output": self.spent(),
            "turns": self.rows,
            "replies": self.replies,
        }
        atomic(self.directory / "trace/turns.json", self.turns)
        atomic(self.directory / "rollout.json", result)
        return result


def serve(source, wire):
    """Answer each reply with {"messages", "cap"}, the final {"record"}, or one {"error"}."""

    def send(obj):
        wire.write(json.dumps(obj, ensure_ascii=False) + "\n")
        wire.flush()

    try:
        start = json.loads(source.readline())
        with short.profile():
            episode = Episode(start["task"], start["directory"], **start["budget"])
            for line in source:
                new = episode.observe(json.loads(line))
                if new is None:
                    send({"record": episode.record(**start["extra"])})
                    return
                send({"messages": new, "cap": episode.cap()})
    except Exception as exc:  # noqa: BLE001  the trainer decides what an environment failure means
        send({"error": f"{type(exc).__name__}: {str(exc)[:300]}"})


class Remote:
    """The trainer's end of one rollout. step() blocks until the environment answers."""

    def __init__(self, task, directory, budget=BUDGET, **extra):
        directory = Path(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        require(
            not directory.exists(), f"{directory} exists: a rollout starts from an empty workspace"
        )
        self.log = directory.with_name(directory.name + ".log").open("w")
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-m", "motion1000.rl.episode"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
        )
        self.write(
            {
                "task": task,
                "directory": str(directory),
                "budget": budget,
                "extra": {**budget, **extra},
            }
        )

    def write(self, message):
        try:
            self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass  # the environment is gone: the next read reports it

    def step(self, reply):
        """Send one reply. Returns {"messages", "cap"} or {"record"}. Raises on failure."""
        self.write(reply)
        try:
            line = self.process.stdout.readline()
        except ValueError:
            line = ""
        if not line:
            raise RuntimeError(f"The environment exited without an answer, see {self.log.name}")
        answer = json.loads(line)
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.log.close()


if __name__ == "__main__":
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # whatever the tools print goes to the log, never into the protocol
    serve(sys.stdin, answers)
