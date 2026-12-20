"""Closed-loop evaluation. The model gets the task and its own history, no teacher actions."""

import argparse
import base64
import os
import shutil
import tempfile
from pathlib import Path

from harness import context, four, run, short
from harness.results import decision_verdict
from posttraining.files import require

from .challenge import challenge
from .generate import atomic
from .pack import read, rows, sha, store_image
from .score_actions import parse
from .stream_io import emit, progress, take

STEPS = 6
TOTAL = 24576
MAX_REPLY = 12288


class Trial:
    def __init__(self, task, directory):
        self.name = task["task_id"]
        self.directory = directory / self.name
        c = task["canvas"]
        self.prompt = short.brief(task["prompt"], c["width"], c["height"], c["durationInFrames"] // 30)
        run.setup(self.directory, task["prompt"], c["width"], c["height"], c["durationInFrames"] // 30)
        self.workspace = short.Studio(self.directory, 4)
        self.turns = []
        self.usage = []
        self.stop = None

    def restore(self, source, score):
        """Rebuild a timed-out workspace. Even a different preview invalidates the continuation."""
        trace = source / self.name / "trace"
        turns = read(trace / "turns.json")
        actions = score["actions"]
        used = sum(step["output"] for step in actions)
        require(
            score["task"] == self.name
            and score["stop"] == "step_limit"
            and not score["accepted"]
            and len(actions) == len(turns) == STEPS
            and used < TOTAL,
            "Only a six-step timeout with unspent tokens can be extended",
        )
        images = []
        for step, (turn, record) in enumerate(zip(turns, actions, strict=True), 1):
            ops = turn["ops"]
            require(
                record["step"] == step
                and record["stopped"]
                and [o["tool"] for o in ops] == record["tools"]
                and record["verdict"] == decision_verdict(ops) != "finish",
                "Invalid earlier step",
            )
            for op in ops:
                tool, args = op["tool"], op["args"]
                result = self.workspace.execute(tool, args)
                require(
                    op == {"tool": tool, "args": args, **result},
                    f"{self.name} step {step}: changed tool feedback",
                )
                for image in result.get("images", []):
                    name = image["snap"]
                    digest = sha(context.image_path(trace, name))
                    require(
                        digest == sha(context.image_path(self.directory / "trace", name)),
                        f"{self.name} step {step}: changed image",
                    )
                    images.append(digest)
        self.turns, self.usage = turns, list(actions)
        return {
            "task": self.name,
            "turns_sha256": sha(trace / "turns.json"),
            "images": images,
            "spent": used,
            "remaining": TOTAL - used,
        }

    def request(self, cache, media):
        messages = run.to_messages(self.turns, self.prompt)
        messages[0]["content"] = four.SYSTEM + short.REASONING
        template = context.resources()[1]
        text = template.render(
            messages=messages,
            tools=[{"type": "function", "function": t} for t in four.TOOLS],
            enable_thinking=True,
            add_generation_prompt=True,
        )
        snapshots = []
        for msg in messages:
            if isinstance(msg["content"], list):
                for item in msg["content"]:
                    if item["type"] != "image":
                        continue
                    name = store_image(self.directory / "trace", item["file"], cache)
                    snapshots.append(name)
                    media[name] = base64.b64encode((cache / name).read_bytes()).decode()
        require(
            text.endswith("<think>\n") and text.count("<|image_pad|>") == len(snapshots),
            "Invalid generation prefix",
        )
        remaining = TOTAL - sum(r["output"] for r in self.usage)
        return {"task": self.name, "text": text, "images": snapshots, "cap": min(remaining, MAX_REPLY)}

    def observe(self, reply):
        require(reply["task"] == self.name, "Response/task mismatch")
        payload = reply["text"]
        thought, closed, body = payload.partition("</think>")
        record = {
            "output": reply["output"],
            "input": reply["input"],
            "cot": reply["cot"],
            "stopped": reply["stopped"],
            "step": len(self.usage) + 1,
        }
        self.usage.append(record)
        if not reply["stopped"]:
            self.stop = "length"
            return
        if not closed or not thought.strip() or "</think>" in body:
            self.stop = "no_thought"
            return
        try:
            calls, _ = parse(body)
        except (ValueError, TypeError, RecursionError):
            self.stop = "bad_format"
            return
        ops = []
        for call in calls:
            name, args = call["name"], call["arguments"]
            result = self.workspace.execute(name, args)
            ops.append({"tool": name, "args": args, **result})
        self.turns.append(
            {
                "content": body.partition("<tool_call>")[0].strip(),
                "ops": ops,
                "reasoning_content": thought.strip(),
                "text": thought.strip(),
            }
        )
        record["tools"] = [op["tool"] for op in ops]
        record["verdict"] = decision_verdict(ops)
        if record["verdict"] == "finish":
            gate = read(self.directory / "out/quality_gate.json")
            self.stop = gate["verdict"]
        elif sum(t["output"] for t in self.usage) >= TOTAL:
            self.stop = "total_limit"

    def persist(self, dest):
        target = dest / self.name
        video = self.directory / "out/final.mp4"
        is_accepted = self.stop == "accept" and video.is_file()
        report = {
            "task": self.name,
            "accepted": is_accepted,
            "stop": self.stop or "step_limit",
            "actions": self.usage,
            "video_sha256": sha(video) if is_accepted else None,
        }
        atomic(self.directory / "trace/turns.json", self.turns)
        atomic(self.directory / "result.json", report)
        shutil.copytree(self.directory, target)
        return report


def run_trials(tasks, out, reference=None, *, extend=None, check_only=False):
    require(Path.cwd().is_relative_to(Path(os.environ["MT_TMP"])), "Use the isolated renderer job")
    require(not check_only or extend, "Need a previous job to check")
    require(not (extend and reference), "Teacher actions cannot be used in a continuation")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    require(0 < len(tasks) <= 4 and len({t["task_id"] for t in tasks}) == len(tasks), "Trial size")
    with short.profile(), tempfile.TemporaryDirectory(dir=os.environ["MT_TMP"]) as tmp:
        work = Path(tmp)
        cache = work / "images"
        cache.mkdir()
        if extend:
            scores = read(extend / "scores.json")
            require(
                [s["task"] for s in scores] == [t["task_id"] for t in tasks],
                "Changed task order",
            )
            trials = []
            proofs = []
            for task, score in zip(tasks, scores, strict=True):
                if score["stop"] == "step_limit":
                    trial = Trial(task, work)
                    proofs.append(trial.restore(extend, score))
                    trials.append(trial)
                    progress(restored=trial.name, images=len(proofs[-1]["images"]))
            atomic(
                out / "continuation.json",
                {
                    "parent": extend.name,
                    "scores_sha256": sha(extend / "scores.json"),
                    "steps": STEPS * 2,
                    "total": TOTAL,
                    "proofs": proofs,
                },
            )
            if check_only:
                return
        else:
            trials = [Trial(t, work) for t in tasks]
        sent = set()
        start = STEPS if extend else 0
        for i in range(start, start + STEPS):
            active = [t for t in trials if not t.stop]
            if not active:
                break
            media = {}
            requests = [t.request(cache, media) for t in active]
            packet = {
                "operation": "generate",
                "requests": requests,
                "images": {k: v for k, v in media.items() if k not in sent},
            }
            sent.update(media)
            progress(round=i + 1, active=len(requests), new_images=len(packet["images"]))
            if reference is not None:
                responses = [mock_teacher(reference, t.name, i) for t in active]
            else:
                emit(packet)
                responses = take()["responses"]
            for trial, response in zip(active, responses, strict=True):
                trial.observe(response)
                item = trial.usage[-1]
                progress(
                    task=trial.name,
                    step=i + 1,
                    tokens=item["output"],
                    cot=item["cot"],
                    tools=item.get("tools"),
                    result=trial.stop or item.get("verdict"),
                )
        reports = [t.persist(out) for t in trials]
        atomic(out / "scores.json", reports)
        passed = sum(r["accepted"] for r in reports)
        progress(finished=True, accepted=passed, total=len(trials))
        if reference is not None:
            require(passed == len(trials), "Teacher replay must finish")


def mock_teacher(reference, name, idx):
    """Test only. Read known actions from a separate, training-side diagnostic case."""
    path = reference / name / "trace/agent.json"
    agent = read(path)
    messages = agent["messages"]
    text = context.resources()[1].render(
        messages=messages,
        tools=[{"type": "function", "function": t} for t in agent["tools"]],
        enable_thinking=True,
        add_generation_prompt=False,
    )
    target = text.split("<|im_start|>assistant\n<think>\n")[idx + 1].partition("<|im_end|>")[0]
    encode = context.resources()[0].encode
    return {
        "task": name,
        "text": target,
        "stopped": True,
        "input": 0,
        "output": len(encode(target).ids),
        "cot": len(encode(target.partition("</think>")[0]).ids),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tasks", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--extend", type=Path)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    tasks = list(rows(args.tasks))
    progress(job=os.environ["SLURM_JOB_ID"], phase="renderer_ready")
    run_trials(tasks, args.out, args.replay, extend=args.extend, check_only=args.check_only)
    if not args.extend:
        challenge(Path(os.environ["MT_ROOT"]), tasks, args.out, mock_teacher if args.replay else None)
    if not args.replay and not args.check_only:
        emit({"operation": "done"})
