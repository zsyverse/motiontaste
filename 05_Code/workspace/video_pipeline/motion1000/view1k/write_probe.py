"""One isolated second reply from the same model-generated plan. No later actions."""

import argparse
import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path

from harness import short
from posttraining.files import require

from .generate import atomic
from .pack import read, rows, sha
from .rollout import MAX_REPLY, Trial
from .stream_io import emit, progress, take


def restore_plan(trial, parent, score):
    """Only the first assistant turn and its real tool feedback enter the prefix."""
    name = trial.name
    first = score["actions"][0]
    require(
        first["step"] == 1
        and first["tools"] == ["write"]
        and first["verdict"] == "partial"
        and first["stopped"]
        and score["task"] == name
        and len(score["actions"]) >= 2,
        "Expected an executed planning step",
    )
    turn = read(parent / name / "trace/turns.json")[0]
    (op,) = turn["ops"]
    args = op["args"]
    require(
        op["tool"] == "write" and [it["path"] for it in args["items"]] == ["video_plan.json"],
        "Not an isolated plan",
    )
    require(
        op == {"tool": "write", "args": args, **trial.workspace.execute("write", args)},
        "Planning feedback changed",
    )
    trial.turns = [turn]
    trial.usage = [first]


def run_probe(root, parent, out, expected, check_only):
    require(Path.cwd().is_relative_to(Path(os.environ["MT_TMP"])), "Use a renderer job")
    tasks = list(rows(root / "heldout.jsonl"))
    scores = read(parent / "scores.json")
    require(len(tasks) == len(scores) == 4, "Run the complete original batch")
    with short.profile(), tempfile.TemporaryDirectory(dir=os.environ["MT_TMP"]) as tmp:
        work = Path(tmp)
        trials = [Trial(t, work) for t in tasks]
        cache = work / "images"
        cache.mkdir()
        for trial, score in zip(trials, scores, strict=True):
            restore_plan(trial, parent, score)
        images = {}
        requests = [t.request(cache, images) for t in trials]
        packet = {"operation": "generate", "requests": requests, "images": images}
        fingerprint = sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()
        require(
            fingerprint == expected and all(r["cap"] == MAX_REPLY for r in requests),
            "Retry must exactly match the uncapped second input",
        )
        progress(matched=fingerprint, plans=len(requests), cap=2048)
        if check_only:
            return
        out.mkdir(parents=True, mode=0o700, exist_ok=False)
        emit(packet)
        replies = take()["responses"]
        proof = {
            "parent": parent.name,
            "scores_sha256": sha(parent / "scores.json"),
            "request": fingerprint,
            "cap": 2048,
            "max_output": MAX_REPLY,
            "forced": [],
        }
        for trial, reply in zip(trials, replies, strict=True):
            require(
                reply["cot"] is not None
                and reply["cot"] <= 2048
                and type(reply["forced"]) is bool
                and (not reply["forced"] or reply["cot"] == 2048),
                "Missing thinking-limit receipt",
            )
            if reply["forced"]:
                proof["forced"].append(trial.name)
            trial.observe(reply)
            row = trial.usage[-1]
            progress(
                task=trial.name,
                step=2,
                tokens=row["output"],
                cot=row["cot"],
                tools=row.get("tools"),
                result=trial.stop or row.get("verdict"),
            )
        atomic(out / "scores.json", [t.persist(out) for t in trials])
        atomic(out / "probe.json", proof)
        emit({"operation": "done"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int)
    parser.add_argument("digest")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    folder = Path(os.environ["MT_ROOT"]) / "work/closed"
    job = os.environ["SLURM_JOB_ID"]
    progress(job=job, phase="renderer_ready")
    run_probe(
        folder, folder / f"lora-{args.job}", folder / f"probe-lora-{job}", args.digest, args.check_only
    )
