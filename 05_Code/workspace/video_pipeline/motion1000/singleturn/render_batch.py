"""Replay one immutable write per answer in the isolated renderer, with no model retries."""

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

from harness import context, protocol, run, short
from harness.results import decision_verdict, diagnostic
from posttraining.files import require

from ..view1k.pack import read, sha
from ..view1k.score_actions import parse
from .prompts import PLAN, TARGETS
from .single_response import content_hash, fingerprint


def extract(row, kind):
    if not row:
        return None, "missing_answer"
    if not row["stopped"]:
        return None, "length"
    if not row["thinking"] or not row.get("cot"):
        return None, "no_thought"
    require(row["action_sha256"] == content_hash(row["action"]), "Action content changed")
    try:
        calls, fixes = parse(row["action"])
    except protocol.InvalidCall as e:
        return None, e.kind
    except (ValueError, TypeError, RecursionError):
        return None, "parse_error"
    if fixes or len(calls) != 1 or calls[0]["name"] != "write":
        return None, "wrong_call"
    a = calls[0]["arguments"]
    if [item["path"] for item in a["items"]] != list(TARGETS[kind]):
        return None, "wrong_files"
    return a, None


def checked(ws, args):
    op = {"tool": "write", "args": args, **ws.execute("write", args)}
    record = {"verdict": decision_verdict([op]), "detail": diagnostic(op)}
    if "state_hash" in op:
        record["state"] = op["state_hash"]
    if op.get("images"):
        record["snaps"] = [p["snap"] for p in op["images"]]
    return record


def replay(case, ws, mode):
    out = {
        "i": case["i"],
        "task": case["task"]["task_id"],
        "input": fingerprint(case),
        "stage": mode,
        "plan_pass": None,
        "parsed": False,
        "preview": False,
        "accepted": False,
    }
    if case.get("plan") is not None or case.get("planner") is not None:
        require(mode == "scene", "Unexpected plan in a direct request")
        out["plan_pass"] = False
        if case["plan"] is not None:
            args = {"items": [{"path": PLAN, "content": case["plan"]}]}
        else:
            args, issue = extract(case["planner"], "plan")
            if issue:
                return {**out, "verdict": "plan_" + issue}
        planning = checked(ws, args)
        out["planner"] = planning
        if planning["verdict"] != "partial" or ws.compile_errors():
            require(case.get("plan") is None, "Frozen reference plan did not compile")
            return {**out, "verdict": "invalid_plan", "detail": planning["detail"]}
        out["plan_pass"] = True
    elif mode == "scene":
        return {**out, "plan_pass": False, "verdict": "missing_plan"}
    args, issue = extract(case.get("reply"), mode)
    if issue:
        return {**out, "verdict": issue}
    out["parsed"] = True
    out.update(checked(ws, args))
    if mode == "plan":
        out["plan_pass"] = out["verdict"] == "partial" and not ws.compile_errors()
        out["accepted"] = out["plan_pass"]
        return out
    out["preview"] = out["verdict"] == "accept"
    if out["preview"]:
        # This is a technical check by the evaluator. No model finish action is inferred.
        result = ws.verify()
        gate = read(ws.d / "out/quality_gate.json")
        require(gate["verdict"] == result["verdict"], "Contradictory quality checks")
        out["gate"] = result["verdict"]
        out["accepted"] = result["accepted"] and gate["verdict"] == "accept"
        if not out["accepted"]:
            out["verdict"] = "gate_" + result["verdict"]
            out["detail"] = result["report"][:340]
    return out


def attempt(case, mode, root):
    task = case["task"]
    name = task["task_id"]
    require(re.fullmatch(r"[A-Za-z0-9_-]+", name), "Invalid ID")
    folder = root / name
    if (folder / "result.json").is_file():
        old = read(folder / "result.json")
        require(old["input"] == fingerprint(case) and old["stage"] == mode, "Different previous answer")
        for rel, digest in old["files"].items():
            require(
                (folder / rel).resolve().is_relative_to(folder.resolve())
                and sha(folder / rel) == digest,
                "Artifact changed on resume",
            )
        return old
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=os.environ["MT_TMP"]) as tmp, short.profile():
        d = Path(tmp)
        c = task["canvas"]
        require(c["fps"] == 30 and c["durationInFrames"] % 30 == 0, "Invalid frame count")
        run.setup(d, task["prompt"], c["width"], c["height"], c["durationInFrames"] // 30)
        ws = short.Studio(d, 4)
        outcome = replay(case, ws, mode)
        files = list(TARGETS["direct"])
        if (d / "out/quality_gate.json").is_file():
            files.append("out/quality_gate.json")
        if outcome["accepted"] and mode != "plan":
            require((d / "out/final.mp4").stat().st_size > 0, "Missing verified video")
            files.append("out/final.mp4")
        for snap in outcome.get("snaps", []):
            context.image_path(d / "trace", snap)
            files.append("trace/" + snap)
        outcome["files"] = {}
        with tempfile.TemporaryDirectory(dir=root) as staging:
            temp = Path(staging) / name
            temp.mkdir()
            for rel in files:
                path = d / rel
                if path.is_file():
                    require(path.resolve() == path and path.stat().st_size > 0, "Unexpected artifact")
                    (temp / rel).parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(path, temp / rel)
                    outcome["files"][rel] = sha(temp / rel)
            outcome["seconds"] = round(time.monotonic() - start, 3)
            (temp / "result.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=1) + "\n")
            temp.rename(folder)
    return outcome


def main(path, root, workers):
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("MT_RENDER_ID")
    require(
        Path.cwd().is_relative_to(Path(os.environ["MT_TMP"]))
        and job
        and Path(shutil.which("node")).resolve() == Path(os.environ["MT_TMP"]) / "bin/node",
        "Requires the isolated renderer and a job identifier",
    )
    root.mkdir(exist_ok=True, parents=True)
    doc = read(path)
    cases = doc["cases"]
    mode = doc.get("mode", "scene" if doc.get("planner") else "direct")
    require(1 <= workers <= 10 and mode in TARGETS, "Worker count or stage")
    require(
        len(cases) == len({c["task"]["task_id"] for c in cases}) > 0, "Duplicate or empty render list"
    )
    print("BATCH", len(cases), sha(path), flush=True)
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        work = [pool.submit(attempt, c, mode, root) for c in cases]
        counts = Counter()
        for done in cf.as_completed(work):
            record = done.result()
            counts[record["verdict"]] += 1
            print(record["task"], record["verdict"], record["seconds"], flush=True)
        scores = [f.result() for f in work]
    summary = {
        "source": sha(path),
        "mode": mode,
        "job": job,
        "attempts": len(scores),
        "accepted": sum(r["accepted"] for r in scores),
        "counts": dict(counts),
        "scores": scores,
    }
    if doc.get("model") == "teacher":
        require(all(r["accepted"] for r in scores), "Could not reproduce positive controls")
    dest = root / "summary.json"
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    temp.replace(dest)
    print("FINISHED", summary["accepted"], "of", len(scores), dict(counts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    main(a.path, a.output, a.workers)
