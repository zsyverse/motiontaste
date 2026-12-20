"""Portable verifier for trajectories.jsonl plus videos/. Uses only the standard library."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def check(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root, count):
    totals = Counter()
    tasks, sources, movies, prompts = set(), set(), set(), set()
    with (root / "trajectories.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            r = json.loads(line)
            tid = r["task_id"]
            ids = set(r["task"]["meta"]["source_ids"])
            prompt = r["task"]["prompt"].strip().casefold()
            check(
                tid == Path(tid).name == r["task"]["task_id"]
                and tid not in tasks
                and r["ordinal"] == i,
                tid,
            )
            check(
                prompt and prompt not in prompts and ids and not ids & sources,
                "Duplicate prompt or source",
            )
            tasks.add(tid)
            sources.update(ids)
            prompts.add(prompt)
            d = root / "videos" / tid
            trace = d / "trace"
            movie = d / "out/final.mp4"
            check(
                movie == root / r["video"]
                and checksum(movie) == r["video_sha256"]
                and r["video_sha256"] not in movies,
                "Repeated, changed or missing MP4",
            )
            movies.add(r["video_sha256"])
            summary = read(d / "run_summary.json")
            check(
                summary["submitted"]
                and summary["accepted"]
                and not summary["exclusions"]
                and summary["final_verdict"] == "accept"
                and summary["stop"] == "finished"
                and summary["settings"]["thinking"],
                "Incomplete delivery",
            )
            check(read(d / "out/quality_gate.json")["verdict"] == "accept", "Wrong video gate")
            raw = read(trace / "agent.json")
            turns = read(trace / "turns.json")
            messages = raw["messages"]
            check(r["tools"] == raw["tools"], "Changed tool profile")
            for msg in messages:
                if isinstance(msg["content"], list):
                    for item in msg["content"]:
                        if item["type"] == "image":
                            path = Path(item["file"])
                            check(
                                not path.is_absolute()
                                and ".." not in path.parts
                                and path.parts[0] == "snaps",
                                "Image path",
                            )
                            p = trace / path
                            check(p.is_file() and p.stat().st_size > 0, "Missing observation")
                            item["file"] = p.relative_to(root).as_posix()
                            totals["image_references"] += 1
            check(messages == r["messages"], "Raw conversation mismatch")
            check([m["role"] for m in messages[:2]] == ["system", "user"], "Missing prompt")
            check(prompt in messages[1]["content"].casefold(), "Different user request")
            assistants = [m for m in messages if m["role"] == "assistant"]
            decisions = sorted((trace / "decisions").glob("*.json"))
            receipts = [
                json.loads(line)
                for line in (trace / "calls.jsonl").read_text().splitlines()
                if line.strip()
            ]
            check(
                len(receipts)
                == len(assistants)
                == len(turns)
                == len(decisions)
                == len(r["steps"])
                == summary["steps"],
                "Lost a turn",
            )
            for step, (msg, t, decision, receipt, s) in enumerate(
                zip(assistants, turns, decisions, receipts, r["steps"]), 1
            ):
                snapshot = read(decision)
                check(snapshot["step"] == receipt["step"] == s["step"] == step, "Step mismatch")
                reason = t.get("reasoning_content") or ""
                check(
                    reason
                    == (msg.get("reasoning_content") or "")
                    == (snapshot["target"].get("reasoning_content") or ""),
                    "Changed recorded reasoning",
                )
                check(
                    [(c["name"], c["arguments"]) for c in msg["tool_calls"]]
                    == [(op["tool"], op["args"]) for op in t["ops"]],
                    "Action mismatch",
                )
                check(s["has_reasoning"] == bool(reason.strip()), "Reasoning flag mismatch")
                check(s["ignore"] or reason.strip(), "Missing positive reasoning")
                totals["recorded_reasoning_turns"] += int(bool(reason.strip()))
                totals["supervised_turns"] += int(not s["ignore"])
                totals["turns"] += 1
            check(
                messages[-1]["role"] == "assistant"
                and [c["name"] for c in messages[-1]["tool_calls"]] == ["finish"]
                and r["steps"][-1]["verdict"] == "finish",
                "Missing terminal tool action",
            )
            for file in ("video_plan.json", "src/Segment_1.tsx", "src/Shared.tsx"):
                check((d / file).is_file(), "Missing source")
            totals["videos"] += 1
            totals["frames"] += r["task"]["canvas"]["durationInFrames"]
    check(totals["videos"] == count == len(movies) == len(tasks), "Incorrect dataset size")
    check({p.name for p in (root / "videos").iterdir()} == tasks, "Unlisted trajectory directory")
    totals["sources"] = len(sources)
    return {**totals, "sha256": checksum(root / "trajectories.jsonl")}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    cli.add_argument("--count", type=int, default=1500)
    opts = cli.parse_args()
    result = verify(opts.root.resolve(), opts.count)
    check(result == read(opts.root / "verified.json"), "Manifest mismatch")
    print(json.dumps(result))
