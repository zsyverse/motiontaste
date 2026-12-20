"""Extract executed tool names and feedback from the isolated, saved closed-loop tests."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path

from harness.context import image_path
from harness.results import decision_verdict, diagnostic, verdict


def preview(trace, item):
    path = image_path(trace, item["snap"])
    match = re.search(r"frame_(\d+)\.", path.name)
    return {
        "snap": path.name,
        "frame": int(match[1]) if match else None,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


def report(base):
    def read(name):
        return json.loads((base / name).read_text())

    reports = {}
    for sample in read("scores.json"):
        tid = sample["task"]
        if Path(tid).name != tid:
            raise ValueError("Unexpected task name")
        turns = read(Path(tid) / "trace/turns.json")
        executed = [r for r in sample["actions"] if "tools" in r]
        rows = []
        for turn, r in zip(turns, executed, strict=True):
            ops = turn["ops"]
            if decision_verdict(ops) != r["verdict"] or [op["tool"] for op in ops] != r["tools"]:
                raise ValueError("Saved tool receipt disagrees with evaluation")
            items = []
            for op in ops:
                args = op["args"]
                entry = {"tool": op["tool"], "verdict": verdict(op)}
                if op["tool"] in {"write", "edit"}:
                    entry["paths"] = [i["path"] for i in args["items"]]
                if op["tool"] == "view":
                    entry["target"] = args.get("frame", args.get("path"))
                issue = diagnostic(op)
                if issue:
                    entry["feedback"] = issue
                if op.get("images"):
                    entry["previews"] = [preview(base / tid / "trace", img) for img in op["images"]]
                items.append(entry)
            rows.append({"step": r["step"], "items": items})
        reports[tid] = rows
    return reports


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), ensure_ascii=False, indent=2))
