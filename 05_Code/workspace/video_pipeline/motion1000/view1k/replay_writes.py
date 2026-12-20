"""Repeat the original conditional writes in isolation to retain tool diagnostics, without resampling."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

from harness import short
from harness.results import diagnostic, verdict
from posttraining.files import require

from .challenge import WRITES
from .generate import atomic, queue
from .pack import read
from .rollout_feedback import preview
from .score_actions import evaluate, parse


def replay(root, model_dir, target):
    require(Path.cwd().is_relative_to(Path(os.environ["MT_TMP"])), "Only inside the isolated renderer")
    data = root / "data"
    source = root / "work/closed" / model_dir
    require(source.parent == root / "work/closed" and source.is_dir(), "Invalid evaluation location")
    tasks = {i["task_id"]: i for i in queue(data / "queue")}
    val = read(root / "packs/episodes/full-0501-0550/manifest.json")["tasks"]
    scores = read(source / "challenge.json")
    require([s["task"] for s in scores] == [val[n - 501] for n in WRITES], "Unexpected cohort")
    results = []
    receipts = []
    original = short.OriginalStudio.execute

    def inspect(self, name, args):
        result = original(self, name, args)
        op = {"tool": name, "args": args, **result}
        receipt = {"tool": name, "verdict": verdict(op), "feedback": diagnostic(op)}
        if result.get("images"):
            dest = target.with_suffix("") / "write_snaps" / tid
            dest.mkdir(parents=True, exist_ok=True, mode=0o700)
            receipt["previews"] = []
            for image in result["images"]:
                item = preview(self.d / "trace", image)
                shutil.copyfile(self.d / "trace/snaps" / item["snap"], dest / item["snap"])
                receipt["previews"].append(item)
        receipts.append(receipt)
        return result

    with short.profile(), patch.object(short.OriginalStudio, "execute", inspect):
        for row in scores:
            if not row["parsed"]:
                continue
            tid = row["task"]
            saved = read(source / "code_writes" / (tid + ".json"))
            require(saved["task"] == tid and row["step"] == 2, "Wrong first action")
            calls, _ = parse(saved["action"])
            receipts.clear()
            prior = read(data / "videos" / tid / "trace/turns.json")[:1]
            report = evaluate(tasks[tid], prior, calls, "segment")
            require(all(report[k] == row[k] for k in report), "Different outcome on exact replay")
            results.append(
                {
                    "task": tid,
                    "action_sha256": hashlib.sha256(saved["action"].encode()).hexdigest(),
                    "checks": list(receipts),
                    **report,
                }
            )
    atomic(target, results)
    print(
        json.dumps(
            {
                "checked": len(results),
                "source": model_dir,
                "passed": sum(x["stage_pass"] for x in results),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    a = p.parse_args()
    base = Path(os.environ["MT_ROOT"])
    replay(
        base, a.folder, base / "work/closed" / ("diagnostics-" + os.environ["SLURM_JOB_ID"] + ".json")
    )
