"""Run additional disjoint SFT topics with the frozen four-tool Flash teacher."""

import argparse
import os
import re
import sys
from pathlib import Path

from posttraining.files import require

from ..view1k import generate
from ..view1k.pack import rows, sha


def verify(folder, name, expected):
    require(re.fullmatch("[a-z0-9-]+", name), "Invalid queue name")
    p = folder / (name + ".jsonl")
    require(sha(p) == expected, "Changed job manifest")
    pool = list(rows(p))
    ids = set()
    prompts = set()
    for t in pool:
        name = t["task_id"]
        c = t["canvas"]
        require(
            re.fullmatch("[A-Za-z0-9_-]+", name)
            and name not in ids
            and t["mode"] == "T2V"
            and not t.get("assets")
            and t["meta"]["source_ids"]
            and t["prompt"].strip().casefold() not in prompts
            and c["fps"] == 30
            and 120 <= c["durationInFrames"] <= 450
            and c["durationInFrames"] % 30 == 0,
            "Invalid task specification",
        )
        generate.brief_for(t)
        ids.add(name)
        prompts.add(t["prompt"].strip().casefold())
    return pool


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("sha256")
    p.add_argument("--cap", type=float, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    root = Path(os.environ["MT_ROOT"])
    require(root.name == opts.name, "Mismatched working directory")
    tasks = verify(root / "queues", opts.name, opts.sha256)
    count = len(tasks)
    require(1 <= count <= 1500, "Invalid allocation")
    print("VALIDATED", opts.name, count, opts.sha256, flush=True)
    if opts.check:
        return
    # Preserve generate.py and its original release hashes. Only replace its
    # queue loader for the lifetime of this independent Slurm process.
    generate.queue = lambda directory: tasks
    sys.argv = [
        sys.argv[0],
        "--cap",
        str(opts.cap),
        "--goal",
        str(count),
        "--limit",
        str(count),
        "--workers",
        str(opts.workers),
    ]
    generate.main()


if __name__ == "__main__":
    main()
