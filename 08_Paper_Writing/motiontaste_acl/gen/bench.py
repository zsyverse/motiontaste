"""Count the benchmark tasks by input mode and duration.

Nothing here is a result. The manuscript evaluates the text-to-video tasks and reports
short and long videos separately, so the sizes of these subsets are read from the
benchmark file. Only task counts and durations are recorded: checklist items were
revised after the bundled copy was written, so they are not counted from it.

Run directly to merge the counts into an existing snapshot: python3 -B paper/gen/bench.py
"""

import hashlib
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
NAME = "dataset/benchmark/benchmark_400_all.jsonl"
COPIES = (ROOT / NAME, ROOT / "server_bundle_all_20261211" / NAME)
LONG = 30  # seconds; the evaluation protocol separates short and long videos here


def require(condition, message):
    if not condition:
        raise ValueError(message)


def measure(expected):
    path = next((p for p in COPIES if p.is_file()), None)
    require(path, "No copy of the benchmark file was found")
    with path.open(encoding="utf-8") as stream:
        tasks = [json.loads(line) for line in stream if line.strip()]
    require(len(tasks) == expected, f"{path} has {len(tasks)} tasks, the snapshot says {expected}")
    require(len({t["task_id"] for t in tasks}) == len(tasks), "Duplicate benchmark task")
    text = [t for t in tasks if t["mode"] == "T2V"]
    require(all(not t["assets"] for t in text), "A text-to-video task carries an asset")
    seconds = [t["meta"]["duration_s"] for t in text]
    short = [s for s in seconds if s <= LONG]
    long = [s for s in seconds if s > LONG]
    stats = {
        "bench.t2v": len(text),
        "bench.short": len(short),
        "bench.long": len(long),
        "bench.assets": len(tasks) - len(text),
        "bench.shortMin": min(short),
        "bench.longMin": min(long),
        "bench.longMax": max(long),
    }
    with path.open("rb") as stream:
        receipt = hashlib.file_digest(stream, "sha256").hexdigest()
    return stats, {"bench-" + "-".join(path.relative_to(ROOT).parts): receipt}


def main():
    path = PAPER / "generated/evidence.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    metrics, sources = measure(snapshot["metrics"]["split.benchmark_400"])
    snapshot["metrics"].update(metrics)
    snapshot["sources"].update(sources)
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"Merged {len(metrics)} benchmark counts: {metrics}")


if __name__ == "__main__":
    main()
