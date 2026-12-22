"""Try the reward judge on movies that exist, before any training.

    python3 -B -m motion1000.rl.trial --tasks <jsonl> --a <videos> --b <videos> \\
        --judge <model-A> --judge <model-B> --out <dir> [--limit 5] [--run]

--a and --b are two directories with movies for the same briefs, as <task_id>.mp4 or
<task_id>/out/final.mp4. Without --run it only prints the number of calls.
With --run each judge answers the checklist of every movie and
compares each pair in both orders. Answers are kept in --out, so a stopped trial continues.
"""

import argparse
import json
import statistics
import tempfile
import time
from itertools import combinations
from pathlib import Path

from posttraining.files import require

from . import reward


def find(directory, tid):
    flat = Path(directory) / f"{tid}.mp4"
    return flat if flat.is_file() else Path(directory) / tid / "out/final.mp4"


def plan(tasks, a, b, limit):
    """Tasks with a checklist and a valid movie on both sides."""
    kept = []
    for task in tasks:
        movies = [find(d, task["task_id"]) for d in (a, b)]
        if len(kept) < limit and task["meta"].get("checks") and all(m.is_file() for m in movies):
            if all(reward.protocol().validity(task, m)["valid"] for m in movies):
                kept.append((task, movies))
    return kept


def answers(task, movies, ask):
    """Both checklists, and the points of movie a against b in each presentation order."""
    with tempfile.TemporaryDirectory(prefix="rl_trial_") as tmp:
        checks = [reward.checklist(task, movie, ask, Path(tmp)) for movie in movies]
        ab = reward.compare(task, movies, 0, 1, ask, Path(tmp), swap=False)
        ba = reward.compare(task, movies, 0, 1, ask, Path(tmp), swap=True)
    return {"checks": checks, "points": [ab, ba]}


def summary(rows):
    """rows[judge][task_id] is an answers() record with its "seconds"."""
    report = {"judges": {}, "agreement": {}}
    for judge, done in rows.items():
        points = [r["points"] for r in done.values()]
        report["judges"][judge] = {
            "briefs": len(done),
            "holds": statistics.mean(
                h for r in done.values() for side in r["checks"] for h in side
            ),
            "same_answer_in_both_orders": statistics.mean(x == y for x, y in points),
            "seconds_per_call": statistics.mean(r["seconds"] / 4 for r in done.values()),
        }
    for one, two in combinations(rows, 2):
        shared = sorted(rows[one].keys() & rows[two].keys())
        if not shared:
            continue
        x, y = ([rows[j][t] for t in shared] for j in (one, two))
        report["agreement"][f"{one} / {two}"] = {
            "briefs": len(shared),
            "checks": statistics.mean(
                p == q
                for r, s in zip(x, y, strict=True)
                for left, right in zip(r["checks"], s["checks"], strict=True)
                for p, q in zip(left, right, strict=True)
            ),
            "preference": statistics.mean(
                sum(r["points"]) == sum(s["points"]) for r, s in zip(x, y, strict=True)
            ),
        }
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--judge", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--run", action="store_true", help="call the judges")
    args = ap.parse_args(argv)
    tasks = [
        json.loads(line)
        for line in args.tasks.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kept = plan(tasks, args.a, args.b, args.limit)
    require(kept, "No brief has a valid movie on both sides")
    report = {"briefs": len(kept), "calls_per_judge": 4 * len(kept)}
    if args.run:
        rows = {}
        for judge in args.judge:
            ask, rows[judge] = reward.judge(judge), {}
            for task, movies in kept:
                file = args.out / judge / f"{task['task_id']}.json"
                if not file.is_file():
                    start = time.time()
                    record = {
                        **answers(task, movies, ask),
                        "seconds": round(time.time() - start, 1),
                    }
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_text(json.dumps(record, indent=1))
                rows[judge][task["task_id"]] = json.loads(file.read_text())
        report.update(summary(rows))
        (args.out / "summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
