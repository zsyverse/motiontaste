import collections
import json
import shutil
import sys
import time
from pathlib import Path

if __package__:
    from .choose import H, records
else:
    from choose import H, records


def summary(rows):
    ids = {r["task_id"] for r in rows}
    c = [r for r in records(H / "teacher_usage.jsonl") if r["task"] in ids]
    ts = {t for t in ids if (H / "videos" / t / "run_summary.json").exists()}
    tasks = {t: json.loads((H / "videos" / t / "run_summary.json").read_text()) for t in ts}

    def sums(k, z):
        return sum((x.get(k) or 0) for x in c if x["task"] in z)

    def costs(z):
        return sums("micro_cny", z) / 1e6

    work = {x["task"] for x in c}
    ac = [t for t, s in tasks.items() if s["accepted"] and s["final_verdict"] == "accept"]
    return {
        "queue": len(ids),
        "started": len(work),
        "interrupted": len(work - ts),
        "untouched": len(ids - work),
        "done": len(ts),
        "ok": len(ac),
        "rendered": sum(int(s["rendered"]) for s in tasks.values()),
        "steps": sum(s["steps"] for s in tasks.values()),
        "calls": len(c),
        "errors": dict(
            collections.Counter(s["stop"][:44] for s in tasks.values() if s["stop"] != "finished")
        ),
        "cost_cny": round(costs(work), 4),
        "done_cost": round(costs(ts), 4),
        "mean_done": round(costs(ts) / max(len(ts), 1), 4),
        "done_input": sums("input", ts),
        "done_output": sums("output", ts),
        "done_reasoning": sums("reasoning", ts),
        "cached": round(sums("hit", ts) / max(1, sums("input", ts)), 3),
        "uncertain": sum(x.get("uncertain", 0) for x in c),
    }


if __name__ == "__main__":
    print(time.strftime("%F %T"), round(shutil.disk_usage(H).free / 1024**3, 2), "GiB free")
    for batch in sys.argv[1:] or [
        "extra800.jsonl" if (H / "extra800.jsonl").exists() else "pilot16.jsonl"
    ]:
        path = H / batch if not Path(batch).exists() else batch
        print(batch, summary(list(records(path))))
