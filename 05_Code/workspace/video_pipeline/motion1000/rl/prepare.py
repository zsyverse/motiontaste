"""Write the RL briefs as the parquet file verl reads, and report the work one epoch asks for.

    python3 -B -m motion1000.rl.prepare --tasks <one RL JSONL> [--out <parquet>]

Without --out nothing is written. Only briefs of the RL training splits are accepted.
"""

import argparse
import hashlib
import json
from pathlib import Path

from harness.task import ROOT

from . import episode, reward

AGENT = "four_tool_agent"  # the name in agent_loop.yaml


def rows(tasks):
    return [
        {
            "data_source": "motiontaste_rl",
            "agent_name": AGENT,
            "prompt": episode.conversation([], task),
            "reward_model": {"ground_truth": ""},
            "extra_info": {
                "index": index,
                "task_id": task["task_id"],
                "task": json.dumps(task, ensure_ascii=False),
            },
        }
        for index, task in enumerate(tasks)
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-seconds", type=float, default=15)
    ap.add_argument("--group", type=int, default=8, help="rollouts per brief, for the estimate")
    ap.add_argument("--opponents", type=int, help="comparisons per movie, for the estimate")
    args = ap.parse_args(argv)
    tasks = [
        json.loads(line)
        for line in args.tasks.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kept = reward.eligible(
        tasks, ROOT.parent / "dataset/split_index.tsv", max_seconds=args.max_seconds
    )
    report = {
        "briefs": len(tasks),
        "eligible_briefs": len(kept),
        "rollouts_per_epoch": len(kept) * args.group,
        "output_tokens_at_most": len(kept) * args.group * episode.BUDGET["total"],
        "judge_calls_at_most": len(kept)
        * (args.group + len(reward.pairs(args.group, args.opponents))),
    }
    if args.out:
        import pyarrow as pa
        import pyarrow.parquet as pq

        args.out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows(kept)), args.out)
        report["parquet"] = str(args.out)
        report["sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
