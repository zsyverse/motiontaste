"""Verify the full S3 model and the decontaminated RL prompts before starting verl."""

import argparse
import json
import os
from pathlib import Path

from ..rl import reward
from .data import digest, read, require, write
from .lineage import parent_info

POOL = "1021d872adc7bbd7a092ade42c95dd52515f06c3600bf326d56d823aa2837ca5"


def audit(model, parquet, judge, probe, group, opponents):
    import pyarrow.parquet as pq

    from ..rl.prepare import rows
    from .data import records

    require(model.name == "model", "Pass the S3 run's model/ directory")
    record = parent_info(model.parent, "repair")
    require(record["method"] == "full" and record["repair_mix"], "Expected full S3")
    require(probe or not record["probe"], "A probe cannot initialize a production run")
    require(group >= 2, "A group needs at least two rollouts")
    reward.judge(judge)  # Check separation from the evaluation judge. No model call.
    source = parquet.parent / "tasks.jsonl"
    stats = read(parquet.parent / "stats.json")
    require(
        stats["tasks_sha256"] == digest(source) == POOL
        and stats["parquet_sha256"] == digest(parquet),
        "Use the pinned data from training.tasks rl",
    )
    tasks = list(records(source))
    require(
        len(tasks) == stats["used"] and pq.read_table(parquet).to_pylist() == rows(tasks),
        "RL input differs from the checked prompts",
    )
    return {
        "parent": digest(model.parent / "complete.json"),
        "parquet": stats["parquet_sha256"],
        "tasks": len(tasks),
        "group": group,
        "opponents": opponents or "all",
        "judge": judge,
        "probe": probe,
        "rollouts_per_full_sweep": len(tasks) * group,
        "judge_requests_per_full_sweep_cap": len(tasks)
        * (group + len(reward.pairs(group, opponents))),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument("overrides", nargs=argparse.REMAINDER)
    args = p.parse_args()
    env = os.environ
    out = Path(env["OUT"])
    model, parquet = Path(env["MODEL_PATH"]), Path(env["TRAIN_FILE"])
    require(
        all(x.is_absolute() for x in (model, parquet, out)), "Use absolute paths for Ray workers"
    )
    probe = env["PROBE"] == "1"
    require(env["PROBE"] in ("0", "1") and env["RESUME"] in ("0", "1"), "Expected 0 or 1")
    group, briefs, devices, tp = (int(env[k]) for k in ("GROUP", "BRIEFS", "N_GPUS", "GEN_TP"))
    require(
        min(briefs, devices, tp) > 0 and devices % tp == 0 and (briefs * group) % devices == 0,
        "Check BRIEFS, GROUP, N_GPUS and GEN_TP divisibility",
    )
    report = audit(model, parquet, env["JUDGE"], probe, group, int(env["OPPONENTS"] or 0) or None)
    report.update(overrides=args.overrides, effort=env["CODEX_EFFORT"])
    print(json.dumps({k: v for k, v in report.items() if k != "overrides"}, indent=2), flush=True)
    if not args.run:
        return
    if env["RESUME"] == "1":
        require(
            read(out / "run.json") == report
            and (out / "checkpoints/latest_checkpointed_iteration.txt").is_file(),
            "Expected this run's saved settings and verl checkpoint",
        )
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "run.json", report)


if __name__ == "__main__":
    main()
