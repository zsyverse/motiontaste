"""Collect the design constants of the reinforcement-learning stage from its code.

Nothing here is a training result. The values are the reward weights, the rollout
budget, the default group size and the number of eligible training briefs, read
from video_pipeline/motion1000/rl so that the manuscript cannot drift from the code.

Run directly to merge them into an existing snapshot: python3 -B paper/gen/rl.py
"""

import hashlib
import json
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
CODE = ROOT / "video_pipeline/motion1000/rl"
SPLIT = "coder_rl_2k"
TASKS = ROOT / f"dataset/train/{SPLIT}/{SPLIT}_all.jsonl"
SUPERVISED = ROOT / "reports/sft_deepseek_20261220/release/subjects.jsonl"  # briefs of every supervised pack
WEIGHTS = (0.5, 0.25, 0.25)  # the reward equation in both manuscripts is written with these


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def found(pattern, text, what):
    match = re.search(pattern, text, re.M)
    require(match, f"Cannot read {what} from the RL code")
    return match


def constants():
    reward = (CODE / "reward.py").read_text(encoding="utf-8")
    episode = (CODE / "episode.py").read_text(encoding="utf-8")
    script = (CODE / "run_grpo.sh").read_text(encoding="utf-8")
    weights = found(r"^DELIVERY, CHECKLIST, PREFERENCE = ([\d.]+), ([\d.]+), ([\d.]+)$", reward, "reward weights")
    require(tuple(map(float, weights.groups())) == WEIGHTS, "Reward weights differ from the manuscript equation")
    splits = found(r"^TRAINABLE = \(([^)]*)\)$", reward, "trainable splits").group(1)
    require(f'"{SPLIT}"' in splits, f"{SPLIT} is no longer an RL training split")
    seconds = int(found(r"max_seconds=(\d+)\)", reward, "duration limit").group(1))
    budget = found(r'^BUDGET = \{"steps": (\d+), "total": (\d+), "reply": (\d+)\}', episode, "rollout budget")
    context = int(found(r"^CONTEXT = (\d+)$", episode, "context limit").group(1))
    group = int(found(r"^GROUP=\$\{GROUP:-(\d+)\}", script, "group size").group(1))
    briefs = int(found(r"^BRIEFS=\$\{BRIEFS:-(\d+)\}", script, "briefs per step").group(1))
    require("algorithm.adv_estimator=grpo" in script, "The launch script no longer uses GRPO")
    require("algorithm.norm_adv_by_std_in_grpo=True" in script, "Advantages are no longer divided by the group deviation")
    require("freeze_vision_tower=True" in script, "The vision tower is no longer frozen")
    require(
        'rollout.temperature="${TEMPERATURE:-1.0}"' in script and "rollout.top_p=1\n" in script and "rollout.top_k=-1" in script,
        "Rollouts are no longer sampled at temperature 1 without truncation",
    )
    require("use_kl_loss=True" in script, "The KL penalty toward the reference checkpoint is off")
    steps, total, reply = map(int, budget.groups())
    return {
        "group": group,
        "perStep": briefs,
        "rollouts": group * briefs,
        "steps": steps,
        "total": total,
        "reply": reply,
        "context": context,
        "seconds": seconds,
    }


def briefs(seconds):
    """The eligibility rule of reward.eligible, restated without importing the harness."""
    place = {}
    for line in (ROOT / "dataset/split_index.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        tid, split = line.split("\t")[:2]
        place[tid] = split
    pool = kept = checks = 0
    seen = set()
    with TASKS.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            task = json.loads(line)
            require(place.get(task["task_id"]) == SPLIT, f"{task['task_id']} is outside {SPLIT}")
            require(task["task_id"] not in seen, "Repeated task")
            seen.add(task["task_id"])
            pool += 1
            canvas = task["canvas"]
            if (
                task["mode"] == "T2V"
                and not task.get("assets")
                and canvas["durationInFrames"] / canvas["fps"] <= seconds
                and task["meta"].get("checks")
            ):
                kept += 1
                checks += len(task["meta"]["checks"])
    with SUPERVISED.open(encoding="utf-8") as stream:
        taught = {json.loads(line)["task"] for line in stream if line.strip()}
    require(taught and not taught & seen, "A supervised brief is also an RL brief")
    return {"pool": pool, "briefs": kept, "checks": checks}


def measure():
    stats = constants()
    stats.update(briefs(stats["seconds"]))
    files = [CODE / "reward.py", CODE / "episode.py", CODE / "run_grpo.sh", TASKS, SUPERVISED]
    sources = {"rl-" + "-".join(p.relative_to(ROOT).parts): digest(p) for p in files}
    return {"rl." + k: v for k, v in stats.items()}, sources


def main():
    path = PAPER / "generated/evidence.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    metrics, sources = measure()
    snapshot["metrics"].update(metrics)
    snapshot["sources"].update(sources)
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"Merged {len(metrics)} design constants: {metrics}")


if __name__ == "__main__":
    main()
