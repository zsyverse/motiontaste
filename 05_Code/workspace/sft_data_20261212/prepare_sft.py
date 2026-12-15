"""把“一行一条视频”的文件整理成训练用的文件：按视频划分训练 / 验证集，再把样本打散混在一起。

  python3 prepare_sft.py <输出目录> <by_video.jsonl ...> [--val-ratio 0.05] [--seed 0] [--types plan,shared,segment,revise]
输出：train.jsonl、val.jsonl（一行一个样本：task、type、messages、tools），stats.json。
同一条视频的样本只会在同一侧；--types 不给就是全部五类（含 agent）。
"""
import argparse
import collections
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("files", nargs="+")
ap.add_argument("--val-ratio", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--types", default="")
a = ap.parse_args()

types = set(filter(None, a.types.split(",")))
videos = {}
for f in a.files:
    for line in open(f):
        if line.strip():
            v = json.loads(line)
            videos[v["task"]] = v            # 同一题目出现多次时保留最后读到的
tasks = sorted(videos)
rng = random.Random(a.seed)
rng.shuffle(tasks)
n_val = max(1, round(len(tasks) * a.val_ratio)) if a.val_ratio > 0 and len(tasks) > 1 else 0
parts = {"val": tasks[:n_val], "train": tasks[n_val:]}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
stats = {}
for name, ids in parts.items():
    rows = [s for t in ids for s in videos[t]["samples"] if not types or s["type"] in types]
    rng.shuffle(rows)
    with (out / f"{name}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats[name] = {"videos": len(ids), "samples": len(rows), "by_type": dict(collections.Counter(r["type"] for r in rows))}
(out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
print(json.dumps(stats, ensure_ascii=False))
