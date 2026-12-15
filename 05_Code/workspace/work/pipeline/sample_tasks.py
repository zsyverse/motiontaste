"""从训练子集里抽造数据用的题目（不会抽到留出测试集 / 验证集）。

  python3 sample_tasks.py <条数> <输出 jsonl> [--seed 20261211] [--max-seconds 60] [--source 题目文件] [--exclude 已用过的题目.jsonl ...] [--splits sft_8k]
规则：默认从精选任务 dataset/train/premium/premium_10000.jsonl 里取纯文字题目（T2V、不带素材），逐条对照
dataset/split_index.tsv 确认属于可训练的子集（sft_8k / reserve_pool），排除 --exclude 文件里出现过的 task_id，
按视频类型分层、各类型按池内比例取。
"""
import argparse
import collections
import csv
import json
import random
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int)
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=20261211)
ap.add_argument("--max-seconds", type=float, default=60)
ap.add_argument("--source", default=str(DATA / "dataset/train/premium/premium_10000.jsonl"))
ap.add_argument("--exclude", nargs="*", default=[])
ap.add_argument("--mode", default="T2V", choices=["T2V", "I2V"], help="T2V：纯文字题目；I2V：带图片的题目")
ap.add_argument("--splits", nargs="*", default=["sft_8k", "reserve_pool"], help="只从这些子集里取")
a = ap.parse_args()

split = {r["task_id"]: r["split"] for r in csv.DictReader(open(DATA / "dataset/split_index.tsv"), delimiter="\t")}
used = {json.loads(l)["task_id"] for f in a.exclude for l in open(f) if l.strip()}
rows = [json.loads(l) for l in open(a.source)]
TRAINABLE = {"sft_8k", "reserve_pool"} & set(a.splits)
ok = [r for r in rows if r.get("mode") == a.mode and bool(r.get("assets")) == (a.mode == "I2V") and split.get(r["task_id"]) in TRAINABLE
      and r["task_id"] not in used and r["canvas"]["durationInFrames"] / r["canvas"]["fps"] <= a.max_seconds]
random.seed(a.seed)
by = collections.defaultdict(list)
for r in ok:
    by[r["meta"].get("video_type")].append(r)
pick = []
for _, v in sorted(by.items()):
    random.shuffle(v)
    pick += v[:round(a.n * len(v) / len(ok))]
random.shuffle(pick)
assert all(split[r["task_id"]] in TRAINABLE for r in pick)
Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pick))
print(f"{len(pick)} tasks -> {a.out} (candidates {len(ok)}, excluded {len(used)})")
