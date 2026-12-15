#!/usr/bin/env python3
"""Ordered list of tasks to generate SFT data from next (input for make_contract_batch.py).

    python3 -I work/pipeline/make_sft_queue.py        # writes work/pipeline/tasks_sft_queue.jsonl + prints the make-up

Sources: dataset/train/premium (tier A, then B), then the rest of dataset/train/sft_8k. Only tasks the generation
pipeline can run now (T2V, no assets). Skips every task that already has a workspace in any video_pipeline/batch_*/
and tasks whose latest review is "revise"/"reject". Inside each tier the order cycles through the 11 video types, so
any prefix of the file is as balanced as the pool allows. Rerun after a batch is created to get the remaining tasks.
"""
import csv, json, sys, collections, itertools
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA / "seed_sources" / "prompt_pool"))
import build_training_splits as b


def rows(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    prem_dir = DATA / "dataset" / "train" / "premium"
    tier = {r["task_id"]: r["tier"] for r in csv.DictReader((prem_dir / "premium_index.tsv").open(encoding="utf-8"), delimiter="\t")}
    tasks = {t["task_id"]: t for t in rows(next(prem_dir.glob("premium_*.jsonl"))) + rows(DATA / "dataset" / "train" / "sft_8k" / "sft_8k_t2v_i2v.jsonl")}
    done = {d.name for bd in (DATA / "video_pipeline").glob("batch_*") if bd.is_dir() for d in bd.iterdir() if d.is_dir()}
    reviews = b.load_rubric_reviews()
    tiers = collections.defaultdict(lambda: collections.defaultdict(list))
    for tid, t in sorted(tasks.items()):
        if t["mode"] != "T2V" or t.get("assets") or tid in done:
            continue
        if (reviews.get(tid) or {}).get("verdict") in ("revise", "reject"):
            continue
        tiers[tier.get(tid, "C")][t["meta"]["video_type"]].append(t)
    out = []
    for k in ("A", "B", "C"):
        for group in itertools.zip_longest(*[tiers[k][vt] for vt in sorted(tiers[k])]):
            out += [t for t in group if t is not None]
        print(k, sum(len(v) for v in tiers[k].values()), {vt: len(v) for vt, v in sorted(tiers[k].items())})
    (DATA / "work" / "pipeline" / "tasks_sft_queue.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in out), encoding="utf-8")
    c = collections.Counter(t["meta"]["video_type"] for t in out[:2000])
    print(len(out), "tasks; first 2000 by type:", dict(sorted(c.items())))


if __name__ == "__main__":
    main()
