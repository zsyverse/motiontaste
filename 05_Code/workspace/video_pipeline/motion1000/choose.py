"""Freeze extra independent, reviewed training problems. No benchmark prompts enter the queue."""

import argparse
import collections
import csv
import hashlib
import json
import random
import re
from pathlib import Path

H = Path(__file__).resolve().parent
M = H.parent / "motion200"
D = H.parents[1] / "dataset"


def records(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def canon(s):
    return re.sub(r"[^a-z0-9\u3400-\u9fff]", "", s.casefold())


def safe(t):
    p = t["prompt"]
    bad = r"""(?i)\b(nud(e|ity)|naked|unclothed|striptease|sex|sexy|erotic|adult film|bikini|underwear|lingerie|fetish|porn|body horror|bloody|gore|gun|guerilla|weapon|assassination|recreat(e|ing)|replica|copy the|lookalike|copyright|manga|batman|spiderman|spider-man|marvel|superman|netflix|disney|ghibli|pixar|simpsons|snoopy|pok.mon|dragon ball|mario|tetris|minecraft|zelda|minecraft|naruto|lego|harry potter|jurassic|studio ghibli|iron man|spongebob|mickey|minion|sonic|star wars|jedi|goku|shrek|avatar|frozen|squid game|pikachu|celebrity|superstar|president|politician|leader portrait|actor|actress|singer|film still|movie scene|historical figure|elon|musk|trump|obama|biden|gates|einstein|lebron|jordan|messi|ronaldo|swift|kanye|drake|shakespeare|da vinci|vangogh|van gogh|newton|tesla|napoleon|mozart|beethoven|darwin|mandela|lincoln|washington|jefferson|ada lovelace|turing|cartoon character|pro wrestler|championship highlights|live footage|video game|gameplay|arcade game|crypto|rsa|ecdh|malware|ransomware|viral vector|pathogen|mutagenesis)\b|裸|色情|性感|皮卡丘|哆啦|宝可梦|奥特曼|马里奥|海绵宝宝|迪士尼|小黄人|孙悟空|动漫角色|名人|肖像|再现|复刻|真人|球星|总统|领袖|演员|唐朝|李白|历史人物|电影片段|密码破解"""
    return not re.search(bad, p) and not re.search(
        r"(?i)ignore .*instructions|\bapi.key\b|\bnode_modules\b|shell command|<\||</?think>|https?://|\bimport\s+\w+\s+from",
        p,
    )


def dump(path, arr):
    s = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in arr)
    if path.exists():
        if path.read_text() != s:
            raise FileExistsError(f"Refusing to replace a frozen queue: {path}")
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(s)
    return hashlib.sha256(s.encode()).hexdigest()


QUOTAS = (86, 98, 104, 88, 78, 90, 24, 66, 51, 54, 61)


def take_unique(pot, target, score, texts, sources):
    """Count accepted candidates. A collision consumes no quota."""
    count = 0
    while pot and count < target:
        task = min(pot, key=score)
        pot.remove(task)
        prompt = canon(task["prompt"])
        refs = set(task["meta"]["source_ids"])
        if prompt in texts or refs & sources:
            continue
        texts.add(prompt)
        sources.update(refs)
        count += 1
        yield task


def deficits(tasks):
    actual = collections.Counter(t["meta"]["video_type"] for t in tasks)
    return {i: n - actual[i] for i, n in enumerate(QUOTAS, 1) if actual[i] != n}


def lookup(name, field):
    with (D / name).open(encoding="utf-8", newline="") as stream:
        return {r["task_id"]: r[field] for r in csv.DictReader(stream, delimiter="\t")}


def collect():
    old = list(records(M / "tasks_200.jsonl"))
    prior = old + list(records(M / "retrain_v2/eval_tasks.jsonl"))
    avoid = {t["task_id"] for t in prior}
    texts = {canon(t["prompt"]) for t in prior}
    sources = {i for t in prior for i in t["meta"]["source_ids"]}
    split = lookup("split_index.tsv", "split")
    tiers = lookup("train/premium/premium_index.tsv", "tier")
    pool = collections.defaultdict(list)
    skipids = set((H / "omit.txt").read_text().split()) if (H / "omit.txt").exists() else set()
    for t in records(D / "train/premium/premium_10000.jsonl"):
        i = t["task_id"]
        meta = t["meta"]
        v = meta["video_type"]
        c = t["canvas"]
        tids = set(meta["source_ids"])
        if (
            i in avoid
            or i in skipids
            or not tids
            or sources & tids
            or canon(t["prompt"]) in texts
            or split[i] not in ("sft_8k", "reserve_pool")
            or tiers[i] != "A"
            or meta["licence_class"] != "open"
            or t["mode"] != "T2V"
            or t.get("assets")
            or not safe(t)
            or len(t["prompt"]) > 620
            or c["fps"] != 30
            or c["durationInFrames"] % 30
            or not 120 <= c["durationInFrames"] <= 390
            or meta["aspect"] not in ("1:1", "9:16", "16:9")
        ):
            continue
        pool[v].append(t)
    print("candidates", [(v, len(pool[v])) for v in range(1, 12)])
    rng = random.Random(1219)
    picked = []
    for v, target in enumerate(QUOTAS, 1):
        labels = collections.Counter()
        pot = pool[v][:]
        rng.shuffle(pot)

        def score(t, labels=labels, target=target):
            m = t["meta"]
            c = t["canvas"]
            secs = c["durationInFrames"] / 30
            score = (
                0.12 * max(secs - 9, 0)
                + 0.06 * (secs < 6)
                + 0.2 * (m["detail"] == "full_spec")
                + 0.00075 * len(t["prompt"])
            )
            score += sum(
                labels[(k, m.get(k))] * w
                for k, w in [("target_style_family", 0.015), ("aspect", 0.004), ("detail", 0.006)]
            )
            if m["language"] == "zh" and labels["zh"] < target * 0.18:
                score -= 0.8
            return score

        for t in take_unique(pot, target, score, texts, sources):
            picked.append(t)
            labels[t["meta"]["language"]] += 1
            for k in ["target_style_family", "aspect", "detail"]:
                labels[(k, t["meta"].get(k))] += 1
    rng.shuffle(picked)
    print("picked", len(picked), collections.Counter(t["meta"]["video_type"] for t in picked))
    return picked, old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Only write a complete queue to a new file.")
    args = parser.parse_args()
    if args.output is None:
        frozen = list(records(H / "candidates.jsonl"))
        print("Frozen", len(frozen), "target", sum(QUOTAS), "short by category", deficits(frozen))
        return
    picked, _ = collect()
    missing = deficits(picked)
    if missing or len(picked) != sum(QUOTAS):
        parser.error(f"Incomplete category quotas: {missing}. No file was written.")
    print("SHA-256", dump(args.output, picked))


if __name__ == "__main__":
    main()
