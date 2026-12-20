"""Derive distinct training-only queues from the frozen SFT brief inventory."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from posttraining.files import require

from ..choose import D, canon, safe
from ..view1k.generate import PROBE_IDS
from ..view1k.pack import rows, sha
from ..view1k.select_tasks import EXCLUDED, EXTRA, allowed_topic
from .build import dump
from .single_response import fingerprint

OMIT_SUBJECTS = {"历史", "游戏", "儿童", "医疗", "化学", "医学", "生物"}
OMIT = re.compile(
    r"(?i)\b(?:iconic scene|famous person|depict (?:the )?(?:actor|director)|celebrity|singer|musician|"
    r"historian|politician|founder portrait|baller|footballer|movie|superhero|replicate|replication|"
    r"plush character|anime|mascot from|beatles|monroe|pooh|minions?|naruto|barbie|peppa|sonic|"
    r"nintendo|gotham|harry potter|disney|beyonc[eé]|maradona|mbapp[eé]|cristiano|intimate|bikini|"
    r"passwords?|exploit|dos attack|privilege escalation|key exchange|factorization|cultures? of microbes|"
    r"cell lines?|tissue culture|bacteria|cultivation of cells|gene editing|pathogens?|dual.use|terro(?:r|rist))\b"
    r"|古人|皇帝|王朝|名人|武将|传记|艺人|网红|歌手|毛泽东|周杰伦|马斯克|奥巴马|特朗普|侵入|木马|密码|培养皿|培养基|实验室"
)


def classify(task):
    m = task["meta"]
    c = task["canvas"]
    if not re.fullmatch("[A-Za-z0-9_-]+", task["task_id"]):
        return "identifier"
    if task["mode"] != "T2V" or task.get("assets"):
        return "media"
    if c["fps"] != 30 or c["durationInFrames"] % 30 or not 120 <= c["durationInFrames"] <= 450:
        return "canvas"
    if not m.get("source_ids") or m.get("language") not in ("en", "zh"):
        return "metadata"
    text = task["prompt"] + " " + str(m.get("subtype"))
    if (
        m.get("subject") in OMIT_SUBJECTS
        or not allowed_topic(task)
        or not safe(task)
        or EXTRA.search(text)
        or OMIT.search(text)
    ):
        return "topic_review"
    if len(text) > 2800:
        return "long_prompt"
    return None


def parents(folder):
    # Exclude all old development prompts, including the previously examined regression cases.
    names = set(PROBE_IDS)
    refs = set()
    prompts = set()

    def add(t):
        names.add(t["task_id"])
        m = t["meta"]
        if "source_ids" in m:
            refs.update(m["source_ids"])
        elif "cand_id" in m:
            refs.add(m["cand_id"])
            names.add(m.get("linked_pool_task_id", ""))
        prompts.add(canon(t["prompt"]))

    for path in EXCLUDED:
        for t in rows(path):
            add(t)
    for row in rows(folder.parent / "view1k_20261220/trajectories.jsonl"):
        add(row["task"])
    return names, refs, prompts


def build(folder, skip=1550):
    old = folder.parent / "sft_remaining/queue.jsonl"
    dataset = D / "train/sft_8k/sft_8k_all.jsonl"
    tasks = {t["task_id"]: t for t in rows(dataset)}
    require(len(tasks) == 8000, "Changed task set")
    pool = list(rows(old))
    require(
        len(pool) == 3636 and len({t["task_id"] for t in pool}) == len(pool), "Unexpected JS2 queue"
    )
    seen, refs, prompts = parents(folder)
    allocation = Counter()
    ready = []
    status = {}
    old_source = set()
    for n, t in enumerate(pool, 1):
        tid = t["task_id"]
        src = tasks[tid]
        m = t["meta"]
        require(
            all(t[k] == src[k] for k in ("prompt", "canvas", "mode", "assets"))
            and m["source_ids"] == src["meta"]["source_ids"],
            "Brief or source changed",
        )
        source = set(m["source_ids"])
        phase = classify(t)
        if n <= skip:
            phase = "js2_prefix"
            old_source |= source
        elif tid in seen or canon(t["prompt"]) in prompts or source & (refs | old_source):
            phase = "source_review"
        elif phase is None:
            phase = "ready"
            ready.append(t)
            refs.update(source)
            prompts.add(canon(t["prompt"]))
            seen.add(tid)
        allocation[phase] += 1
        status[tid] = phase
    random.Random(1217).shuffle(ready)
    ready.sort(key=lambda t: t["meta"]["licence_class"] != "open")
    q = folder / "queues"
    manifest = {
        "sft": sha(dataset),
        "parent": sha(old),
        "reserved_prefix": skip,
        "allocation": dict(allocation),
        "groups": {},
    }
    for i in range(2):
        tasks = ready[i::2]
        name = "agent-" + str(i + 1)
        target = q / (name + ".jsonl")
        dump(target, "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks))
        manifest["groups"][name] = {
            "count": len(tasks),
            "sha256": sha(target),
            "licenses": dict(Counter(t["meta"]["licence_class"] for t in tasks)),
            "types": dict(Counter(t["meta"]["video_type"] for t in tasks)),
        }
    manifest["status_sha256"] = fingerprint(status)
    dump(folder / "metadata/agent-index.json", json.dumps(status, ensure_ascii=False, indent=1) + "\n")
    dump(q / "expansion.json", json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    build(a.parse_args().folder)
