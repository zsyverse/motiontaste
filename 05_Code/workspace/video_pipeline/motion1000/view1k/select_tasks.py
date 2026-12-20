"""Freeze independent T2V tasks and an ordered replacement pool, locally only."""

import argparse
import collections
import random
import re
from pathlib import Path
from urllib.parse import unquote

from ..choose import D, H, M, canon, dump, lookup, records, safe

EXCLUDED = (
    M / "tasks_200.jsonl",
    M / "eval_tasks.jsonl",
    M / "effort20/tasks.jsonl",
    M / "retrain_v2/eval_tasks.jsonl",
    H / "pilot16.jsonl",
    D / "val/val_holdout_500_all.jsonl",
    D / "benchmark/benchmark_400_all.jsonl",
    D / "benchmark/heldout_related.jsonl",
)
EXTRA = re.compile(
    r"(?i)\b(?:nudes?|lingerie|bra|intimate|kiss\w*|seduc\w*|sensual|swimsuit|topless|undress\w*|"
    r"violence|blood|knife|weapons?|drug|warfare|explosive|bodybuilder|pin[- ]?up|"
    r"celebr\w*|game\w*|playstation|nintendo|xbox|esports|anime|cosplay|franchise|film|"
    r"cartoon network|movie|superhero|star trek|fan art|panda express|pooh|batman|hulk|doraemon|"
    r"jurassic|avengers|sailor moon|disneyland|nemo|peter pan|wolverine|digimon|looney tunes|"
    r"racing driver|news anchor|youtuber|athlete|rapper|painter|photograph of|portrait|histor\w*|"
    r"biograph\w*|famous|king|queen|pope|emperor|prince|princess|dictator|general|legendary|"
    r"physicist|poet|composer|revolution|election|award winner|nba|nfl|footballer|professor|"
    r"dr\.|jesus|muhammad|confucius|mao|hitler|caesar|aristotle|pythagoras|galileo|plato|"
    r"crypto\w*|ciphers?|encrypt\w*|decrypt\w*|malware|hack\w*|exploit\w*|penetration|"
    r"virus\w*|bacter\w*|genome|genetic|vaccine|dna|biotech|mutation|antibody|culturing|pcr|"
    r"laboratory|biolog\w*|chemical|medical|surgery|infection|plasmid|detonat\w*)\b|"
    r"动画片|动漫|二次元|人物传记|卡通人物|偶像|皇帝|诗人|著名|伟人|古代|古人|历史|名将|"
    r"领导人|科学家|游戏|明星|球员|运动员|影视|电影|角色扮演|复现|模仿|比基尼|内衣|亲吻|"
    r"暴力|血腥|病毒|细菌|病原|实验室|生物|基因|化学|医学|攻击|加密|解密|破解|漏洞|软件逆向"
)


def allowed_topic(task):
    """Keep named biographies and sensitive topics out of the animation queue."""
    meta = task["meta"]
    source = unquote(str(meta.get("facts_source") or ""))
    if re.search("wikipedia|wikimedia", source, re.IGNORECASE):
        topic = re.split(r"[/#?]| [–—]| \(|（", source.split("/wiki/")[-1])[0].replace("_", " ")
        if sum(ch.isupper() for ch in topic) > 1 or "·" in topic:
            return False
        if re.search(
            r"(?i)\b(?:born|biography|life of|statue of|depict(?:ing)? him|dynasty|"
            r"portrait|century|monarch|caesar|artist|scholar|sculptor|philosopher|inventor|"
            r"poet|archbishop|prime minister|writer|conqueror|pope|saint|disciple|"
            r"socrates|plato|anansi|sappho|herodotus|archimedes|thales|euclid|homer|"
            r"veda|buddha|aristotle|hades|giotto|confucianism|vishnu|shiva|war|army|"
            r"crypt\w*|factorization|discrete logarithm|prime numbers?|elliptic curves?)\b|"
            r"王祯|傅恒|伏爾泰|刘半农|刘统勋|劉家昌|吴良镛|吴镇|安瑟莫|张辽|徐克|柏拉图|沈万三|"
            r"波你尼|王时敏|王蒙|甘英|約翰|老子|王子|苏格拉底|虞世南|计成|谢缵泰|韦庄|苏拉|"
            r"朱熹|一世|三世|唐代|秦始皇|汉朝|王朝|朝代|使徒|嫦娥|神话|神話|武侠|传记|"
            r"密码|密钥|质因数|素数|加农炮|戰|之战|选举|恐怖主义|绑架|火药",
            topic + " " + task["prompt"],
        ):
            return False
    return not re.search(
        r"(?i)\b(?:political campaign|bodybuilder|cryptography|prime factor|encryption|"
        r"private key|public key|satoshi|deepfake|biosafety|opiate|self[- ]harm)\b|"
        r"密码|密钥|青少年裸|衣不蔽体|袭击|政客",
        task["prompt"],
    )


def qualified(*, max_chars=620, max_frames=390):
    ids, prompts, sources = set(), set(), set()
    for path in EXCLUDED:
        for task in records(path):
            ids.add(task["task_id"])
            prompts.add(canon(task["prompt"]))
            meta = task["meta"]
            if "source_ids" in meta:
                sources.update(meta["source_ids"])
            else:
                ids.add(meta["linked_pool_task_id"])
                sources.add(meta["cand_id"])
    if (H / "omit.txt").exists():
        ids.update((H / "omit.txt").read_text().split())
    split = lookup("split_index.tsv", "split")
    tier = lookup("train/premium/premium_index.tsv", "tier")
    for task in records(D / "train/premium/premium_10000.jsonl"):
        tid, m, c = task["task_id"], task["meta"], task["canvas"]
        text, refs = canon(task["prompt"]), set(m["source_ids"])
        if not (
            tid not in ids
            and re.fullmatch(r"[\w-]+", tid, re.ASCII)
            and text
            and text not in prompts
            and refs
            and not refs & sources
            and split[tid] in {"sft_8k", "reserve_pool"}
            and tier[tid] == "A"
            and m["licence_class"] == "open"
            and task["mode"] == "T2V"
            and not task.get("assets")
            and m.get("subject") not in {"历史", "游戏", "儿童", "医疗", "化学", "医学", "生物"}
            and m["language"] in {"zh", "en"}
            and 1 <= m["video_type"] <= 11
            and m["aspect"] in {"16:9", "1:1", "9:16"}
            and c["fps"] == 30
            and c["durationInFrames"] % 30 == 0
            and 120 <= c["durationInFrames"] <= max_frames
            and len(task["prompt"]) <= max_chars
            and allowed_topic(task)
            and safe(task)
            and not EXTRA.search(task["prompt"] + " " + str(m.get("subtype")))
        ):
            continue
        yield task


def select(candidates, omitted=()):
    pool = collections.defaultdict(list)
    for task in candidates:
        if task["task_id"] not in omitted:
            pool[task["meta"]["video_type"]].append(task)
    rng = random.Random(20261220)
    weights = (100, 95, 185, 103, 85, 120, 28, 65, 61, 88, 70)
    counts, features = collections.Counter(), collections.Counter()
    seen, sources = set(), set()
    for bucket in pool.values():
        rng.shuffle(bucket)

    def score(task):
        m = task["meta"]
        kind = m["video_type"]
        duration = task["canvas"]["durationInFrames"] / 30
        return (
            0.09 * max(duration - 9, 0)
            + 0.07 * (duration < 6)
            + 0.00068 * len(task["prompt"])
            + 0.14 * (m["detail"] == "full_spec")
            - 0.75
            * (m["language"] == "zh" and features[(kind, "language", "zh")] < counts[kind] * 0.15)
            + sum(
                weight * features[kind, k, m.get(k)]
                for k, weight in (
                    ("target_style_family", 0.018),
                    ("aspect", 0.004),
                    ("detail", 0.007),
                    ("subtype", 0.015),
                )
            )
        )

    while any(pool.values()):
        k = min((k for k, b in pool.items() if b), key=lambda k: ((counts[k] + 1) / weights[k - 1], k))
        task = min(pool[k], key=score)
        pool[k].remove(task)
        prompt, refs = canon(task["prompt"]), set(task["meta"]["source_ids"])
        if prompt in seen or refs & sources:
            continue
        seen.add(prompt)
        sources.update(refs)
        counts[k] += 1
        for field in ("language", "target_style_family", "aspect", "detail", "subtype"):
            features[k, field, task["meta"].get(field)] += 1
        yield task


# The first 1,350 records remain frozen even when the collection is extended.
# Apply the extra review to the newly admitted long briefs and reserve topics.
EXTENSION_OMIT = re.compile(
    r"(?i)\b(?:Nagarjuna|Huineng|Hippocrates|Krishna|Gaiseric|Madhvacharya|Lucretius|"
    r"Mira Castellanos|Marisol Vey|Jonas Pereira|Vote Ines|Wang Ling|Guanqiu Jian|"
    r"Wen Qin|Zhuge Dan|Ilse Varnhagen|Ada Nwosu|Homer|Chef Imani|elections?|"
    r"starring|actor|actress|portray|biopic|histor\w*|war|military|fighte?r|"
    r"cult of personality|vampires?|rifles?|bomb\w*|arson|spyware|phishing|"
    r"spamming|blockchain|prime[- ]counting|password\w*|hashing|games?|"
    r"chemical|chemistry|ammonia|oxides?|hydrides?|borohydride|potassium|acid|"
    r"benzene|cyanide|perchlorate|sulf\w*|fluoride|stibine|chlorate|manganate|"
    r"radium|ferti[ls]i[sz]er|formaldehyde|reaction|tetraoxide|tetroxide|"
    r"oomycete|cell signaling|slavery|defecation|piercing|homophobia|abuse|"
    r"nuclear|toxic|suicide|cultivat\w*|organisms?|pathogen\w*)\b|"
    r"壽春三叛|冯梦龙|王澍|五馬渡江|竺可桢|决斗|決鬥|帝國|名家|历史|歷史|半裸|露骨"
)


def extension(directory, omitted):
    old = [t for name in ("main", "reserve") for t in records(directory / f"{name}.jsonl")]
    if len(old) != 1350:
        raise ValueError("Expected the frozen main and reserve files")
    avoid = omitted | {t["task_id"] for t in old}
    seen = {canon(t["prompt"]) for t in old}
    sources = {s for t in old for s in t["meta"]["source_ids"]}
    for t in qualified(max_chars=1800, max_frames=450):
        if t["task_id"] in avoid or canon(t["prompt"]) in seen:
            continue
        if sources.intersection(t["meta"]["source_ids"]):
            continue
        source = unquote(str(t["meta"].get("facts_source", ""))).replace("_", " ")
        if not EXTENSION_OMIT.search(source + " " + t["prompt"]):
            yield t


def main():
    import itertools

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extend", type=Path, help="Append to a frozen queue directory")
    parser.add_argument("--omit", type=Path, default=Path(__file__).with_name("omit.txt"))
    args = parser.parse_args()
    omitted = set(args.omit.read_text().split()) if args.omit.is_file() else set()
    if args.extend:
        if args.output:
            parser.error("--extend uses its own directory")
        chosen = list(select(extension(args.extend, omitted)))
        print("extension", len(chosen), dump(args.extend / "extension.jsonl", chosen))
        return
    chosen = list(itertools.islice(select(qualified(), omitted), 1350))
    if len(chosen) != 1350:
        raise RuntimeError("Insufficient distinct tasks")
    for key in ["video_type", "language", "aspect", "detail"]:
        print(key, collections.Counter(t["meta"][key] for t in chosen[:1000]))
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
        for name, group in [("main", chosen[:1000]), ("reserve", chosen[1000:])]:
            print(name, dump(args.output / f"{name}.jsonl", group))


if __name__ == "__main__":
    main()
