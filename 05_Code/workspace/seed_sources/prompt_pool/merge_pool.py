"""Merge the accepted tasks of every iteration into pool.jsonl and write pool_stats.md.

    python3 seed_sources/prompt_pool/merge_pool.py

A task is accepted when its iteration's check_fails.json does not list it and its review (review.json, if the reviewer
saw it) is not "reject" or "revise". A later iteration may replace a task: a task whose meta.replaces names an earlier
task_id supersedes it. Quota tallies follow SPEC.md section 2.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from duration_rules import BUCKETS, duration_bucket

TARGET = {"video_type": {1: 12, 2: 12, 3: 13, 4: 12, 5: 9, 6: 10, 7: 7, 8: 9, 9: 5, 10: 4, 11: 7},
          "detail": {"one_line": 25, "short_brief": 35, "structured_brief": 25, "full_spec": 15},
          "style_cue": {"none": 30, "mood": 25, "named_style": 15, "reference": 10, "tokens": 20},
          "aspect": {"16:9": 55, "9:16": 30, "1:1": 15}, "stream": {"S1": 30, "S2": 35, "S3": 15, "S4": 20}}


def main() -> None:
    accepted, rejected = {}, Counter()
    wf = HERE / "withdrawn.tsv"     # tasks withdrawn by a user decision (one task_id per line, then a tab and the reason)
    withdrawn = {l.split("\t")[0].strip() for l in wf.read_text().splitlines() if l.strip()} if wf.exists() else set()
    for it in sorted((HERE / "iterations").iterdir(), key=lambda d: (int(re.match(r"v(\d+)", d.name).group(1)) if re.match(r"v(\d+)", d.name) else 0, d.name)):   # numeric: v10 after v9
        tf = it / "tasks.jsonl"
        if not tf.exists() or (it / ".writing").exists():   # v58: skip iterations still being written (writer v56 saw its drafts in the pool)
            continue
        fails = json.loads((it / "check_fails.json").read_text()) if (it / "check_fails.json").exists() else {}
        review = json.loads((it / "review.json").read_text()) if (it / "review.json").exists() else {}
        for line in tf.read_text().splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            tid = t["task_id"]
            verdict = (review.get(tid) or {}).get("verdict")
            if tid in fails:
                rejected["check"] += 1
                continue
            if verdict in ("reject", "revise"):
                rejected[f"review:{verdict}"] += 1
                continue
            t["meta"]["iteration"] = it.name
            for old in t["meta"].get("replaces") or []:
                accepted.pop(old, None)
            accepted[tid] = t
    for w in withdrawn:
        if accepted.pop(w, None) is not None:
            rejected["withdrawn"] += 1
    of = HERE / "licence_overrides.tsv"   # licence corrections from the full licence check: task_id, licence, licence_class, note
    if of.exists():
        for l in of.read_text().splitlines():
            parts = l.split("\t")
            if len(parts) >= 3 and parts[0] in accepted:
                accepted[parts[0]]["meta"]["licence"] = parts[1]
                accepted[parts[0]]["meta"]["licence_class"] = parts[2]
                accepted[parts[0]]["meta"]["licence_note"] = parts[3] if len(parts) > 3 else ""
    pool = list(accepted.values())
    (HERE / "pool.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in pool))
    n = len(pool)
    md = ["# 提示词池统计\n", f"由 `merge_pool.py` 生成。池中 {n} 条；没进池的：" + "，".join(f"{k} {v}" for k, v in rejected.items()) + "。\n"]
    short = [t for t in pool if t["meta"].get("long") is not True]
    long = [t for t in pool if t["meta"].get("long") is True]
    durations = Counter(dict.fromkeys(BUCKETS, 0))
    durations.update(duration_bucket(t["meta"]) for t in pool)
    md.append(f"- duration: {dict(durations)}")
    md.append(f"- Short shots: {dict(Counter(t['meta'].get('shots') for t in short))}")
    for key in (*TARGET, "shots"):
        md.append(f"- Long {key}: {dict(Counter(t['meta'].get(key) for t in long))}")
    for key, tgt in TARGET.items():
        cnt = Counter(t["meta"].get(key) for t in short)
        md.append(f"- {key}：" + "，".join(f"{k} {cnt.get(k, 0)}（{cnt.get(k, 0) / max(1, len(short)):.0%}，目标 {v}%）" for k, v in tgt.items()))
    fam = Counter(t["meta"].get("target_style_family") for t in short)
    md.append(f"- 目标风格族：{dict(sorted(fam.items()))}；第 13 族占 {fam.get(13, 0) / max(1, len(short)):.0%}（上限 8%）")
    pairs = {(t["meta"].get("target_style_family"), t["meta"].get("video_type")) for t in pool}
    md.append(f"- 风格族 × 类型已覆盖 {len(pairs)} / 220 格")
    md.append(f"- 语言：{dict(Counter(t['meta'].get('language') for t in pool))}；许可：{dict(Counter(t['meta'].get('licence_class') for t in pool))}")
    (HERE / "pool_stats.md").write_text("\n".join(md) + "\n")
    # names registry for writers (SPEC rule 17): invented names in quotes or after "called/named"
    reg = Counter()
    for t in pool:
        p = t["prompt"]
        reg.update(re.findall(r"(?:called|named)\s+([A-Z][\w'&-]+(?:\s+[A-Z][\w'&-]+)*)", p))
        reg.update(q.strip() for q in re.findall(r"[\"“]([^\"”]{2,40})[\"”]", p)
                   if re.fullmatch(r"(?:[A-Z][\w'&-]+)(?:\s+[A-Z][\w'&-]+){0,3}", q.strip()))
    (HERE / "names_registry.txt").write_text("".join(f"{k}\t{v}\n" for k, v in reg.most_common()))
    print(f"pool {n}; rejected {dict(rejected)}")


if __name__ == "__main__":
    main()
