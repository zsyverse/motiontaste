#!/usr/bin/env python3
"""Collect accepted in-place revisions (2026-12-11 review rounds) into seed_sources/prompt_pool/pool_revisions.jsonl.

    python3 -I work/pipeline/collect_revisions.py

Reads every audit/*/revised*/tasks_p*.jsonl (ids "<old id>r…", meta.replaces [old id]) with its re-review review_h*.json.
A revision whose re-review is "accept" is written under the ORIGINAL task id, so task ids and splits do not change;
build_training_splits.py applies the file after the splits are computed. The re-reviews are also written keyed by
original id (revised_reviews.json beside the parts) so load_rubric_reviews sees them as the task's latest review.
A later round (revised2/) overrides an earlier one. pool.jsonl itself is never edited.
"""
import json, collections
from pathlib import Path

PP = Path(__file__).resolve().parents[2] / "seed_sources" / "prompt_pool"
STABLE = ("mode", "assets")   # a revision may not change these


def main() -> None:
    pool = {}
    for l in (PP / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            t = json.loads(l); pool[t["task_id"]] = t
    final: dict[str, dict] = {}
    stats = collections.Counter()
    for rdir in sorted(PP.glob("audit/*/revised*")):          # revised, revised2, ... in order
        reviews: dict[str, dict] = {}
        for f in sorted(rdir.glob("review_h*.json")):
            try:
                reviews.update({k: v for k, v in json.loads(f.read_text(encoding="utf-8")).items() if isinstance(v, dict)})
            except Exception as e:
                print("unreadable", f.name, e)
        by_orig: dict[str, dict] = {}
        for f in sorted(rdir.glob("tasks_p*.jsonl")):
            for l in f.read_text(encoding="utf-8").splitlines():
                try:
                    t = json.loads(l)
                except Exception:
                    continue
                rid = t["task_id"]; orig = (t["meta"].get("replaces") or [None])[0]
                while orig not in pool and orig and orig.endswith("r"):      # second round: "<id>rr" replaces "<id>r"
                    orig = orig[:-1]
                if orig not in pool:      # a pool task whose own id ends in "r" keeps its old meta.replaces: go by the revision's id
                    orig = rid
                    while orig not in pool and orig.endswith("r"):
                        orig = orig[:-1]
                rv = reviews.get(rid)
                stats[f"{rdir.parent.name}/{rdir.name}: " + (rv or {}).get("verdict", "not re-reviewed")] += 1
                if orig not in pool or rv is None:
                    continue
                by_orig[orig] = rv
                o = pool[orig]
                if rv.get("verdict") != "accept" or any(t.get(k) != o.get(k) for k in STABLE) or t["meta"].get("source_ids") != o["meta"].get("source_ids"):
                    continue
                t = json.loads(json.dumps(t)); t["task_id"] = orig; t["split"] = o["split"]
                t["meta"].pop("replaces", None)
                if o["meta"].get("replaces"):
                    t["meta"]["replaces"] = o["meta"]["replaces"]
                t["meta"]["revised_round"] = f"{rdir.parent.name}/{rdir.name}"
                final[orig] = t
        (rdir / "revised_reviews.json").write_text(json.dumps(by_orig, ensure_ascii=False, indent=0), encoding="utf-8")
    (PP / "pool_revisions.jsonl").write_text("".join(json.dumps(final[k], ensure_ascii=False) + "\n" for k in sorted(final)), encoding="utf-8")
    for k in sorted(stats):
        print(k, stats[k])
    print("accepted revisions written:", len(final))


if __name__ == "__main__":
    main()
