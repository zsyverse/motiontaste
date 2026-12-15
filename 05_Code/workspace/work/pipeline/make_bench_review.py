#!/usr/bin/env python3
"""Review, revise and re-review briefs for the benchmark's text tasks that lack an accepted review (2026-12-11).

    python3 -I work/pipeline/make_bench_review.py review     # tasks parts + review briefs brv_pNN, queue brv_queue.txt
    python3 -I work/pipeline/make_bench_review.py revise     # after the reviews: reviser brr_pNN + re-review brh_pNN, queue brr_queue.txt

Files in seed_sources/prompt_pool/audit/bench_review/. Accepted revisions go back under their original ids through
collect_revisions.py, so the benchmark keeps its 400 task ids.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_review_unreviewed as m
import make_revise_unreviewed as r

D = m.PP / "audit" / "bench_review"; R = D / "revised"; Q = m.Q


def review() -> None:
    reviewed = m.b.load_rubric_reviews()
    tasks = [json.loads(l) for l in (m.DATA / "dataset" / "benchmark" / "benchmark_400_all.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = [t for t in tasks if t["mode"] != "V2C" and (reviewed.get(t["task_id"]) or {}).get("verdict") != "accept"]
    todo.sort(key=lambda t: (bool(t["meta"].get("long")), t["task_id"]))
    D.mkdir(parents=True, exist_ok=True)
    queue = []
    for n, i in enumerate(range(0, len(todo), m.PART), 1):
        tp = D / f"tasks_p{n:03d}.jsonl"; rv = D / f"review_g{n:03d}.json"
        tp.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in todo[i:i + m.PART]), encoding="utf-8")
        (Q / f"brv_p{n:03d}.txt").write_text(m.BRIEF.format(pp=m.PP, data=m.DATA, tasks=tp, review=rv), encoding="utf-8")
        queue.append(f"brv_p{n:03d} {rv}")
    (Q / "brv_queue.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    print(f"{len(todo)} tasks -> {len(queue)} parts")


def revise() -> None:
    R.mkdir(parents=True, exist_ok=True)
    queue = []
    for rv in sorted(D.glob("review_g*.json")):
        n = rv.stem[-3:]
        if not any(v.get("verdict") == "revise" for v in json.loads(rv.read_text(encoding="utf-8")).values()):
            continue
        out = R / f"tasks_p{n}.jsonl"; rr = R / f"review_h{n}.json"
        (Q / f"brr_p{n}.txt").write_text(r.REVISE.format(pp=m.PP, data=m.DATA, review=rv, tasks=D / f"tasks_p{n}.jsonl", out=out, chk=Q / f"chk_brr_p{n}"), encoding="utf-8")
        (Q / f"brh_p{n}.txt").write_text(m.BRIEF.format(pp=m.PP, data=m.DATA, tasks=out, review=rr) + r.REREVIEW.format(prev=rv), encoding="utf-8")
        queue.append(f"brr_p{n} {out} brh_p{n} {rr}")
    (Q / "brr_queue.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    print(len(queue), "parts")


EXTRA2 = """
Second round for benchmark tasks. In this input, also revise tasks whose verdict is "reject": most were rejected for naming a real brand, product, platform or person. Replace a brand, product or platform name with an invented name or a generic description; replace a named real person with a description of their role and period that keeps the stated facts true (drop any fact that only makes sense with the name). Then fix the other problems the review lists. Some input tasks are already revisions (ids ending in r, with meta.replaces); for them keep meta.replaces as it is and write the new id as "<input id>r".
"""


def revise2() -> None:
    """Round 2: round-0 rejects + round-1 revisions whose re-review is not accept. Queue: brr2_queue.txt."""
    R2 = D / "revised2"; R2.mkdir(parents=True, exist_ok=True)
    tasks, reviews = [], {}
    for rv in sorted(D.glob("review_g*.json")):
        d = json.loads(rv.read_text(encoding="utf-8"))
        for l in (D / f"tasks_p{rv.stem[-3:]}.jsonl").read_text(encoding="utf-8").splitlines():
            t = json.loads(l)
            if d.get(t["task_id"], {}).get("verdict") == "reject":
                tasks.append(t); reviews[t["task_id"]] = d[t["task_id"]]
    for rv in sorted(R.glob("review_h*.json")):
        d = json.loads(rv.read_text(encoding="utf-8"))
        for l in (R / f"tasks_p{rv.stem[-3:]}.jsonl").read_text(encoding="utf-8").splitlines():
            t = json.loads(l)
            if d.get(t["task_id"], {}).get("verdict") in ("revise", "reject"):
                tasks.append(t); reviews[t["task_id"]] = d[t["task_id"]]
    queue = []
    for n, i in enumerate(range(0, len(tasks), m.PART), 1):
        tp = R2 / f"in_p{n:03d}.jsonl"; rv = R2 / f"in_review_p{n:03d}.json"; out = R2 / f"tasks_p{n:03d}.jsonl"; rr = R2 / f"review_h{n:03d}.json"
        part = tasks[i:i + m.PART]
        tp.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in part), encoding="utf-8")
        rv.write_text(json.dumps({t["task_id"]: reviews[t["task_id"]] for t in part}, ensure_ascii=False, indent=0), encoding="utf-8")
        (Q / f"brr2_p{n:03d}.txt").write_text(r.REVISE.format(pp=m.PP, data=m.DATA, review=rv, tasks=tp, out=out, chk=Q / f"chk_brr2_p{n:03d}") + EXTRA2, encoding="utf-8")
        (Q / f"brh2_p{n:03d}.txt").write_text(m.BRIEF.format(pp=m.PP, data=m.DATA, tasks=out, review=rr) + r.REREVIEW.format(prev=rv), encoding="utf-8")
        queue.append(f"brr2_p{n:03d} {out} brh2_p{n:03d} {rr}")
    (Q / "brr2_queue.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    print(len(tasks), "tasks ->", len(queue), "parts")


if __name__ == "__main__":
    {"review": review, "revise": revise, "revise2": revise2}.get(sys.argv[1], lambda: None)()


def revise3() -> None:
    """Round 3: round-2 revisions whose re-review is still not accept. Queue: brr3_queue.txt."""
    P = D / "revised2"; R3 = D / "revised3"; R3.mkdir(parents=True, exist_ok=True)
    tasks, reviews = [], {}
    for rv in sorted(P.glob("review_h*.json")):
        d = json.loads(rv.read_text(encoding="utf-8"))
        for l in (P / f"tasks_p{rv.stem[-3:]}.jsonl").read_text(encoding="utf-8").splitlines():
            t = json.loads(l)
            if d.get(t["task_id"], {}).get("verdict") in ("revise", "reject"):
                tasks.append(t); reviews[t["task_id"]] = d[t["task_id"]]
    queue = []
    for n, i in enumerate(range(0, len(tasks), 13), 1):
        tp = R3 / f"in_p{n:03d}.jsonl"; rv = R3 / f"in_review_p{n:03d}.json"; out = R3 / f"tasks_p{n:03d}.jsonl"; rr = R3 / f"review_h{n:03d}.json"
        part = tasks[i:i + 13]
        tp.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in part), encoding="utf-8")
        rv.write_text(json.dumps({t["task_id"]: reviews[t["task_id"]] for t in part}, ensure_ascii=False, indent=0), encoding="utf-8")
        (Q / f"brr3_p{n:03d}.txt").write_text(r.REVISE.format(pp=m.PP, data=m.DATA, review=rv, tasks=tp, out=out, chk=Q / f"chk_brr3_p{n:03d}") + EXTRA2, encoding="utf-8")
        (Q / f"brh3_p{n:03d}.txt").write_text(m.BRIEF.format(pp=m.PP, data=m.DATA, tasks=out, review=rr) + r.REREVIEW.format(prev=rv), encoding="utf-8")
        queue.append(f"brr3_p{n:03d} {out} brh3_p{n:03d} {rr}")
    (Q / "brr3_queue.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    print(len(tasks), "tasks ->", len(queue), "parts")


if len(sys.argv) > 1 and sys.argv[1] == "revise3":
    revise3()


EXTRA4 = """
Fourth round. In each earlier round the listed problem was fixed and the re-review then found another detail of the prompt that the checks did not cover, or a check that asked for more than the prompt states. So before writing a task, go through its prompt clause by clause: every element, count, colour, typeface, position, order, timing and motion the prompt states must be covered by a check, or be removed from the prompt if it is not essential to the request; and no check may require anything the prompt does not state. Keep 3 to 8 checks; when that is not enough, simplify the prompt instead of adding checks. Keep the task's subject, video type, duration, canvas and meta.source_ids.
"""


def revise4(n: int = 4) -> None:
    """Round 4 (2026-12-12): round-3 revisions still not accepted + benchmark tasks with a non-accept review that no
    round revised. Queue: brr4_queue.txt."""
    R4 = D / f"revised{n}"; R4.mkdir(parents=True, exist_ok=True)
    tasks, reviews = [], {}
    P = D / f"revised{n - 1}"
    for rv in sorted(P.glob("review_h*.json")):
        d = json.loads(rv.read_text(encoding="utf-8"))
        for l in (P / f"tasks_p{rv.stem[-3:]}.jsonl").read_text(encoding="utf-8").splitlines():
            t = json.loads(l)
            if d.get(t["task_id"], {}).get("verdict") in ("revise", "reject"):
                tasks.append(t); reviews[t["task_id"]] = d[t["task_id"]]
    left = set((m.DATA / "dataset" / "benchmark" / "not_accepted.txt").read_text().split())
    for f in D.glob("revised*/revised_reviews.json"):      # already accepted in an earlier round (written by collect_revisions.py)
        left -= {k for k, v in json.loads(f.read_text(encoding="utf-8")).items() if v.get("verdict") == "accept"}
    have = {t["task_id"].rstrip("r") for t in tasks}
    for rv in sorted(D.glob("review_g*.json")):
        d = json.loads(rv.read_text(encoding="utf-8"))
        for l in (D / f"tasks_p{rv.stem[-3:]}.jsonl").read_text(encoding="utf-8").splitlines():
            t = json.loads(l)
            if t["task_id"] in left and t["task_id"].rstrip("r") not in have and d.get(t["task_id"], {}).get("verdict") != "accept":
                tasks.append(t); reviews[t["task_id"]] = d[t["task_id"]]
    queue = []
    for k, i in enumerate(range(0, len(tasks), 8), 1):
        tp = R4 / f"in_p{k:03d}.jsonl"; rv = R4 / f"in_review_p{k:03d}.json"; out = R4 / f"tasks_p{k:03d}.jsonl"; rr = R4 / f"review_h{k:03d}.json"
        part = tasks[i:i + 8]
        tp.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in part), encoding="utf-8")
        rv.write_text(json.dumps({t["task_id"]: reviews[t["task_id"]] for t in part}, ensure_ascii=False, indent=0), encoding="utf-8")
        (Q / f"brr{n}_p{k:03d}.txt").write_text(r.REVISE.format(pp=m.PP, data=m.DATA, review=rv, tasks=tp, out=out, chk=Q / f"chk_brr{n}_p{k:03d}") + EXTRA2 + EXTRA4, encoding="utf-8")
        (Q / f"brh{n}_p{k:03d}.txt").write_text(m.BRIEF.format(pp=m.PP, data=m.DATA, tasks=out, review=rr) + r.REREVIEW.format(prev=rv), encoding="utf-8")
        queue.append(f"brr{n}_p{k:03d} {out} brh{n}_p{k:03d} {rr}")
    (Q / f"brr{n}_queue.txt").write_text("\n".join(queue) + "\n", encoding="utf-8")
    print(len(tasks), "tasks ->", len(queue), "parts:", " ".join(t["task_id"] for t in tasks))


if len(sys.argv) > 1 and sys.argv[1] in ("revise4", "revise5", "revise6"):
    revise4(int(sys.argv[1][-1]))
