"""Read-only final audit of surviving pool tasks; stdlib only.

Run: python3 seed_sources/prompt_pool/final_audit.py [--jobs 2]
Writes only audit/final/. Runs an unchanged checker copy in an isolated tree,
including the original batch plan/revision context, and removes temporary files.
The separate global similarity join is exact (frequency-ordered prefix blocking).
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from duration_rules import BUCKETS, duration_bucket
OUT = HERE / "audit" / "final"
TOKEN = re.compile(r"[a-z0-9]+|[㐀-鿿]")  # Same normalization as check_tasks.words.

# Introduction versions are recorded only where explicitly annotated in the
# checker. Unknown history must not be represented as an original-era failure.
REASONS = [
    (r"^duplicate task_id$", "duplicate_task_id", None),
    (r"^missing ", "missing_schema_field", None),
    (r"^canvas ", "canvas_aspect_mismatch", None),
    (r"^duration ", "duration_fps_frames", None),
    (r"^detail labels as ", "detail_label_mismatch", None),
    (r"^style leak:", "style_leak", None),
    (r"^opens with the duration", "duration_opening", None),
    (r"^announces a shot count", "announced_shot_count", None),
    (r"^text colour ", "text_contrast_below_3", None),
    (r"^meta.notes say", "checked_source_without_facts_source", 52),
    (r"^full_spec names no colour", "full_spec_missing_colour", 54),
    (r"^three or more equal-length", "equal_length_timed_blocks", 54),
    (r"^atrocity topic", "held_back_atrocity_topic", 64),
    (r"^loop returns", "loop_restart_mismatch", 68),
    (r"^prompt says its content", "fictional_invented_unverified_disclaimer", 90),
    (r"^meta.shots ", "shot_count_above_detail_cap", None),
    (r"^S3 task needs mode", "s3_missing_mode_or_assets", None),
    (r"^assets not in", "unknown_asset", None),
    (r"^S3 task needs reward", "s3_missing_aspect_lock", None),
    (r"^S4 task without", "s4_missing_facts_source", None),
    (r"^recognisable character", "recognisable_ip", None),
    (r"^on-screen text needs", "text_reading_time", None),
    (r"^banned term ", "banned_term", None),
    (r"^real brand ", "real_brand", None),
    (r"^link in prompt$", "link_in_prompt", None),
    (r"^\d+ checks ", "check_count", None),
    (r"^style_disclosed true", "style_disclosed_with_none_or_mood", None),
    (r"^overlaps an eval-only", "eval_benchmark_overlap", None),
    (r"^near-duplicate of ", "near_duplicate", None),
]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def protected_manifest():
    paths = [HERE / n for n in ("pool.jsonl", "check_tasks.py", "duration_rules.py", "candidates.jsonl", "merge_pool.py", "build_candidates.py", "SPEC.md", "LOG.md")]
    paths += [p for p in (HERE / "iterations").rglob("*") if p.is_file()]
    return {str(p.relative_to(HERE)): sha(p) for p in sorted(paths)}


def iteration_key(name):
    m = re.match(r"v(\d+)", name)
    return (int(m[1]) if m else -1, name)


def classify(reason):
    for pattern, kind, since in REASONS:
        if re.search(pattern, reason):
            return kind, since
    return "unclassified", None


def read_targets():
    # Read the literal without importing a module that can write pool.jsonl.
    tree = ast.parse((HERE / "merge_pool.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TARGET" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("merge_pool.py has no literal TARGET")


def prepare_checker(root, pool_bytes, groups):
    """Preserve HERE/ROOT semantics; all checker writes stay under the temp root."""
    mirror = root / "seed_sources" / "prompt_pool"
    mirror.mkdir(parents=True)
    shutil.copy2(HERE / "check_tasks.py", mirror / "check_tasks.py")
    (mirror / "pool.jsonl").write_bytes(pool_bytes)
    (mirror / "audit/bench_coverage").mkdir(parents=True)
    shutil.copy2(HERE / "audit/bench_coverage/coverage_targets.json", mirror / "audit/bench_coverage")
    for name in ("style_variants.json", "duration_rules.py", "pool_io.py", "candidates.jsonl"):
        if (HERE / name).exists():
            shutil.copy2(HERE / name, mirror / name)
    (mirror / "assets").mkdir()
    for name in ("assets.jsonl", "asset_packs.jsonl"):
        if (HERE / "assets" / name).exists():
            shutil.copy2(HERE / "assets" / name, mirror / "assets" / name)
    # Copy only the Python dependency files, not the entire crawl's data.
    label_src = HERE.parents[1] / "seed_sources/crawl_v1/scripts/a7_scripts"
    label_dst = root / "seed_sources/crawl_v1/scripts/a7_scripts"
    label_dst.mkdir(parents=True)
    for p in label_src.glob("*.py"):
        shutil.copy2(p, label_dst / p.name)
    eval_src = HERE.parents[1] / "work/refs/crawl_v2/b9_docs_assets_eval/eval_prompts"
    eval_dst = root / "work/refs/crawl_v2/b9_docs_assets_eval/eval_prompts"
    if eval_src.exists():
        eval_dst.parent.mkdir(parents=True)
        eval_dst.symlink_to(eval_src, target_is_directory=True)  # Checker only reads this corpus.
    for iteration, tasks in groups.items():
        batch = mirror / "iterations" / iteration
        batch.mkdir(parents=True)
        (batch / "tasks.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks), encoding="utf-8")
        for name in ("plan.jsonl", "revise.jsonl"):
            src = HERE / "iterations" / iteration / name
            if src.exists():
                shutil.copy2(src, batch / name)
    return mirror


def parse_warnings(report, task_ids):
    section = report.split("\n## Warnings\n", 1)[1].split("\n## Name notes (usually noise)\n", 1)[0]
    # Warning evidence can contain newlines and semicolons. Only actual task-ID
    # bullets are record boundaries; preserve every intervening continuation.
    pattern = re.compile(r"(?m)^- (" + "|".join(re.escape(tid) for tid in sorted(task_ids)) + r"): ")
    matches = list(pattern.finditer(section))
    return {match[1]: section[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(section)].strip()
            for i, match in enumerate(matches)}


def run_batch(mirror, iteration, n):
    batch = mirror / "iterations" / iteration
    started = time.monotonic()
    result = subprocess.run([sys.executable, "-I", "-B", str(mirror / "check_tasks.py"), str(batch / "tasks.jsonl")],
                            cwd=mirror, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True, check=True)
    report = (batch / "check_report.md").read_text(encoding="utf-8")
    fails = json.loads((batch / "check_fails.json").read_text(encoding="utf-8"))
    task_ids = {json.loads(line)["task_id"] for line in (batch / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    warnings = parse_warnings(report, task_ids)
    expected = re.search(r"(\d+) tasks, (\d+) failing, (\d+) warnings ->", result.stdout)
    if not expected or tuple(map(int, expected.groups())) != (n, len(fails), len(warnings)):
        raise RuntimeError(f"Checker report/count mismatch in {iteration}: {result.stdout}")
    return fails, warnings, report, {"tasks": n, "failing_tasks": len(fails), "warning_tasks": len(warnings),
                                     "seconds": round(time.monotonic() - started, 3)}


def audit_checks(mirror, groups, jobs):
    fails, warnings, runs = {}, {}, {}
    pool_sha256 = sha(mirror / "pool.jsonl")
    reports = OUT / "check_reports"
    reports.mkdir(exist_ok=True)
    ordered = sorted(groups, key=iteration_key)
    # Warm the isolated cache with one batch before allowing concurrent readers.
    first = ordered[0]

    def collect(it, result):
        if sha(HERE / "pool.jsonl") != pool_sha256:
            raise RuntimeError("pool.jsonl changed during batch checks; rerun on stable inputs")
        f, w, report, run = result
        if set(f) - {t["task_id"] for t in groups[it]}:
            raise RuntimeError(f"Unexpected checker task IDs in {it}")
        fails.update(f)
        warnings.update(w)
        runs[it] = run
        (reports / f"{it}.md").write_text(report, encoding="utf-8")
        print(f"[{len(runs)}/{len(groups)}] {it}: {run['failing_tasks']} fail, {run['warning_tasks']} warn ({run['seconds']}s)", flush=True)

    collect(first, run_batch(mirror, first, len(groups[first])))
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = {executor.submit(run_batch, mirror, it, len(groups[it])): it for it in ordered[1:]}
        try:
            for future in as_completed(futures):
                collect(futures[future], future.result())
        except BaseException:
            # Cancel queued work; let already-running checker subprocesses finish
            # before the temporary tree is removed by the caller.
            for future in futures:
                future.cancel()
            raise
    return dict(sorted(fails.items())), dict(sorted(warnings.items())), {it: runs[it] for it in ordered}


def summarize_failures(tasks, fails, runs):
    by_id = {t["task_id"]: t for t in tasks}
    types, exact, task_types, retro = Counter(), Counter(), defaultdict(set), Counter()
    per_iteration = {it: {**run, "reason_counts": Counter(), "retroactive_known_rule_occurrences": 0} for it, run in runs.items()}
    details = {}
    for tid, reasons in fails.items():
        it = by_id[tid]["meta"]["iteration"]
        details[tid] = []
        for reason in reasons:
            kind, since = classify(reason)
            older = since is not None and iteration_key(it)[0] < since
            types[kind] += 1
            exact[reason] += 1
            task_types[kind].add(tid)
            retro[kind] += int(older)
            per_iteration[it]["reason_counts"][kind] += 1
            per_iteration[it]["retroactive_known_rule_occurrences"] += int(older)
            details[tid].append({"type": kind, "reason": reason, "rule_since_iteration": since,
                                 "predates_known_rule": older if since is not None else None})
    summary = {"checked_tasks": len(tasks), "failing_tasks": len(fails), "reason_occurrences": sum(types.values()),
               "by_reason_type": {k: {"occurrences": v, "tasks": len(task_types[k]), "predates_known_rule": retro[k]}
                                  for k, v in types.most_common()},
               "by_exact_reason": dict(exact.most_common()), "by_iteration": per_iteration}
    dump(OUT / "hard_fails.json", fails)
    dump(OUT / "hard_fail_details.json", details)
    dump(OUT / "hard_failure_summary.json", summary)
    md = ["# Current-rule hard failures", "", f"Checked **{len(tasks):,}** tasks in **{len(runs)}** iterations: **{len(fails):,}** failing tasks, **{sum(types.values()):,}** reason occurrences.", "",
          "These are current rules applied to surviving pool tasks. A failure is not proof that a task violated its original iteration's rules. The last column marks only rules whose introduction version is explicitly annotated in the current checker; other rule histories are unknown. Batch comparisons use the entire frozen current pool, not a historical pool reconstruction.", "",
          "| Reason type | Occurrences | Distinct tasks | Task predates known rule |", "|---|---:|---:|---:|"]
    md += [f"| {k} | {v['occurrences']} | {v['tasks']} | {v['predates_known_rule']} |" for k, v in summary["by_reason_type"].items()]
    md += ["", "## By iteration", "", "| Iteration | Tasks | Failing | Warning tasks | Reasons |", "|---|---:|---:|---:|---|"]
    for it, row in per_iteration.items():
        reasons = "; ".join(f"{k}: {v}" for k, v in sorted(row["reason_counts"].items())) or "—"
        md.append(f"| {it} | {row['tasks']} | {row['failing_tasks']} | {row['warning_tasks']} | {reasons} |")
    md += ["", "Exact messages and their counts are in `hard_failure_summary.json.by_exact_reason`; verbatim reasons per task are in `hard_fails.json`. Rule classification per occurrence is in `hard_fail_details.json`. Warning text and full per-batch context are retained separately."]
    (OUT / "hard_fails.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def shingle_sets(tasks):
    # Intern shingles as integers to bound memory without hash collisions.
    vocabulary, sets = {}, []
    for t in tasks:
        words = TOKEN.findall(t["prompt"].lower())
        grams = set()
        for i in range(len(words) - 4):
            gram = " ".join(words[i:i + 5])
            if gram not in vocabulary:
                vocabulary[gram] = len(vocabulary)
            grams.add(vocabulary[gram])
        sets.append(grams)
    return sets


def similarity_pairs(sets):
    """Exact Jaccard >= 1/2 join via length and prefix filtering.

    If J(A,B)>=1/2, both sets overlap in >=ceil(|set|/2) items. Thus their
    first |set|-ceil(|set|/2)+1 items in a common ordering must intersect.
    Index just these prefixes, rarest shingles first; verify exact intersections.
    Empty shingle sets have score zero (same convention as the checker).
    """
    frequency = Counter(g for s in sets for g in s)
    postings = defaultdict(list)
    candidates_checked = 0
    pairs = {}
    for i in sorted(range(len(sets)), key=lambda x: (len(sets[x]), x)):
        s = sets[i]
        if not s:
            continue
        ordered = sorted(s, key=lambda g: (frequency[g], g))
        prefix = ordered[:len(s) - (len(s) + 1) // 2 + 1]
        candidates = {j for g in prefix for j in postings[g] if 2 * len(sets[j]) >= len(s)}
        candidates_checked += len(candidates)
        for j in candidates:
            overlap = len(s & sets[j])
            union = len(s) + len(sets[j]) - overlap
            if 2 * overlap >= union:
                pairs[tuple(sorted((i, j)))] = {"jaccard": overlap / union, "intersection": overlap, "union": union,
                                               "match_types": ["shingle_jaccard"]}
        for g in prefix:
            postings[g].append(i)
    return pairs, candidates_checked


def audit_duplicates(tasks, fails, warnings):
    started = time.monotonic()
    sets = shingle_sets(tasks)
    pairs, candidates = similarity_pairs(sets)
    same_source = defaultdict(list)
    for i, t in enumerate(tasks):
        m = t["meta"]
        sources = tuple(sorted(set(m.get("source_ids") or [])))
        if sources:  # Empty/missing provenance must not generate spurious matches.
            same_source[(sources, m.get("video_type"), m.get("detail"))].append(i)
    for indices in same_source.values():
        for i, j in itertools.combinations(indices, 2):
            pair = (i, j)
            if pair not in pairs:
                overlap = len(sets[i] & sets[j])
                union = len(sets[i]) + len(sets[j]) - overlap
                pairs[pair] = {"jaccard": overlap / union if union else 0.0, "intersection": overlap, "union": union, "match_types": []}
            pairs[pair]["match_types"].append("same_sources_type_detail")
    parent = list(range(len(tasks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        parent[find(j)] = find(i)
    clusters = defaultdict(set)
    for i, j in pairs:
        clusters[find(i)].update((i, j))
    ordered = sorted(clusters.values(), key=lambda members: min(tasks[i]["task_id"] for i in members))
    cluster_ids = {i: f"dup-{n:04d}" for n, members in enumerate(ordered, 1) for i in members}
    with (OUT / "near_dups.jsonl").open("w", encoding="utf-8") as f:
        for (i, j), data in sorted(pairs.items(), key=lambda p: (tasks[p[0][0]]["task_id"], tasks[p[0][1]]["task_id"])):
            row = {"cluster_id": cluster_ids[i], "task_id_a": tasks[i]["task_id"], "task_id_b": tasks[j]["task_id"],
                   "iteration_a": tasks[i]["meta"]["iteration"], "iteration_b": tasks[j]["meta"]["iteration"], **data}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def quality(i):
        tid, it = tasks[i]["task_id"], tasks[i]["meta"]["iteration"]
        return (bool(fails.get(tid)), bool(warnings.get(tid)), -iteration_key(it)[0], len(fails.get(tid, [])), tid)

    with (OUT / "dedupe_proposal.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["cluster_id", "task_id", "iteration", "proposal", "keep_task_id", "hard_failure_count", "has_warnings", "direct_match_to_keep", "jaccard_to_keep", "rationale"])
        for members in ordered:
            keep = min(members, key=quality)
            for i in sorted(members, key=lambda i: tasks[i]["task_id"]):
                tid = tasks[i]["task_id"]
                edge = pairs.get(tuple(sorted((i, keep))))
                writer.writerow([cluster_ids[i], tid, tasks[i]["meta"]["iteration"], "keep" if i == keep else "review_duplicate",
                                 tasks[keep]["task_id"], len(fails.get(tid, [])), int(tid in warnings), int(edge is not None) if i != keep else "",
                                 edge["jaccard"] if edge else "", "Prefer no hard failures, then no warnings, then newest numeric iteration; review transitive/source-only links before removing."])
    result = {"pairs": len(pairs), "clusters": len(ordered), "cluster_tasks": len(cluster_ids),
              "proposed_redundant_tasks": len(cluster_ids) - len(ordered),
              "shingle_pairs": sum("shingle_jaccard" in d["match_types"] for d in pairs.values()),
              "same_source_pairs": sum("same_sources_type_detail" in d["match_types"] for d in pairs.values()),
              "source_only_pairs": sum(d["match_types"] == ["same_sources_type_detail"] for d in pairs.values()),
              "candidate_pairs_verified": candidates, "empty_shingle_tasks": sum(not s for s in sets),
              "seconds": round(time.monotonic() - started, 3), "method": "exact frequency-ordered prefix and length blocking; exact Jaccard >= 0.5"}
    dump(OUT / "dedupe_summary.json", result)
    return result


def distribution(counts, total):
    return {str(k): {"count": v, "share": v / total if total else 0.0} for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))}


def source_crawl(source):
    if source.startswith("motion-") and source.endswith(("-seq", "-clip")) or source in {
        name+"-seq" for name in ("decision-tree","nyt-graph","product-promo","openmotion-welcome","presenter-tech","first-story")
    }:
        return "crawl_v8"
    match = re.match(r"([a-h])\d+(?:[-_]|$)", source)
    if match:
        return f"crawl_v{ord(match[1]) - ord('a') + 1}"
    return "asset_packs" if source.startswith("s3p-") else "unknown"


def pool_stats(tasks):
    n, targets = len(tasks), read_targets()
    short = [t for t in tasks if t["meta"].get("long") is not True]
    long = [t for t in tasks if t["meta"].get("long") is True]
    dimensions, long_dimensions = {}, {}
    for key in ("stream", "video_type", "detail", "style_cue", "aspect", "target_style_family", "language", "licence_class", "shots"):
        counts = Counter(t["meta"].get(key, "missing") for t in short)
        long_dimensions[key] = distribution(Counter(t["meta"].get(key, "missing") for t in long), len(long))
        for value in targets.get(key, {}):
            counts.setdefault(value, 0)
        dimensions[key] = distribution(counts, len(short))
        for value, pct in targets.get(key, {}).items():
            row = dimensions[key][str(value)]
            row.update(target_share=pct / 100, delta_percentage_points=100 * row["share"] - pct)
    crawls, prefix, unique, task_crawl = Counter(), Counter(), defaultdict(set), Counter()
    for t in tasks:
        sources = t["meta"].get("source_ids") or []
        for source in sources:
            crawl = source_crawl(source)
            crawls[crawl] += 1
            unique[crawl].add(source)
            prefix[source.split("-", 1)[0]] += 1
        task_crawl.update({source_crawl(s) for s in sources} or {"missing"})
    bins, durations = Counter(), []
    mismatches = []
    for t in tasks:
        d = t["meta"].get("duration_s")
        if isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d):
            durations.append(d)
        b = duration_bucket(t["meta"])
        bins[b] += 1
        canvas = t.get("canvas") or {}
        fps, frames = canvas.get("fps"), canvas.get("durationInFrames")
        if not fps or frames is None or d != frames / fps:
            mismatches.append(t["task_id"])
    for b in (*BUCKETS, "out_of_range", "missing_or_invalid"):
        bins.setdefault(b, 0)
    s4 = [t for t in tasks if t["meta"].get("stream") == "S4"]
    covered = sum(bool(t["meta"].get("facts_source")) for t in s4)
    nc = sum(t["meta"].get("licence_class") == "nc" for t in tasks)
    stats = {"total_tasks": n, "iterations": len({t['meta']['iteration'] for t in tasks}), "dimensions": dimensions, "long_dimensions": long_dimensions, "long_tasks": len(long),
             "nc": {"count": nc, "share": nc / n, "definition": "meta.licence_class == nc; metadata audit, not independent licence verification"},
             "sources": {"by_crawl": {k: {"references": crawls[k], "unique_source_ids": len(unique[k]), "tasks": task_crawl[k], "task_share": task_crawl[k] / n} for k in sorted(set(crawls) | set(task_crawl))},
                         "by_source_id_prefix": dict(sorted(prefix.items())),
                         "prefix_mapping": {f"{letter}[0-9]": f"crawl_v{i}" for i, letter in enumerate("abcdefgh", 1)},
                         "note": "a..h map to crawl_v1..v8; OpenMotion template IDs also map to crawl_v8 per build_candidates.ROUNDS. s3p IDs identify asset packs spanning crawls; their crawl cannot be inferred from the prefix, so they are counted separately. References count each source occurrence; tasks count each crawl at most once per task; cross-crawl task shares can overlap."},
             "duration": {"bins": distribution(bins, n), "boundaries": "[3,8), [8,15], (15,30], [31,60], (60,120], (120,300]", "field": "meta.duration_s",
                          "mean_s": sum(durations) / len(durations) if durations else None,
                          "canvas_mismatch_task_ids": mismatches},
             "s4_facts_source": {"s4_tasks": len(s4), "with_facts_source": covered, "share": covered / len(s4) if s4 else None,
                                 "definition": "Non-empty meta.facts_source using checker truthiness; does not verify factual correctness."},
             "merge_pool_TARGET": targets,
             "target_note": "Targets are shares from merge_pool.py; delta is actual minus target in percentage points. No merge_pool TARGET exists for language, family, licence, crawl, or duration."}
    dump(OUT / "stats.json", stats)
    return stats


def write_readme(stats, hard, dup, provenance, warning_count):
    md = ["# Final prompt-pool audit", "", f"Completed {provenance['finished_utc']}. Audited **{stats['total_tasks']:,}** pool tasks across **{stats['iterations']}** iterations.", "",
          "Run from any directory:", "", "```sh", f"python3 {HERE / 'final_audit.py'} --jobs 2", "```", "",
          "Python standard library only. Existing audit outputs are overwritten on rerun. No pool, source task, iteration report, checker, or candidate-builder edits are made.", "",
          "## Outputs", "", "| File | Contents |", "|---|---|",
          "| hard_fails.json | Checker-compatible task_id → verbatim hard-failure reason list |",
          "| hard_fails.md | Reason-type totals and per-iteration failures, with retrospective-rule caveats |",
          "| hard_fail_details.json | Classified reasons and explicitly documented rule-introduction versions |",
          "| hard_failure_summary.json | Counts by reason type, exact message, and iteration |",
          "| warnings.json | Task_id → full checker warning text; names/notes are not warnings |",
          "| check_reports/*.md | Retained reports for each surviving iteration batch |",
          "| near_dups.jsonl | Unordered task pairs, exact Jaccard, intersection/union, trigger(s), cluster ID |",
          "| dedupe_proposal.tsv | One row per clustered task, proposed keeper and review candidates |",
          "| dedupe_summary.json | Pair/cluster counts and candidate-join timing |",
          "| stats.json | Counts/shares, quota deltas, licences/NC, crawls, durations and S4 coverage |",
          "| provenance.json | Input SHA-256 manifest, protected-file verification and timings |",
          "| status.json | Run state; use outputs only when state is complete |", "",
          "## Method and limits", "",
          "An unchanged copy of check_tasks.py runs per meta.iteration, using only surviving tasks as its batch, the full pool snapshot for comparisons, and copies of plan.jsonl/revise.jsonl for hints. Label rules, asset indexes and style variants are copied; the existing eval corpus is read through a symlink. Each subprocess uses the normal checker CLI without disabling rules. Its cache and intermediate reports live in an isolated tree under audit/final/tmp/; that tree is removed after the run. Original iteration reports are never overwritten.", "",
          "All protected files are hashed before and after. This is a snapshot of current-rule behavior, not a reconstruction of rules or pool membership at each iteration's original date. Full checker reports contain batch-level observations in addition to per-task warnings. Counts classify the checker's findings without judging potential false positives.", "",
          "Global matching uses lowercase [a-z0-9]+ tokens plus individual CJK characters (the checker's tokenizer), sets of consecutive five-token shingles, and exact Jaccard ≥ 0.5. Frequency-ordered prefix blocking plus length filtering is exhaustive at that threshold, not approximate MinHash. No source-credit text is removed. Empty shingle sets have score zero. A second trigger requires equal non-empty source-ID sets (order ignored), equal video_type, and equal detail. Shared subsets alone do not trigger it.", "",
          "Clusters are connected components over both triggers. Retention ranking prefers no hard failures, then no per-task warnings, then the newest numeric iteration, then fewer hard reasons and lexical task ID for ties. The TSV is a review proposal: source reuse does not prove duplicate content, and transitive members need not directly match the keeper. direct_match_to_keep and jaccard_to_keep expose this distinction. No tasks are removed.", "",
          "Quota shares use the short-task denominator. Long tasks have their own dimension counts and shares. Duration bins cover 3–300 seconds. OpenMotion template IDs identify crawl_v8.", "",
          "## Results", "", f"- Hard failures: {hard['failing_tasks']:,} tasks / {hard['reason_occurrences']:,} reasons. Tasks with warnings: {warning_count:,}.",
          f"- Near duplicates/source reuse: {dup['clusters']:,} clusters, {dup['pairs']:,} pairs, {dup['cluster_tasks']:,} tasks; {dup['shingle_pairs']:,} threshold pairs, {dup['source_only_pairs']:,} additional source-only pairs.",
          f"- NC: {stats['nc']['count']:,} ({stats['nc']['share']:.2%}). S4 facts_source: {stats['s4_facts_source']['with_facts_source']:,}/{stats['s4_facts_source']['s4_tasks']:,} ({stats['s4_facts_source']['share']:.2%}).", "",
          "| Dimension | Value | Count | Share | Target | Delta (pp) |", "|---|---|---:|---:|---:|---:|"]
    for key in ("stream", "video_type", "detail", "style_cue", "aspect"):
        for value, row in stats["dimensions"][key].items():
            target = f"{row['target_share']:.2%}" if "target_share" in row else "—"
            delta = f"{row['delta_percentage_points']:+.2f}" if "target_share" in row else "—"
            md.append(f"| {key} | {value} | {row['count']} | {row['share']:.2%} | {target} | {delta} |")
    md += ["", "## Long tasks", "", f"{stats['long_tasks']} tasks"]
    for key, rows in stats["long_dimensions"].items():
        md.append(f"- {key}: " + ", ".join(f"{k} {v['count']}" for k,v in rows.items()))
    (OUT / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, help="concurrent checker subprocesses (default 2)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    # A lock prevents two audits from overwriting each other's output files.
    lock = OUT / ".running"
    with lock.open("x", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    tmp = OUT / "tmp"
    try:
        dump(OUT / "status.json", {"state": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
        before = protected_manifest()
        pool_bytes = (HERE / "pool.jsonl").read_bytes()
        if hashlib.sha256(pool_bytes).hexdigest() != before["pool.jsonl"]:
            raise RuntimeError("Pool changed while taking snapshot")
        tasks = [json.loads(line) for line in pool_bytes.splitlines() if line.strip()]
        if not tasks or len({t["task_id"] for t in tasks}) != len(tasks):
            raise ValueError("Expected non-empty pool with unique task IDs")
        groups = defaultdict(list)
        for t in tasks:
            it = t["meta"]["iteration"]
            if Path(it).name != it or it in (".", ".."):
                raise ValueError(f"Unsafe iteration name: {it!r}")
            groups[it].append(t)
        print(f"Auditing {len(tasks)} tasks / {len(groups)} iterations", flush=True)
        stats = pool_stats(tasks)
        tmp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="run-", dir=tmp) as directory:
            mirror = prepare_checker(Path(directory), pool_bytes, groups)
            fails, warnings, runs = audit_checks(mirror, groups, args.jobs)
        tmp.rmdir()
        hard = summarize_failures(tasks, fails, runs)
        dump(OUT / "warnings.json", warnings)
        dup = audit_duplicates(tasks, fails, warnings)
        after = protected_manifest()
        changes = [p for p in sorted(set(before) | set(after)) if before.get(p) != after.get(p)]
        provenance = {"finished_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
                      "script_sha256": sha(Path(__file__)), "protected_input_sha256": before,
                      "protected_files_unchanged": not changes, "changed_paths": changes,
                      "jobs": args.jobs, "seconds": round(time.monotonic() - started, 3),
                      "temporary_tree_removed": not tmp.exists()}
        dump(OUT / "provenance.json", provenance)
        if changes:
            raise RuntimeError(f"Inputs changed during audit; rerun on stable inputs: {changes}")
        write_readme(stats, hard, dup, provenance, len(warnings))
        dump(OUT / "status.json", {"state": "complete", "finished_utc": provenance["finished_utc"],
                                   "pool_sha256": before["pool.jsonl"], "tasks": len(tasks)})
        print(json.dumps({"tasks": len(tasks), "hard_failing_tasks": len(fails), "hard_reason_counts": hard["by_reason_type"],
                          "near_duplicates": dup, "seconds": provenance["seconds"]}, indent=2), flush=True)
    except BaseException as exc:
        dump(OUT / "status.json", {"state": "failed", "error": f"{type(exc).__name__}: {exc}",
                                   "note": "Outputs may be partial or from a previous run; rerun before using them."})
        raise
    finally:
        if tmp.exists() and not any(tmp.iterdir()):
            tmp.rmdir()
        lock.unlink()


if __name__ == "__main__":
    main()
