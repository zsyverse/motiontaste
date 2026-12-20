"""Read archived evidence, validate it end to end, then publish review metadata."""

import csv
import io
from collections import Counter

from .catalog import canonical, task_map
from .exposure import inspect_catalog
from .files import (
    REPORTS,
    RUN,
    SHORT,
    IntegrityError,
    read,
    require,
    save,
    save_json,
    sha,
)
from .media import audit_media
from .packing import Pack, verify_supervision
from .policy import GROUPS, LONG_THOUGHT, totals
from .readability import review_stats, segment_review
from .traces import audit_task

AUDIT_FILES = (
    "inspection.json",
    "catalog.json",
    "mask.json",
    "media_check.json",
    "summary.json",
    "train_mask.csv",
    "review_queue.csv",
    "segment_review.csv",
    "evaluation_reservations.csv",
)


def sources(tasks, ids):
    return {src for tid in ids for src in tasks[tid]["meta"]["source_ids"]}


def partitions(tasks, catalog):
    evaluation = task_map(SHORT / "eval_tasks.jsonl")
    holdout = set(read(RUN / "holdout.json"))
    require(len(tasks) == 200 and len(holdout) == 20 and holdout < tasks.keys(), "Incomplete Motion200")
    require(len(evaluation) == 4 and not tasks.keys() & evaluation.keys(), "Evaluation task conflict")
    require(
        len({canonical(t["prompt"]) for t in (*tasks.values(), *evaluation.values())})
        == len(tasks) + len(evaluation),
        "Repeated Motion200 prompt",
    )
    require(not sources(tasks, tasks) & sources(evaluation, evaluation), "Evaluation source reused")
    require(
        not catalog["source_conflicts"]
        and not catalog["repeated_across_splits"]
        and not catalog["derived_views"]["discrepancies"],
        "Check global splits before selecting training rows",
    )
    pack = Pack.load(holdout)
    shared = sources(tasks, holdout) & sources(tasks, pack.split["train"])
    return pack, holdout, shared, set(catalog["batch"]["shared_assets"])


def packed_rows(cards, split):
    return sorted(
        (s for d in cards if d["split"] == split for s in d["steps"] if s["line"]),
        key=lambda row: row["line"],
    )


def summarize(cards, pack, checks, shared, assets, media, settings):
    train, val = (packed_rows(cards, mode) for mode in ("train", "val"))
    require(checks["rows"] == len(pack.rows) == len(train) + len(val), "Unaccounted supervision")
    represented = {(c["task"], 0) for c in cards if c["split"] == "excluded"}
    represented.update((s["task"], s["step"]) for c in cards for s in c["steps"] if s["original_skip"])
    require(represented == pack.skipped.keys(), "Unaccounted skip")
    for name, rows in (("train", train), ("val", val)):
        require([s["line"] for s in rows] == list(range(1, len(rows) + 1)), f"{name}: line drift")
        verify_supervision(name, rows)
    checks.update(
        stored_images=pack.image_count,
        mp4=sum(m["state"] == "decoded" for m in media.values()),
        decoded_frames=sum(m["frames"] for m in media.values()),
        distinct_mp4=len({m["sha256"] for m in media.values() if m.get("sha256")}),
    )
    groups = {k: [x for x in train if x["policy"] == k] for k in GROUPS}
    candidates = [x for x in train if x["policy"] in ("core", "long")]
    require(sum(map(len, groups.values())) == len(train), "Training policy is not exhaustive")
    require(not {x["task"] for x in candidates} & assets, "Shared asset not isolated")
    require(
        not any(c["shared"] for c in cards if c["task"] in {x["task"] for x in candidates}),
        "Shared source not isolated",
    )
    metadata = dict(
        checks=dict(checks),
        shared_source=sorted(shared),
        shared_assets=sorted(assets),
        source_sha256={p: pack.metadata["agent_" + p]["sha256"] for p in ("train", "val")},
        train=totals(train),
        val=totals(val),
        policy={k: totals(rows) for k, rows in groups.items()},
        train_candidates=totals(candidates),
        long_threshold=LONG_THOUGHT,
        long_raw=totals([x for x in train if x["thought"] > LONG_THOUGHT]),
        original_outcomes=dict(Counter(c["status"] for c in cards)),
        skipped=dict(
            Counter(
                reason
                for (task, n), reason in pack.skipped.items()
                if n and task in pack.split["train"]
            )
        ),
        train_verdicts=dict(Counter(x["verdict"] for x in train)),
        val_verdicts=dict(Counter(x["verdict"] for x in val)),
        next_after_fail=dict(Counter(x["kind"] for x in train if x["previous"] == "failed")),
        prev_for_edit=dict(Counter(x["previous"] or "start" for x in train if x["kind"] == "edit")),
        original_settings=settings,
    )
    mask = dict(
        train_sha256=metadata["source_sha256"]["train"],
        val_sha256=metadata["source_sha256"]["val"],
        line_base=1,
        groups={k: [x["line"] for x in rows] for k, rows in groups.items()},
    )
    return metadata, mask


def reserved_tasks(catalog):
    uses = catalog["evaluation"]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["task", "logged_runs", "in_historical_manifest", "paired_diagnostic", "pending_review"]
    )
    for tid in uses["reserve_from_final_test"]:
        writer.writerow(
            [
                tid,
                len(uses["recorded_exposure"].get(tid, [])),
                tid in uses["historical_manifest"],
                tid in uses["paired_tasks"],
                tid in catalog["benchmark_disputed"],
            ]
        )
    return "\ufeff" + buf.getvalue()


def csv_index(rows):
    columns = (
        "line task step source_split stage kind previous verdict policy thought target_tokens "
        "cot_labels length history call feedback_visible reason"
    ).split()
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        value = row["reason"]
        writer.writerow(
            dict(row, reason="'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value)
        )
    return "\ufeff" + out.getvalue()


def audit(*, full_decode=False):
    catalog = inspect_catalog()
    tasks = task_map(SHORT / "tasks_200.jsonl")
    pack, holdout, shared, assets = partitions(tasks, catalog)
    media = audit_media(tasks, full_decode=full_decode)
    cards = []
    checks = Counter()
    settings = None
    for tid, task in tasks.items():
        try:
            card, cfg = audit_task(task, pack, media[tid], holdout, shared, assets, checks)
        except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
            raise IntegrityError(f"{tid}: {exc}") from exc
        require(settings is None or settings == cfg, f"{tid}: mixed generation settings")
        settings = cfg
        cards.append(card)
    summary, mask = summarize(cards, pack, checks, shared, assets, media, settings)
    train = packed_rows(cards, "train")
    summary["review"] = review_stats(cards, train)
    queue = [x for x in train if x["policy"] in ("review", "long", "source", "asset")]
    for name, value in (
        ("catalog", catalog),
        ("media_check", media),
        ("summary", summary),
        ("inspection", cards),
        ("mask", mask),
    ):
        save_json(REPORTS / f"{name}.json", value)
    save(REPORTS / "train_mask.csv", csv_index(train))
    save(REPORTS / "review_queue.csv", csv_index(queue))
    save(REPORTS / "segment_review.csv", csv_index([s for s in train if segment_review(s)]))
    save(REPORTS / "evaluation_reservations.csv", reserved_tasks(catalog))
    save_json(REPORTS / "audit_files.json", {k: sha(REPORTS / k) for k in AUDIT_FILES})
    print("Validated", checks["workspaces"], "workspaces and", checks["rows"], "rows")
    print("Train groups", {k: v["rows"] for k, v in summary["policy"].items()})
    return summary


if __name__ == "__main__":
    audit()
