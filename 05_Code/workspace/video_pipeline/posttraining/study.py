"""Reproduce the observational study from saved decisions, logs and adapters."""

from collections import Counter
from statistics import median

from harness.results import FAILURES, POSITIVE

from .audit import packed_rows
from .curriculum import inventory, recovery
from .files import (
    ARCHIVE,
    BASELINE,
    REPORTS,
    RUN,
    SHORT,
    read,
    records,
    require,
    save_json,
    sha,
)
from .historical import check_archive
from .policy import GROUPS, totals
from .rollouts import paired
from .selection import verify_manifest
from .validation import validation


def distribution(rows, *, label="verdict"):
    return {k: totals([r for r in rows if r[label] == k]) for k in sorted({r[label] for r in rows})}


def screen(rows):
    """Compare row selection and whole-trajectory deletion on identical original rows."""
    failures = [x for x in rows if x["verdict"] in FAILURES]
    affected = {x["task"] for x in failures}
    policies = {
        "historical": rows,
        "drop_tasks": [r for r in rows if r["task"] not in affected],
        "drop_failed": [r for r in rows if r["verdict"] not in FAILURES],
        "drop_warnings_too": [r for r in rows if r["verdict"] in POSITIVE],
        "isolated": [r for r in rows if r["policy"] in ("core", "long")],
        "core": [r for r in rows if r["policy"] == "core"],
    }
    stats = {}
    for k, part in policies.items():
        stats[k] = dict(**totals(part), direct_recoveries=sum(recovery(r) for r in part))
    affected_rows = [r for r in rows if r["task"] in affected]
    type_errors = sum(r["verdict"] == "failed" and "error TS" in r["reason"] for r in rows)
    return dict(
        policies=stats,
        affected=totals(affected_rows),
        failures=totals(failures),
        ts_diagnostic=type_errors,
        by_verdict=distribution(rows),
        by_role=distribution(rows, label="stage"),
        role_policy={
            role: {k: sum(x["stage"] == role and x["policy"] == k for x in rows) for k in GROUPS}
            for role in sorted({r["stage"] for r in rows})
        },
    )


def check_illustration(cards):
    """Track each panel to a saved preview. The before/after panels share a frame number."""
    doc = next(d for d in cards if d["task"] == "pp-v16-0131v")
    first, second, finish = doc["steps"]
    require(
        doc["split"] == "train"
        and first["verdict"] == "reject"
        and recovery(second)
        and finish["verdict"] == "finish"
        and "frame 48 [text_overlap]" in first["reason"],
        "Illustrated repair no longer matches the audit",
    )
    panels = {}
    for label, item, frame in (("before", first, 48), ("after", second, 48), ("later", second, 112)):
        (image,) = [p for p in item["previews"] if p.endswith(f"frame_{frame:05d}.jpeg")]
        path = SHORT / "videos" / doc["task"] / "trace" / image
        panels[label] = dict(
            file=str(path.relative_to(SHORT)),
            frame=frame,
            line=item["line"],
            step=item["step"],
            sha256=sha(path),
        )
    return panels


def batch_details(cards):
    n = [d["duration"] for d in cards]
    tasks = list(records(SHORT / "tasks_200.jsonl"))
    modes = Counter(t["mode"] for t in tasks)
    old = Counter()
    for t in tasks:
        run = read(ARCHIVE / "videos" / t["task_id"] / "run_summary.json")
        old[(run["model"], run["settings"]["reasoning_effort"])] += 1
    require(old == Counter({("deepseek-flash", "low"): len(tasks)}), "Archive teacher changed")
    return dict(
        modes=dict(modes),
        duration=dict(min=min(n), median=median(n), max=max(n)),
        train_steps=sum(len(d["steps"]) for d in cards if d["split"] == "train"),
        tools=sum(len(s["kind"].split("+")) for d in cards for s in d["steps"]),
        validation_steps=sum(len(d["steps"]) for d in cards if d["split"] == "val"),
        retries=sum(d["format_errors"] for d in cards),
    )


def analysis():
    catalog = verify_manifest()
    summary = read(REPORTS / "summary.json")
    docs = read(REPORTS / "inspection.json")
    course = inventory()
    require(read(REPORTS / "curriculum.json") == course, "Stage inventory is stale")
    archive, previous = check_archive()
    current = {(x["task"], x["step"]): x["verdict"] for d in docs for x in d["steps"]}
    scores = validation({"archive": previous, "short": current})
    rollouts = paired()
    screening = screen(packed_rows(docs, "train"))
    require(screening["policies"]["core"]["rows"] == course["views"]["agent"]["rows"], "Policy drift")
    for name, root, outcomes in (("archive", BASELINE, previous), ("short", RUN, current)):
        for part in ("train", "val"):
            counts = Counter(
                outcomes[(r["task"], r["step"])] for r in records(root / f"data/agent_{part}.jsonl")
            )
            expected = (archive if name == "archive" else summary)[part]["outcomes"]
            require(dict(counts) == expected, f"{name} {part}: evaluation join inconsistency")
    for filename, result in (
        ("archive", archive),
        ("validation", scores),
        ("rollouts", rollouts),
        ("screening", screening),
    ):
        save_json(REPORTS / f"{filename}.json", result)
    report = dict(
        teacher=batch_details(docs),
        panels=check_illustration(docs),
        experiment_inputs={
            f: sha(REPORTS / f)
            for f in (
                "audit_files.json",
                "curriculum.json",
                "archive.json",
                "validation.json",
                "rollouts.json",
                "screening.json",
            )
        },
        benchmark_exposure=len(catalog["evaluation"]["recorded_exposure"]),
    )
    save_json(REPORTS / "study.json", report)
    print(
        "Verified both LoRAs,",
        len(scores["common_tasks"]),
        "paired validation tasks,",
        sum(len(a["tasks"]) for a in rollouts["models"].values()),
        "student rollouts",
    )


if __name__ == "__main__":
    analysis()
