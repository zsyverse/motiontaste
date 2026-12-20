"""Index usable evidence for each stage, without starting a training job."""

from .files import REPORTS, read, require, save_json
from .policy import totals
from .selection import checked_rows


def standalone(entry):
    """Only an initial, unretried call has no prior action or correction to depend on."""
    return (
        entry["policy"] == "core"
        and entry["step"] == entry["call"] == 1
        and entry["history"] == 0
        and entry["previous"] is None
        and entry["stage"] in ("plan_only", "plan_with_code")
    )


def recovery(entry):
    return (
        entry["policy"] == "core"
        and entry["previous"] in ("failed", "reject")
        and entry["feedback_visible"]
        and entry["verdict"] == "accept"
    )


VIEWS = {
    "single-turn": standalone,
    "agent": lambda x: x["policy"] == "core",
    "teacher-repair": recovery,
}


def stage_rows(name):
    """Yield exact original targets. Teacher repair is diagnostic, never student data."""
    if name not in VIEWS:
        raise ValueError(f"Unknown view {name}. Available: {', '.join(VIEWS)}")
    for entry, row in checked_rows():
        if VIEWS[name](entry):
            yield row


def inventory():
    entries = [entry for entry, _ in checked_rows()]
    docs = read(REPORTS / "inspection.json")
    summary = read(REPORTS / "summary.json")
    views = {}
    for name, predicate in VIEWS.items():
        group = [x for x in entries if predicate(x)]
        views[name] = dict(**totals(group), lines=[x["line"] for x in group])
    followups = [x for x in entries if x["policy"] == "core" and x["previous"] in ("failed", "reject")]
    require(all(x["feedback_visible"] for x in followups), "Missing previous diagnostic")
    full = [
        d["task"]
        for d in docs
        if d["split"] == "train" and d["steps"] and all(s["policy"] == "core" for s in d["steps"])
    ]
    before_assets = [x for x in entries if x["policy"] in {"core", "asset"}]
    return {
        "train_sha256": summary["source_sha256"]["train"],
        "line_base": 1,
        "views": views,
        "all_steps_retained": full,
        "after_failure_or_rejection": totals(followups),
        "before_asset_isolation": totals(before_assets),
        "stages": [
            {"stage": "cleaning", "state": "human_review_pending"},
            {"stage": "single-turn", "state": "initial_calls_only", "view": "single-turn"},
            {"stage": "agent", "state": "candidates", "view": "agent"},
            {
                "stage": "correction",
                "state": "needs_student_training_states",
                "diagnostic": "teacher-repair",
            },
            {"stage": "rl", "state": "needs_verified_student_delivery_and_reward_calibration"},
        ],
    }


def main():
    report = inventory()
    save_json(REPORTS / "curriculum.json", report)
    for name, view in report["views"].items():
        print(name, view["rows"], "rows,", view["tasks"], "tasks,", view["target_tokens"], "labels")


if __name__ == "__main__":
    main()
