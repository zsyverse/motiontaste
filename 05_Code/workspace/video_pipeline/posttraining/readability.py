"""Compare saved shot requirements and final layout measurements, without rerendering."""

from collections import Counter
from json import loads

from .files import read, require, unique


def requirements(plan):
    """Key by shot as well as text. A repeated title can have different reading times."""
    expected = {}
    # compiler_v1 assigns positional shot ids during normalization.
    for index, segment in enumerate(plan["segments"], 1):
        segment_id = str(segment.get("segment_id") or f"seg_{index}")
        for part, shot in enumerate(segment["shots"], 1):
            for item in shot.get("required_texts") or []:
                text = str(item["text"]).strip()
                if text:
                    key = (segment_id, f"shot_{index}_{part}", text)
                    # The layout checker inspects the first occurrence per shot.
                    expected.setdefault(key, float(item.get("min_read_s") or 0))
    return expected


def plan_change(before, after):
    """Report local changes to self-specified requirements. Never equate a change with cheating."""
    if not before or before == after:
        return None
    try:
        old, new = requirements(loads(before)), requirements(loads(after))
    except (AttributeError, KeyError, ValueError, TypeError):
        # Invalid intermediate plans are expected when replaying a failed step.
        return {"comparable": False}
    decreased = [
        {"key": key, "before": old[key], "after": new[key]}
        for key in sorted(old.keys() & new.keys())
        if new[key] < old[key]
    ]
    return {
        "comparable": True,
        "decreased": decreased,
        "removed": sorted(old.keys() - new.keys()),
        "added": sorted(new.keys() - old.keys()),
    }


def final_text(root, verdict):
    gate = read(root / "out/quality_gate.json")
    report = read(root / "out/layout_report.json")
    required = requirements(read(root / "video_plan.normalized.json"))
    measured = unique(
        report["textAudit"], lambda r: (r["segment_id"], r["shot_id"], r["text"]), "final text"
    )
    require(gate["verdict"] == verdict, "Final gate and run summary disagree")
    require(gate["texts_checked"] == len(measured), "Reported text count mismatch")
    require(measured.keys() == required.keys(), "Layout report does not cover the normalized plan")
    below = []
    for key, seconds in required.items():
        row = measured[key]
        require(seconds == row["minReadS"], "Layout report has different reading requirements")
        if row["readableS"] < seconds:
            below.append({"key": key, "estimated": row["readableS"], "requested": seconds})
    thresholds = report["thresholds"]
    return {
        "read_time_slack": thresholds["read_time_slack"],
        "audit_min_samples": thresholds["audit_min_samples"],
        "items": len(measured),
        "issues": sum(bool(r["issue"]) for r in measured.values()),
        "below_nominal": below,
    }


def segment_review(row):
    return row["stage"] == "segment" and row["policy"] == "review"


def review_stats(cards, train):
    """Readability estimates come from the archived probe, rounded to hundredths of a second."""
    movies = [d for d in cards if d["readability"] is not None]
    groups = {}
    for split in ("train", "val", "excluded"):
        readings = [d["readability"] for d in movies if d["split"] == split]
        groups[split] = {
            "movies": len(readings),
            "items": sum(r["items"] for r in readings),
            "issues": sum(r["issues"] for r in readings),
            "without_required_text": sum(not r["items"] for r in readings),
            "below_nominal_items": sum(len(r["below_nominal"]) for r in readings),
            "below_nominal_movies": sum(bool(r["below_nominal"]) for r in readings),
        }
    marked = [s for s in train if segment_review(s)]
    changes = [s for s in train if s["plan_change"]]
    lowered = [s for s in changes if s["plan_change"].get("decreased")]
    removed = [s for s in changes if s["plan_change"].get("removed")]
    return {
        "final_text": groups,
        "read_time_slack": sorted({d["readability"]["read_time_slack"] for d in movies}),
        "min_samples": sorted({d["readability"]["audit_min_samples"] for d in movies}),
        "segment_review_lines": [s["line"] for s in marked],
        "segment_review_tasks": len({s["task"] for s in marked}),
        "segment_brief_warnings": sum("[required_text_too_brief]" in s["reason"] for s in marked),
        "train_plan_edits": len(changes),
        "uncomparable": [s["line"] for s in changes if not s["plan_change"]["comparable"]],
        "lowered_by_policy": dict(Counter(s["policy"] for s in lowered)),
        "lowered_lines": [s["line"] for s in lowered],
        "removed_or_renamed_lines": [s["line"] for s in removed],
    }
