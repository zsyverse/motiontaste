"""Interpret the tool result separately from the final movie verdict."""

from .feedback import outcome
from .protocol import view_args

FAILURES = ("error", "failed", "reject")
POSITIVE = ("partial", "accept", "finish")
FEEDBACK = {
    "error": "error:",
    "failed": "FAILED:",
    "reject": "verdict: REJECT",
    "review": "verdict: REVIEW",
}


def verdict(op):
    text = op.get("result", "")
    if text.startswith("error:"):
        return "error"
    if op["tool"] == "finish" and not text:
        return "finish"
    if op["tool"] == "view":
        args = view_args(op["args"])
        origin = op.get("view", {}).get("origin")
        images = op.get("images", [])
        if "frame" in args:
            if (
                origin in ("audit", "render", "cache")
                and len(images) == 1
                and text.startswith(f"Viewed frame {args['frame']} (")
            ):
                return "view"
        elif origin == "source" and not images and text.startswith(f"Viewed source {args['path']} ("):
            return "view"
        raise ValueError("Missing or inconsistent view result")
    if op["tool"] not in ("write", "edit") or not text.startswith("Saved "):
        raise ValueError("Unrecognized action result")
    # The first line confirms the disk write. The next line is the actual check.
    check = outcome(text)
    if check.startswith("FAILED:"):
        return "failed"
    if check == "OK" or check.startswith("OK:") and "\nMissing files:" in check[:300]:
        return "partial"
    for label in ("accept", "review", "reject"):
        if check.splitlines()[:1] == ["verdict: " + label.upper()]:
            return label
    raise ValueError(f"Unknown check after write: {check[:80]}")


def decision_verdict(ops):
    if not ops:
        raise ValueError("Missing tool action")
    labels = [verdict(op) for op in ops]
    if "finish" in labels and len(labels) != 1:
        raise ValueError("Submission must run alone")
    if len(ops) > 1 and any(op["tool"] == "view" for op in ops):
        raise ValueError("View must run alone")
    return next((v for v in (*FAILURES, "review") if v in labels), labels[-1])


def diagnostic(op):
    kind = verdict(op)
    if kind not in FEEDBACK:
        return ""
    lines = [s.strip() for s in op["result"].splitlines() if s.strip()]
    if kind == "error":
        return lines[0][:260]
    issue = next((s for s in lines if "[must fix]" in s or "[review]" in s or "error TS" in s), None)
    return (issue or (lines + ["", "", ""])[2])[:290]


def omit_reason(ops):
    """Keep historical context intact, suppress unsafe targets in new exports."""
    if any(op.get("loop") or str(op.get("result", "")).startswith("error:") for op in ops):
        return "tool_error"
    if not ops:
        return "missing_action"
    if any(op["tool"] in ("write", "edit", "view") for op in ops):
        try:
            label = decision_verdict(ops)
        except ValueError:
            return "unverified_check"
        if label in (*FAILURES, "review"):
            return label
    return None
