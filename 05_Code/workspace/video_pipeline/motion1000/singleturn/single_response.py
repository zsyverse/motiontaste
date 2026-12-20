"""Shared, dependency-free validation of the student output used for a second question."""

import hashlib
import json
import re


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


PLAN_CALL = re.compile(
    r"<tool_call>\s*<function=write>\s*<parameter=items>\s*(.*?)\s*</parameter>\s*</function>\s*</tool_call>\s*$",
    re.DOTALL,
)


def content_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def plan_from(record):
    """Never create, repair or substitute a plan after an invalid model reply."""
    if not record["thinking"] or not record["stopped"]:
        return None
    action = record["action"]
    match = PLAN_CALL.search(action)
    if not match or action.count("<tool_call>") != 1:
        return None
    try:
        objects = json.loads(match[1])
        if (
            not isinstance(objects, list)
            or len(objects) != 1
            or objects[0]["path"] != "video_plan.json"
        ):
            return None
        plan = objects[0]["content"]
        if not isinstance(plan, str) or not isinstance(json.loads(plan), dict):
            return None
        if any(x in plan for x in ("<|im_start|>", "<|im_end|>", "<|image_pad|>", "<tool_response>")):
            return None
        return plan
    except (KeyError, ValueError, TypeError, RecursionError):
        return None
