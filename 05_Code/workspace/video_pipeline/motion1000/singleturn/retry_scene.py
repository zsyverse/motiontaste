"""One new isolated teacher request for an unsuccessful scene. No previous code in the input."""

import argparse
import re
from collections import Counter
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, rows, sha
from .direct_pack import verified
from .fill_gaps import queue

ADVICE = {
    "arrows": "Use Remotion interpolate(progress, [0,1], [start, end]) for every position. Avoid custom lerp functions. Check that each arrowhead or pointer lands on its intended target at the end. Keep those coordinates inside the viewBox.",
    "timing": "Begin important labels early. Keep them at full opacity for the requested reading time. "
    "Stagger the graphics instead of hiding the words or changing their copy. Use small offsets.",
    "layout": "Allocate separate fixed bounding boxes with room for the longest string in each row. "
    "Account for all parent transforms. Keep clamped movement for captions and use generous gutters.",
    "types": "Use small typed helper functions. Prefer explicit numeric object fields over mixed tuples. "
    "Use only valid SVG attributes. No custom path libraries or unsupported imports.",
    "size": "Write economical TSX with small variables, reusable functions, and mapped arrays of objects. "
    "Use real JSON escaping for the single tool call. Keep all code within the files.",
    "motion": "Make the main subject visible in frame zero. Use distinct, meaningful motion on the main "
    "elements across the full duration, and retain a clear final frame.",
    "copy": "Write each required phrase as one exact text element in the language of the brief. "
    "Allow its full width and keep it readable against a contrasting background.",
}


def emphasis(focus):
    require(focus in ADVICE, "Unrecognised constraint")
    return (
        " All required_texts must be fully legible, spelled exactly, and large enough to read. "
        "Use one SVG text node for each phrase. Show each label for at least min_read_s, ideally longer, "
        "without violating the client's timing. Avoid overlaps. Keep any fade short. Use explicit types. "
        + ADVICE[focus]
    )


def focus(info):
    if not info:
        return "size"
    d = str(info.get("detail") or "")
    if re.search(r"too_brief|too_short", d):
        return "timing"
    if re.search(r"text_overlap|bounds|too_small|cropped", d):
        return "layout"
    if re.search(r"error TS|syntax|TypeError", d):
        return "types"
    if re.search(r"required_text|quoted_copy|faint", d):
        return "copy"
    return "motion"


def build(root, parts, name):
    submitted = list(rows(root / "queues/fill-scene.jsonl"))
    selected = set()
    requests = []
    for part in parts:
        meta = read(root / "metadata" / (part + ".json"))
        scores = read(root / "results" / part / "summary.json")
        require(
            meta["queue"] == "fill-scene"
            and scores["source"] == meta["sha256"] == sha(root / "attempts" / (part + ".json")),
            "Different parent",
        )
        valid = {x["source"] for x in verified(root, part)}
        status = {x["task"]: x for x in scores["scores"]}
        require(valid == {tid for tid, r in status.items() if r["accepted"]}, "Invalid accept mask")
        for before, row in zip(
            meta["records"], submitted[meta["first"] - 1 : meta["last"]], strict=True
        ):
            tid = row["task"]["task_id"]
            require(
                before["task"] == tid and before["id"] == row["uid"] and tid not in selected,
                "Wrong task or repeated range",
            )
            selected.add(tid)
            if tid not in valid:
                requests.append(
                    {
                        **row,
                        "uid": "readable-" + tid,
                        "style": "readable",
                        "focus": focus(status.get(tid)),
                    }
                )
    print(Counter(x["focus"] for x in requests))
    queue(root, name, requests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("parts", nargs="+")
    args = p.parse_args()
    build(args.root, args.parts, args.name)
