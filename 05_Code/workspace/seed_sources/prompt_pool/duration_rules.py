"""Duration and long-form rules shared by the planner and checker."""
from decimal import Decimal, ROUND_HALF_UP
import math
import re


BUCKETS = ("3-8s", "8-15s", "15-30s", "31-60s", "61-120s", "121-300s")
LONG_DETAIL_CAP = {"one_line": 45, "short_brief": 75, "structured_brief": 150, "full_spec": 300}


def normal_video_frames(seconds):
    """Round recorded seconds to the nearest 30 fps frame, half up."""
    return int((Decimal(str(seconds)) * 30).to_integral_value(rounding=ROUND_HALF_UP))


def full_spec_limits(duration):
    if duration <= 60:
        return 300, 1000
    if duration <= 120:
        return 380, 1200
    return 450, 1600


def min_timed_blocks(duration):
    return min(14, max(5, math.ceil(duration / 20)))


# Keep wrapped prose together. List markers start a new item even without
# punctuation. A period inside a decimal, clock label or URL is not a boundary.
ITEM_START = re.compile(r"^[ \t]*(?:[-*+•▪]|\d+[.)、])[ \t]+", re.M)
SENTENCE_END = re.compile(r"""[。！？]+|[.!?]+(?=["'”’)]*(?:\s|$))""")


def sentences_or_items(text):
    text = ITEM_START.sub("\n\n", text)
    for unit in re.split(r"\n\s*\n", text):
        for piece in SENTENCE_END.split(unit):
            if re.search(r"\w", piece):
                yield piece.strip()


def duration_bucket(meta):
    d = meta.get("duration_s")
    if not isinstance(d, (int, float)) or isinstance(d, bool):
        return "missing_or_invalid"
    if not 3 <= d <= 300 or (d > 30) != (meta.get("long") is True) or 30 < d < 31:
        return "out_of_range"
    if d < 8:  # Keep the checker's historical bucket for exactly eight seconds.
        return BUCKETS[0]
    for upper, bucket in zip((15, 30, 60, 120, 300), BUCKETS[1:]):
        if d <= upper:
            return bucket
