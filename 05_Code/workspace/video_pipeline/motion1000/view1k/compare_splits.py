"""Inspect train/validation neighbours offline, without changing membership or masks."""

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from posttraining.files import require

from .inspect_set import load_view
from .pack import read


def grams(text, width):
    require(text, "Empty representation")
    return {text[i : i + width] for i in range(max(1, len(text) - width + 1))}


def jaccard(a, b):
    common = len(a & b)
    return common / (len(a) + len(b) - common)


def features(root, row):
    view = load_view(root, row)
    record = view["record"]
    require(record["task_id"] == row["task"] and record["ordinal"] == row["ordinal"], "Wrong video")
    prompt = re.sub(r"[^a-z0-9\u3400-\u9fff]", "", record["task"]["prompt"].casefold())
    code = re.sub(r"\s+", "", view["source"]["src/Segment_1.tsx"])
    select = "+".join(f"eq(n,{row['frames'] * k // 16})" for k in range(1, 16, 2))
    path = root / "gallery" / f"{row['ordinal']:04d}" / "preview.mp4"
    buf = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-filter_threads",
            "1",
            "-vf",
            f"select='{select}',scale=24:18:flags=area,format=rgb24",
            "-fps_mode",
            "vfr",
            "-f",
            "rawvideo",
            "-",
        ],
        timeout=60,
    )
    require(len(buf) == 8 * 24 * 18 * 3, "Missing sampled frames")
    return grams(prompt, 5), grams(code, 11), buf


def compare(root):
    import numpy as np

    receipts = sorted(
        [
            r
            for f in (root / "receipts").glob("previews-*.json")
            for r in read(f)
            if r["ordinal"] <= 550
        ],
        key=lambda x: x["ordinal"],
    )
    require([r["ordinal"] for r in receipts] == list(range(1, 551)), "Incomplete split")
    with ThreadPoolExecutor(max_workers=2) as pool:
        vectors = list(pool.map(features, [root] * 550, receipts))
    # Mean-centre each clip/channel so a common background colour alone is not a match.
    rgb = (
        np.frombuffer(b"".join(v[2] for v in vectors), dtype=np.uint8)
        .reshape(550, -1, 3)
        .astype(np.float32)
    )
    rgb -= rgb.mean(axis=1, keepdims=True)
    x = rgb.reshape(550, -1)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    sims = x[500:] @ x[:500].T
    result = {
        "train": [x["task"] for x in receipts[:500]],
        "heldout": [x["task"] for x in receipts[500:]],
        "pairs": 25000,
        "metrics": {},
    }
    for j, key in enumerate(("prompt", "code", "rgb")):
        pairs = []
        for hi in range(500, 550):
            for ti in range(500):
                score = float(sims[hi - 500, ti]) if j == 2 else jaccard(vectors[ti][j], vectors[hi][j])
                pairs.append((score, hi + 1, ti + 1))
        pairs.sort(reverse=True)
        scores = [p[0] for p in pairs]
        result["metrics"][key] = {
            "closest": [{"similarity": round(s, 6), "heldout": h, "train": t} for s, h, t in pairs[:5]],
            "median": round(float(np.median(scores)), 6),
            "p99": round(float(np.percentile(scores, 99)), 6),
        }
        print(key, result["metrics"][key]["closest"][0], flush=True)
    (root / "verification/overlap.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    compare(p.parse_args().directory)
