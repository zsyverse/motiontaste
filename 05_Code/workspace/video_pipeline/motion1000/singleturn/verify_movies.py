"""Audit the files, input identity and exact decoded frame count in one returned batch."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, sha
from .build import dump
from .single_response import fingerprint


def video(path, canvas):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,duration,codec_name",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"]
    require(len(info) == 1, "Missing video stream")
    stream = info[0]
    frames = canvas["durationInFrames"]
    require(
        stream["width"] == canvas["width"]
        and stream["height"] == canvas["height"]
        and Fraction(stream["avg_frame_rate"]) == canvas["fps"] == 30
        and abs(float(stream["duration"]) * canvas["fps"] - frames) < 0.01
        and stream["codec_name"] == "h264",
        "Canvas or duration mismatch",
    )
    progress = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-progress",
            "pipe:1",
            "-f",
            "null",
            "-",
        ],
        text=True,
    )
    final = dict(line.split("=", 1) for line in progress.splitlines() if "=" in line)
    require(final["progress"] == "end" and int(final["frame"]) == frames, "Incomplete decode")
    return frames


def inspect(root, case, score):
    task = case["task"]
    folder = (root / score["task"]).resolve()
    require(
        folder.parent == root.resolve()
        and task["task_id"] == score["task"]
        and score["i"] == case["i"]
        and fingerprint(case) == score["input"]
        and score == read(folder / "result.json"),
        "Wrong attempt",
    )
    for rel, expected in score["files"].items():
        dest = folder / rel
        require(
            dest.resolve() == dest and dest.is_relative_to(folder) and sha(dest) == expected,
            "File changed",
        )
    final = folder / "out/final.mp4"
    require(final.is_file() == score["accepted"], "Movie status mismatch")
    if not score["accepted"]:
        return 0
    gate = read(folder / "out/quality_gate.json")
    require(
        "out/final.mp4" in score["files"]
        and "out/quality_gate.json" in score["files"]
        and gate["verdict"] == score["gate"] == score["verdict"] == "accept"
        and score["preview"]
        and not gate.get("hard")
        and not gate.get("soft"),
        "Missing or inconsistent technical acceptance",
    )
    return video(final, task["canvas"])


def run(root, batch, workers):
    d = root / "results" / batch
    attempt = root / "attempts" / (batch + ".json")
    doc = read(attempt)
    summary = read(d / "summary.json")
    require(summary["mode"] != "plan" and sha(attempt) == summary["source"], "Wrong packet")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fs = [
            pool.submit(inspect, d, case, score)
            for case, score in zip(doc["cases"], summary["scores"], strict=True)
        ]
        decoded = [f.result() for f in fs]
    require(
        len(decoded) == summary["attempts"] and sum(n > 0 for n in decoded) == summary["accepted"],
        "Count mismatch",
    )
    names = [s["task"] for s in summary["scores"]]
    require(len(set(names)) == len(names), "Duplicated task")
    output = {
        "batch": batch,
        "input": summary["source"],
        "sha256": sha(d / "summary.json"),
        "tried": len(decoded),
        "accepted": summary["accepted"],
        "frames": sum(decoded),
        "counts": summary["counts"],
        "decoded": dict(zip(names, decoded, strict=True)),
    }
    dest = root / "verification"
    dest.mkdir(exist_ok=True)
    dump(dest / (batch + ".json"), json.dumps(output, indent=1) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k not in ("decoded", "input", "sha256")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--workers", type=int, default=3)
    opts = p.parse_args()
    for batch in opts.names:
        run(opts.root, batch, opts.workers)
