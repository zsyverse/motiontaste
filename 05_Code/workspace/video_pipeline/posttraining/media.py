"""Validate existing final movies. Decode to a null sink, never run generated TSX."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

from .files import (
    REPORTS,
    SHORT,
    local,
    read,
    records,
    require,
    save_json,
    sha,
    unique,
    workspace,
)


def decode(video):
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,codec_name,avg_frame_rate,duration,nb_frames",
                "-of",
                "json",
                str(video),
            ],
            timeout=30,
        )
    )["streams"][0]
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
            str(video),
            "-map",
            "0:v:0",
            "-an",
            "-fps_mode",
            "passthrough",
            "-progress",
            "pipe:1",
            "-nostats",
            "-f",
            "null",
            "-",
        ],
        text=True,
        timeout=120,
    )
    stats = dict(line.split("=", 1) for line in progress.splitlines() if "=" in line)
    require(stats.get("progress") == "end", f"Incomplete decode: {video}")
    return stream, int(stats["frame"])


def checks(canvas, gate, stream, frames):
    return {
        "size": all(stream[k] == canvas[k] for k in ("width", "height")),
        "fps": Fraction(stream["avg_frame_rate"]) == canvas["fps"],
        "frames": frames == int(stream["nb_frames"]) == canvas["durationInFrames"],
        "duration": abs(float(stream["duration"]) - canvas["durationInFrames"] / canvas["fps"]) < 0.02,
        "gate": frames == gate.get("video_motion", {}).get("samples"),
    }


def inspect(task, *, cache=None, batch=SHORT):
    """Even in cached mode, recheck the MP4 hash, current gate and task contract."""
    task_id = task["task_id"]
    root = workspace(batch / "videos", task_id)
    summary = read(root / "run_summary.json")
    if not summary["rendered"]:
        require(
            not summary["artifact"] and not list((root / "out").glob("*.mp4")),
            f"{task_id}: unexpected movie on unsubmitted task",
        )
        return {"state": "unsubmitted", "frames": 0}
    video = local(root, summary["artifact"])
    expected = {"accept": "final.mp4", "review": "review.mp4"}.get(summary["final_verdict"])
    require(
        expected and video == root / "out" / expected and video.is_file(),
        f"{task_id}: missing or mislabelled MP4",
    )
    gate = read(root / "out/quality_gate.json")
    require(gate["verdict"] == summary["final_verdict"], f"{task_id}: conflicting gates")
    digest = sha(video)
    if cache is None:
        stream, frames = decode(video)
    else:
        require(cache.get("sha256") == digest, f"{task_id}: stale media cache, run audit --decode")
        stream, frames = cache["stream"], cache["frames"]
    validation = checks(task["canvas"], gate, stream, frames)
    require(all(validation.values()), f"{task_id}: video contract failed {validation}")
    return dict(
        state="decoded",
        path=str(video.relative_to(batch)),
        sha256=digest,
        frames=frames,
        stream=stream,
        checks=validation,
        issues=gate.get("hard", []) + gate.get("soft", []),
        duration=float(stream["duration"]),
    )


def audit_media(tasks, *, full_decode):
    cache = None if full_decode else read(REPORTS / "media_check.json")
    if cache is not None:
        require(cache.keys() == tasks.keys(), "Stale media cache, run audit --decode")

    def check(task_id):
        return inspect(tasks[task_id], cache=None if cache is None else cache[task_id])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(zip(tasks, pool.map(check, tasks), strict=True))
    digests = [m["sha256"] for m in results.values() if "sha256" in m]
    require(len(set(digests)) == len(digests), "Duplicate final movie")
    if cache is not None:
        require(cache == results, "Gate or media metadata changed, run audit --decode")
    return results


def main():
    tasks = unique(records(SHORT / "tasks_200.jsonl"), lambda t: t["task_id"], "Motion200")
    media = audit_media(tasks, full_decode=True)
    save_json(REPORTS / "media_check.json", media)
    print(
        "Decoded movies",
        sum(m["state"] == "decoded" for m in media.values()),
        "frames",
        sum(m["frames"] for m in media.values()),
    )


if __name__ == "__main__":
    main()
