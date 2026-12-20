"""Deep check of V2C source files. Distinct from auditing generated movies."""

import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from .catalog import SPLITS, crosses_split, tsv
from .files import (
    DATASET,
    REPORTS,
    ROOT,
    local,
    records,
    require,
    save_json,
    sha,
    unique,
)


def frame_span(path):
    """Fall back to frame timestamps for formats without a container duration (e.g. APNG)."""
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-protocol_whitelist",
            "file",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time,duration_time",
            "-of",
            "json",
            str(path),
        ],
        timeout=300,
    )
    frames = json.loads(data)["frames"]
    if not frames:
        raise ValueError("No frame timestamps")
    start = float(frames[0]["best_effort_timestamp_time"])
    last = float(frames[-1]["best_effort_timestamp_time"])
    return last + float(frames[-1]["duration_time"]) - start


def probe(path):
    """Count decoded frames, including animated image formats. Never follow network inputs."""
    process = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-protocol_whitelist",
            "file",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,sample_aspect_ratio,nb_read_frames,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if process.returncode or process.stderr.strip():
        raise ValueError(process.stderr.replace(str(path), path.name)[:200] or "Unreadable reference")
    info = json.loads(process.stdout)
    if not info.get("streams"):
        raise ValueError("Reference lacks a visual stream")
    stream = info["streams"][0]
    duration = stream.get("duration") or info.get("format", {}).get("duration")
    method = "metadata"
    if not duration or duration == "N/A":
        duration = frame_span(path)
        method = "frames"
    return dict(
        codec=stream["codec_name"],
        width=stream["width"],
        height=stream["height"],
        sar=stream.get("sample_aspect_ratio") or "1:1",
        frames=int(stream.get("nb_read_frames", 0)),
        seconds=float(duration),
        duration_source=method,
    )


def compare(stream, canvas, frozen):
    issues = []
    if stream["frames"] < 2:
        issues.append("less_than_two_frames")
    if any(canvas[k] != int(frozen[k]) for k in ("width", "height")):
        issues.append("task_canvas_changed")
    if any(stream[k] != int(frozen["ref_" + k]) for k in ("width", "height")):
        issues.append("reference_size_changed")
    if stream["sar"] != frozen["ref_sar"]:
        issues.append("sample_aspect_ratio_changed")
    return issues


def inspect(task, frozen):
    path = local(ROOT, task["reference_video"])
    item = dict(task=task["task_id"], extension=path.suffix, issues=[])
    try:
        item["sha256"] = sha(path)
        stream = probe(path)
        item.update(stream)
        item["issues"] = compare(stream, task["canvas"], frozen)
        item["request_s"] = task["canvas"]["durationInFrames"] / task["canvas"]["fps"]
        item["abs_difference_s"] = round(abs(item["request_s"] - stream["seconds"]), 6)
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        item["issues"] = ["decode_error"]
        item["diagnostic"] = str(error).replace(str(ROOT), ".")[:220]
    return item


def main():
    canvas = ROOT / "seed_sources/prompt_pool/v2c_canvas.tsv"
    table = tsv(canvas)
    index = tsv(DATASET / "split_index.tsv")
    group = unique(
        (t for name in SPLITS.values() for t in records(DATASET / name) if t["mode"] == "V2C"),
        lambda r: r["task_id"],
        "reference tasks",
    )
    require(group.keys() == table.keys(), "Reference list and canvas table differ")
    split = {i: index[i]["split"] for i in group}

    def check(tid):
        return inspect(group[tid], table[tid])

    with ThreadPoolExecutor(max_workers=2) as workers:
        rows = list(workers.map(check, sorted(group)))
    digests = defaultdict(list)
    for row in rows:
        if "sha256" in row:
            digests[row["sha256"]].append(row["task"])
        row["split"] = split[row["task"]]
    duplicate = [ids for ids in digests.values() if len(ids) > 1]
    stats = dict(
        tasks=len(rows),
        decoded=sum(x.get("frames", 0) > 0 for x in rows),
        frames=sum(x.get("frames", 0) for x in rows),
        by_extension=dict(Counter(x["extension"] for x in rows)),
        duration_sources=dict(Counter(x["duration_source"] for x in rows if "duration_source" in x)),
        max_abs_difference_s=max(
            (x["abs_difference_s"] for x in rows if "abs_difference_s" in x), default=None
        ),
        flags={x["task"]: x["issues"] for x in rows if x["issues"]},
        duplicates=duplicate,
        shared_with_holdout=[ids for ids in duplicate if crosses_split(ids, split)],
    )
    report = {
        "canvas_sha256": sha(canvas),
        "index_sha256": sha(DATASET / "split_index.tsv"),
        "summary": stats,
        "files": rows,
    }
    save_json(REPORTS / "reference_media.json", report)
    print(
        f"V2C: {stats['decoded']}/{len(rows)} sources decoded, {stats['frames']} frames, "
        f"{len(stats['flags'])} flagged. See reference_media.json."
    )
    require(
        not stats["flags"] and not stats["shared_with_holdout"],
        "Review reference flags or shared file hashes before reuse",
    )


if __name__ == "__main__":
    main()
