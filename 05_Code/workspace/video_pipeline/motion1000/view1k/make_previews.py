"""Create small full-length browsing copies from verified master MP4s.

No generated TSX is run here. The offline viewer decodes an inert base64 JSON
payload as text, and all original observations keep their relative paths.
"""

import argparse
import base64
import hashlib
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from posttraining.files import require

from .generate import atomic, queue
from .pack import sha
from .publish import build_record, verified_shards


def ffmpeg_cmd(executable, source, target):
    return [
        executable,
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-n",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-map_metadata",
        "-1",
        "-vf",
        "scale=w='min(768,iw)':h='min(768,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos",
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "25",
        "-maxrate",
        "1100k",
        "-bufsize",
        "2200k",
        "-threads:v",
        "2",
        "-c:a",
        "copy",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]


def stream_info(video):
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(video),
        ],
        timeout=120,
    )
    return json.loads(result)["streams"][0]


def copy_references(source, output, record):
    prefix = Path(record["directory"]) / "trace"
    images = set()
    for msg in record["messages"]:
        if not isinstance(msg["content"], list):
            continue
        for part in msg["content"]:
            if part["type"] != "image":
                continue
            name = Path(part["file"])
            rel = name.relative_to(prefix)
            require(
                ".." not in rel.parts
                and rel.parts[0] == "snaps"
                and rel.suffix.lower() in (".jpeg", ".jpg", ".png"),
                "Unexpected media path",
            )
            if name in images:
                continue
            src = source / "trace" / rel
            dst = output / name
            require(src.is_file() and not src.is_symlink(), "Missing observation")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            require(sha(dst) == sha(src), "Corrupt observation")
            images.add(name)
    return len(images)


def write_one(data, dest, task, example, number, encoder):
    episode, check, audit = example
    tid = task["task_id"]
    require(tid == episode["task"] and re.fullmatch(r"[A-Za-z0-9_-]+", tid), "Task mismatch")
    src = data / "videos" / tid
    master = src / "out/final.mp4"
    require(sha(master) == episode["mp4_sha256"], "Changed master")
    d = dest / "gallery" / f"{number:04d}"
    d.mkdir(parents=True, exist_ok=False)
    video = d / "preview.mp4"
    subprocess.run(ffmpeg_cmd(encoder, master, video), check=True, timeout=300)
    probe = stream_info(video)
    require(
        probe["codec_name"] == "h264"
        and probe["r_frame_rate"] == "30/1"
        and int(probe["nb_read_frames"]) == task["canvas"]["durationInFrames"] == audit["frames"]
        and max(probe["width"], probe["height"]) <= 768,
        "Preview lost frames",
    )
    record = build_record(task, src, episode, check, audit, number)
    count = copy_references(src, dest, record)
    program = {}
    for name in ("src/Segment_1.tsx", "src/Shared.tsx", "video_plan.json"):
        original = src / name
        if not original.exists() and name == "src/Shared.tsx":
            continue
        require(not original.is_symlink(), "Unexpected source symlink")
        program[name] = original.read_text()
    require(sha(src / "src/Segment_1.tsx") == episode["code_sha256"], "Scene changed")
    payload = json.dumps(
        {"record": record, "source": program, "preview": probe},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    require(
        not re.search(rb'(?i)"(?:api_key|authorization)"\s*:\s*"[^"]+"|\bsk-[a-z0-9]{24,}\b', payload),
        "Credential-like string",
    )
    js = d / "record.js"
    js.write_bytes(b'window.motionEntry("' + base64.b64encode(payload) + b'");\n')
    return {
        "ordinal": number,
        "task": tid,
        "frames": audit["frames"],
        "snaps": count,
        "preview_bytes": video.stat().st_size,
        "master_bytes": master.stat().st_size,
        "preview_sha256": sha(video),
        "master_sha256": episode["mp4_sha256"],
        "data_sha256": hashlib.sha256(payload).hexdigest(),
    }


def render(root, dest, first, last, workers, encoder):
    require(1 <= first <= last <= 1500 and 1 <= workers <= 20, "Bounds")
    tasks = {t["task_id"]: t for t in queue(root / "data/queue")}
    items = []
    for n, example in enumerate(verified_shards(root / "packs/episodes", last), 1):
        if n >= first:
            items.append((tasks[example[0]["task"]], example, n))
    require(len(items) == last - first + 1, "Missing episodes")
    dest.mkdir(parents=True, exist_ok=False)

    def run(args):
        task, example, n = args
        return write_one(root / "data", dest, task, example, n, encoder)

    records = []
    with ThreadPoolExecutor(workers) as pool:
        for proof in pool.map(run, items):
            records.append(proof)
            if len(records) % 25 == 0:
                print("verified previews", len(records), flush=True)
    target = dest / "receipts"
    target.mkdir()
    atomic(target / f"previews-{first:04d}-{last:04d}.json", records)
    print(
        json.dumps(
            {
                k: sum(r[k] for r in records)
                for k in ("frames", "snaps", "preview_bytes", "master_bytes")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("first", type=int)
    p.add_argument("last", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()
    render(args.root, args.dest, args.first, args.last, args.workers, args.ffmpeg)
