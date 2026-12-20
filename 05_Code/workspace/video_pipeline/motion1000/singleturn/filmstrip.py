"""Create smaller full-duration H.264 copies from the already decoded master videos."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from posttraining.files import require

from ..view1k.make_previews import ffmpeg_cmd, stream_info
from ..view1k.pack import read, rows, sha
from .build import dump


def checked(masters, key, master_sha, frames, canvas=None):
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", key) and 120 <= frames <= 450, "Invalid snapshot task")
    file = masters.resolve() / key / "out/final.mp4"
    require(file.resolve() == file and sha(file) == master_sha, "Changed video " + key)
    return key, file, master_sha, frames, canvas


def packets(root, groups):
    for entry in groups:
        require(re.fullmatch(r"agent-[1-9][0-9]*/[0-9]{4}-[0-9]{4}", entry), "Unsafe range")
        name = entry.split("/")[0]
        folder = root / "snapshots" / entry
        record = read(folder / "receipt.json")
        require(
            sha(folder / "records.jsonl") == record["sha256"] and record["name"] == name,
            "Changed receipt",
        )
        masters = root / name / "data/videos"
        for key, r in zip(record["tasks"], rows(folder / "records.jsonl"), strict=True):
            ep = r["episode"]
            audit = r["audit"]
            require(
                ep["task"] == audit["task"] == key and audit["decoded_again"], "Unverified snapshot"
            )
            yield checked(masters, key, ep["mp4_sha256"], audit["frames"])


def direct(release, masters):
    spec = read(release / "summary.json")
    require(sha(release / "subjects.jsonl") == spec["files"]["subjects.jsonl"], "Modified video set")
    for row in rows(release / "subjects.jsonl"):
        if row["batch"] == "js2":
            yield checked(masters, row["task"], row["video_sha256"], row["frames"], row["canvas"])


def run(items, dest, ffmpeg, workers):
    work = list(items)
    require(
        work and len({r[0] for r in work}) == len(work) and 1 <= workers <= 10, "Bad preview selection"
    )
    dest.mkdir(exist_ok=True, parents=True)
    previous = dest / "index.json"
    existing = read(previous) if previous.exists() else {}

    def one(spec):
        key, source, h, frames, canvas = spec
        clip = dest / (key + ".mp4")
        if not clip.exists():
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                out = Path(tmp) / "clip.mp4"
                subprocess.run(ffmpeg_cmd(ffmpeg, source, out), check=True, timeout=300)
                out.rename(clip)
        else:
            require(
                key in existing and sha(clip) == existing[key]["preview_sha256"],
                "Unexpected pre-existing file",
            )
        s = stream_info(clip)
        w, hgt = s["width"], s["height"]
        require(
            s["codec_name"] == "h264"
            and s["r_frame_rate"] == "30/1"
            and int(s["nb_read_frames"]) == frames
            and 0 < min(w, hgt) <= max(w, hgt) <= 768,
            "Lost frames",
        )
        if canvas:
            require(
                abs(w * canvas["height"] - hgt * canvas["width"])
                <= max(canvas["width"], canvas["height"]) * 2,
                "Aspect drift",
            )
        return key, {
            "preview_sha256": sha(clip),
            "master_sha256": h,
            "frames": frames,
            "width": w,
            "height": hgt,
            "bytes": clip.stat().st_size,
        }

    result = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (k, v) in enumerate(pool.map(one, work), 1):
            result[k] = v
            if i % 50 == 0:
                print("copies", i, "of", len(work), flush=True)
    dump(previous, json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(
        "VERIFIED",
        dest.name,
        len(result),
        sum(x["frames"] for x in result.values()),
        sha(previous),
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--workers", type=int, default=3)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--ranges", nargs="+")
    what.add_argument("--masters", type=Path)
    args = ap.parse_args()
    src = packets(args.root, args.ranges) if args.ranges else direct(args.root, args.masters)
    run(src, args.dest, args.ffmpeg, args.workers)
