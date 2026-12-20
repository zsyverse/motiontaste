"""Export an immutable range of successful agent trajectories after full source and frame checks."""

import argparse
import json
import os
from pathlib import Path

from posttraining.files import require

from ..view1k.audit import verified_records
from ..view1k.episodes import HEADER, STOP, make_episode
from ..view1k.pack import read, sha
from .build import dump, example, selection
from .collect_agent import verify


def singles(path, task, ep, ordinal):
    raw = read(path / "trace/agent.json")
    raw["steps"] = ep["turns"]
    answers = ep["text"].split(HEADER)[1:]
    result = []
    for mode, index, plan in selection(raw):
        answer = answers[index].split(STOP)[0] + STOP
        result.append(
            example(
                task,
                ordinal,
                mode,
                raw["messages"][2 + index * 2],
                plan=plan,
                original=answer,
                spec=ep["turns"][index],
            )
        )
    return result


def snapshot(root, name, digest, skip, count, workers):
    require(skip >= 0 and (count is None or count > 0), "Invalid selection")
    tasks = {t["task_id"]: t for t in verify(root / "queues", name, digest)}
    data = root / name / "data"
    cards = [read(p) for p in (data / "cards").glob("*.json")]
    ready = sorted((c for c in cards if c["eligible"]), key=lambda c: (c["time"], c["task"]))
    shard = ready[skip : skip + count if count else None]
    require(shard and (count is None or len(shard) == count), "Too few completions")
    require(len({c["task"] for c in ready}) == len(ready), "Duplicate video")
    folder = root / "snapshots" / name / f"{skip + 1:04d}-{skip + len(shard):04d}"
    folder.mkdir(exist_ok=True, parents=True)
    images = folder / "images"
    images.mkdir(exist_ok=True)
    work = [(data / "videos" / c["task"], tasks[c["task"]], c, True) for c in shard]
    prefix = [c["task"] for c in ready[:skip]]
    names = []
    source = folder / "records.jsonl"
    staged = source.with_suffix(".part")
    total_frames = single_rows = 0
    with staged.open("w") as file:
        for i, (args, audit) in enumerate(
            zip(work, verified_records(work, workers), strict=True), skip + 1
        ):
            directory, t, card, _ = args
            require(
                t["task_id"] == audit["task"] == card["task"] and audit["decoded_again"],
                "Unverified video",
            )
            ep = make_episode(directory, t, audit, images)
            records = singles(directory, t, ep, i)
            names.append(card["task"])
            total_frames += audit["frames"]
            single_rows += len(records)
            print(
                json.dumps(
                    {"audit": audit, "episode": ep, "single": records},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                file=file,
            )
            if i % 25 == 0:
                print(name, i, total_frames, single_rows, flush=True)
    if source.exists():
        require(sha(source) == sha(staged), "An existing range changed")
        staged.unlink()
    else:
        staged.replace(source)
    report = {
        "name": name,
        "queue": digest,
        "prefix": prefix,
        "tasks": names,
        "frames": total_frames,
        "single": single_rows,
        "sha256": sha(source),
        "images": {p.name: sha(p) for p in sorted(images.iterdir())},
    }
    dump(folder / "receipt.json", json.dumps(report, indent=1) + "\n")
    print("VERIFIED", folder, len(shard), total_frames, single_rows, len(report["images"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("sha")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--count", type=int)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    snapshot(Path(os.environ["MT_ROOT"]), a.name, a.sha, a.skip, a.count, a.workers)
