"""Build an offline, question-paired trial browser from verified results alone."""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, sha
from .catalog import WEB, script, thumbnails
from .comparison import MODES, compare, result

NAMES = {
    501: "咖啡店片头",
    502: "安哥拉债务简报",
    503: "服装标签动效",
    504: "光伏小屋",
    507: "气旋",
    509: "V 形折弯",
    512: "营养课手记",
    513: "旧电脑海报",
    517: "年度死亡人数",
    525: "活字字样",
}
REVIEW = {
    "43cdcea3f9964088c518562c699ef8537bab0311afffe16b90da013ceb6327e7": "杯子没有落在杯托上，书的位置也超出了画面。动作能播放，但构图需要修正。",
    "8cd52e094f0a4742ab1b25636c0a7848870b020fd046f3b417e328138701fb61": "能辨认出小屋，但屋顶上的光伏板看不清，核心物件缺乏辨识度。",
    "7c7704530c479f671fefd759a081f1946faeefb84a45c7ed4c9212a15f85ade3": "中心呈光环状，难以看出需求中的旋转螺旋云带。",
}


def controls(root, samples):
    runs = {}
    for name in ("teacher-given", "mixed-given", "mixed-brief"):
        model, group = name.split("-")
        x = result(root / "platform", model, group)
        require(
            x
            and sha(root / "attempts" / (name + ".json"))
            == sha(root / "platform/attempts" / (name + ".json")),
            "Different platform test",
        )
        matched = ["i", "task", "accepted", "frames", "verdict", "parsed", "plan_pass", "preview"]
        for a, b in zip(samples[name]["cases"], x["cases"], strict=True):
            require(all(a[k] == b[k] for k in matched), "Different render outcome")
        runs[name] = {
            "questions": x["attempted"],
            "accepted": x["accepted"],
            "primary": sha(root / "results" / name / "summary.json"),
            "replica": sha(root / "platform/results" / name / "summary.json"),
        }
    return runs


def movie(root, rel, digest, frames):
    path = root / rel
    require(
        path.resolve().is_relative_to(root.parent.resolve()) and sha(path) == digest,
        "Unverified trial movie",
    )
    poster = f"assets/{digest[:20]}.jpg"
    thumbnails(path, root / poster, 0.75, frames, 664)
    return {"src": rel, "poster": poster, "sha256": digest}


def prepare(root, partial=False):
    source = root / ("progress.json" if partial else "comparison.json")
    saved = read(source)
    require(
        saved == compare(root, list(saved["training"]) if partial else list(MODES), not partial),
        "Refresh the trial report before publishing",
    )
    samples = saved["samples"]
    require(partial or {"base-given", "agent-given"} <= samples.keys(), "Need both additional controls")
    parity = controls(root, samples)
    site = root / "assets"
    site.mkdir(exist_ok=True)
    old = root.parent / "view1k_20261220/receipts"
    refs = {r["ordinal"]: r for file in old.glob("previews-*.json") for r in read(file)}
    trials = {}
    for case in read(root / "pack/trials.json"):
        i, task = case["ordinal"], case["task"]
        key = task["task_id"]
        ref = refs[i]
        require(
            i in NAMES
            and key == ref["task"]
            and re.fullmatch(r"[a-zA-Z0-9_-]+", key)
            and ref["frames"] == task["canvas"]["durationInFrames"],
            "Unexpected query",
        )
        group = "given" if "plan" in case else "brief"
        row = {
            "i": i,
            "title": NAMES[i],
            "task": key,
            "brief": task["prompt"],
            "group": group,
            "frames": ref["frames"],
            "results": {},
        }
        if group == "brief":
            rel = f"../view1k_20261220/gallery/{i:04d}/preview.mp4"
            row["reference"] = movie(root, rel, ref["preview_sha256"], ref["frames"])
        trials[i] = row
    require(set(NAMES) == trials.keys(), "Missing query")
    for name, run in samples.items():
        model, group = name.split("-")
        attempts = read(root / "attempts" / (name + ".json"))
        summary = read(root / "results" / name / "summary.json")
        expected = [r["i"] for r in trials.values() if r["group"] == group]
        require([r["i"] for r in run["cases"]] == expected, "Query order changed")
        for test, case, score in zip(run["cases"], attempts["cases"], summary["scores"], strict=True):
            i, tid = test["i"], test["task"]
            row = trials[i]
            require(row["task"] == tid and row["brief"] == case["task"]["prompt"], "Mismatched brief")
            outcome = {k: v for k, v in test.items() if k not in {"detail", "task", "i"}}
            outcome["error"] = next(iter(re.findall(r"\bTS[0-9]{4,5}\b", test["detail"])), None)
            planner = case.get("planner") or {}
            outcome["plan_tokens"] = planner.get("output")
            outcome["plan_cot"] = planner.get("cot")
            if test["accepted"]:
                folder = f"results/{name}/{tid}/"
                h = score["files"]["out/final.mp4"]
                outcome["movie"] = movie(root, folder + "out/final.mp4", h, test["frames"])
                for f in ("src/Segment_1.tsx", "src/Shared.tsx", "video_plan.json"):
                    require(sha(root / folder / f) == score["files"][f], "Changed student file")
                outcome["folder"] = folder
                if model == "teacher":
                    row["reference"] = outcome["movie"]
                else:
                    outcome["note"] = REVIEW.get(h)
                    require(partial or outcome["note"], "Review the new student clip " + tid)
            row["results"][model] = outcome
    require(all(t.get("reference") for t in trials.values()), "Missing reference")
    meta = {k: saved[k] for k in ("training", "paired", "validation")}
    data = {
        **meta,
        "partial": partial,
        "cases": list(trials.values()),
        "parity": parity,
        "runs": {
            k: {n: r[n] for n in ["counts", "attempted", "accepted", "frames"]}
            for k, r in samples.items()
        },
    }
    script(site / "trials-data.js", "TRIALS", data)
    for f in ("trials.js", "trials.css", "site.css"):
        shutil.copyfile(WEB / f, site / f)
    shutil.copyfile(WEB / "trials.html", root / "index.html")
    print(
        json.dumps({k: v["accepted"] for k, v in samples.items()}),
        "matched",
        sum(r["questions"] for r in parity.values()),
    )


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    prepare(args.root.resolve(), args.partial)
