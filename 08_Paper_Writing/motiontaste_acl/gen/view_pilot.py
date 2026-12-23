"""Collect the subsequent four-tool pilot separately from the paired historical audit."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPORT = PAPER.parent / "reports/view1k_20261220"
CHECK = REPORT / "verification"
EXP = CHECK / "full500"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition):
    if not condition:
        raise ValueError("The four-tool records no longer support the pilot section")


def panel(result):
    """Take the actual decoded last frame of the adapter's six-turn delivery."""
    directory = EXP / "lora" / result["task"] / "out"
    mp4 = directory / "final.mp4"
    require(
        digest(mp4) == result["video_sha256"]
        and read(directory / "quality_gate.json")["verdict"] == "accept"
    )
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,width,height,avg_frame_rate",
                "-of",
                "json",
                str(mp4),
            ]
        )
    )["streams"][0]
    require(
        stream["width"] == stream["height"] == 1080 and stream["avg_frame_rate"] == "30/1"
    )
    last = int(stream["nb_read_frames"]) - 1
    require(
        last == 299
        and result["video_sha256"]
        == "37a50fb68c40ea4f97fda29b1b872448c7411c28d977872f6340a9b5c9fcdf2f"
    )
    path = PAPER / "figs/pilot-chart.jpeg"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(mp4),
            "-an",
            "-vf",
            f"select=eq(n\\,{last})",
            "-frames:v",
            "1",
            "-q:v",
            "1",
            "-threads",
            "1",
            str(path),
        ],
        check=True,
    )
    return {
        "sha256": digest(path),
        "video_sha256": result["video_sha256"],
        "step": len(result["actions"]),
        "frame": last,
    }


def diagnostics(evidence, stats, files):
    """Keep the primary results and the two post hoc comparisons separate."""
    writes = evidence["context"]["train"]["scene_writes"]
    groups = [writes[key] for key in ("first", "rewrite", "edits_only")]
    ordinals = sorted(n for group in groups for n in group)
    require(ordinals == list(range(1, stats["train"] + 1)))
    stats["fileWrites"] = len(writes["first"]) + len(writes["rewrite"])
    stats["editsOnly"] = len(writes["edits_only"])
    files.append(CHECK / "context.json")

    base, adapter = (evidence["free"][m] for m in ("base", "lora"))
    continued = base["extended"]
    require(continued and adapter["extended"] and not adapter["extended"]["continued"])
    folder = EXP / "extended-base"
    replay = read(folder / "continuation.json")
    require(replay["steps"] == 2 * stats["steps"] and replay["total"] == stats["totalCap"])
    stats["longSteps"] = replay["steps"]
    stats["continued"] = len(continued["continued"])
    stats["base.longDelivered"] = continued["accepted"]
    stats["lora.longDelivered"] = adapter["extended"]["accepted"]
    files.extend(
        folder / name
        for name in ("continuation.json", "session.json", "scores.json", "replies.json")
    )
    for record in continued["continued"]:
        if record["accepted"]:
            files.append(folder / record["task"] / "out/final.mp4")

    probe = evidence["write_probe"]
    require(probe and len(probe["cases"]) == stats["trials"])
    stats["thoughtCap"] = probe["limit"]
    for key, group in (("original", adapter["closed"]), ("limited", probe["cases"])):
        stats[key + "Preview"] = sum(
            t["actions"][1].get("verdict") == "accept" for t in group
        )
    files.extend(
        EXP / "probe-lora" / name
        for name in ("probe.json", "session.json", "scores.json", "replies.json")
    )


def measure():
    sys.path.insert(0, str(PAPER.parent / "video_pipeline"))
    from motion1000.view1k.challenge import BUDGET, WRITES
    from motion1000.view1k.rollout import MAX_REPLY, STEPS, TOTAL
    from motion1000.view1k.write_results import render

    evidence = render(REPORT)
    config = read(EXP / "train/config.json")
    summary = read(CHECK / "summary.json")
    fit = evidence["training_set"]
    pair = evidence["paired"]
    cohort = read(CHECK / "cohorts.json")
    bill = evidence["billing"]
    require(
        config["method"] == "bf16_lora"
        and config["base"] == "Qwen3.5-9B"
        and config["peak_lr"] == 4e-5
        and config["epochs"] == 1
        and config["videos"] == pair["train_videos"] == fit["videos"]
        and pair["training_sha256"] == config["sha256"]
        and pair["test_sha256"] == cohort["heldout"]["sha256"]
        and bill["qualified"] == summary["all"]["counts"]["videos"]
    )
    stats = {
        "collected": bill["qualified"],
        "attempted": bill["attempts"],
        "actions": summary["all"]["counts"]["turns"],
        "views": summary["all"]["counts"]["has_view"],
        "train": fit["videos"],
        "targets": fit["targets"],
        "cot": fit["cot"],
        "supervised": fit["supervised"],
        "validation": pair["test_videos"],
        "valTokens": pair["targets"],
        "rank": config["r"],
        "alpha": config["alpha"],
        "updates": len(evidence["loss"]),
        "steps": STEPS,
        "perReply": MAX_REPLY,
        "totalCap": TOTAL,
        "improved": pair["improved_videos"]["nll"],
    }
    for label, key in [("all", "nll"), ("reason", "cot_nll"), ("action", "post_cot_nll")]:
        for model in ("base", "lora"):
            stats[f"{label}.{model}"] = pair[model][key]
        stats[f"{label}.pct"] = pair["relative_drop_pct"][key]
    stats["ciLow.pct"], stats["ciHigh.pct"] = evidence["ci"]["nll"]
    ids = cohort["heldout"]["tasks"][:4]
    stats["trials"] = len(ids)
    stats["guided"] = len(WRITES)
    stats["guidedCap"] = BUDGET
    require(evidence["reference_writes"] == len(WRITES))
    files = [
        CHECK / "billing.json",
        CHECK / "summary.json",
        CHECK / "cohorts.json",
        EXP / "train/config.json",
        EXP / "train/complete.json",
        EXP / "heldout/paired.json",
    ]
    for model in ("base", "lora"):
        entry = evidence["free"][model]
        require(
            len(entry["code"]) == len(WRITES)
            and not {q["task"] for q in entry["code"]} & set(ids)
        )
        stats[f"{model}.guided"] = entry["code_pass"]
        stats[f"{model}.guidedLength"] = sum(q["verdict"] == "length" for q in entry["code"])
        files.extend(
            EXP / model / p
            for p in ("session.json", "challenge.json", "write_feedback.json", "replies.json")
        )
        source = EXP / model / "scores.json"
        scores = read(source)
        require(
            [s["task"] for s in scores] == ids
            and all(read(EXP / model / s["task"] / "result.json") == s for s in scores)
        )
        files.extend((source, EXP / "heldout" / (model + ".json")))
        stats[f"{model}.delivered"] = sum(s["accepted"] for s in scores)
        stats[f"{model}.length"] = sum(s["stop"] == "length" for s in scores)
    require(stats["base.delivered"] == 0 and stats["lora.delivered"] == 1)
    require(
        scores[1]["accepted"]
        and [a.get("tools") for a in scores[1]["actions"]]
        == [["write"], ["write"], ["edit"], ["finish"]]
    )
    require(
        [a.get("verdict") for a in scores[1]["actions"]]
        == ["partial", "reject", "accept", "finish"]
    )
    require(
        all(
            s["stop"] == "accept" or (s["stop"] == "length" and len(s["actions"]) == 2)
            for s in scores
        )
    )
    stats["unclosed"] = sum(s["actions"][-1]["cot"] is None for s in scores)
    diagnostics(evidence, stats, files)
    outputs = {"pilot." + k: v for k, v in stats.items()}
    sources = {"pilot-" + "-".join(p.relative_to(CHECK).parts): digest(p) for p in files}
    return outputs, sources, {"pilot-chart": panel(scores[1])}
