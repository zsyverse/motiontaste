"""Cross-check the offline library against the actual Qwen training archives."""

import argparse
import base64
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from harness.context import resources
from posttraining.files import require

from .pack import LIMIT, LONG, supervises_scene
from .status import percentiles

HANDLER = b'window.motionEntry("'
TRAILER = b'");\n'
SPLITS = ("train", "heldout", "unused")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def subset(i):
    return "train" if i <= 500 else "heldout" if i <= 550 else "unused"


def scene_supervision(assistant, steps, thoughts):
    """Count the actual file operation. A mixed call can write a plan and only edit a scene."""
    files = []
    for message in assistant:
        files.append(
            {
                (op["name"], item["path"])
                for op in message["tool_calls"]
                if op["name"] in ("write", "edit")
                for item in op["arguments"]["items"]
            }
        )
    path = "src/Segment_1.tsx"
    writes = [i for i, ops in enumerate(files) if ("write", path) in ops]
    require(writes and len(files) == len(steps) == len(thoughts), "Missing scene write or action")
    keep = {i for i, step in enumerate(steps) if not step["ignore"]}
    positive = [i for i in writes if i in keep]
    edits = [i for i in keep if ("edit", path) in files[i]]
    require(positive or edits, "No supervised scene operation")
    reason = steps[writes[0]]["ignore"]
    return {
        "group": "first" if not reason else "rewrite" if positive else "edits_only",
        "first_mask": reason,
        "min_thought": min((thoughts[i] for i in positive), default=None),
        "plan": any(("write", "video_plan.json") in files[i] for i in keep),
        "finish": len(steps) - 1 in keep and steps[-1]["verdict"] == "finish",
    }


def scene_coverage(samples):
    """Partition by video. Additional counts may overlap these three disjoint groups."""
    bins = {kind: [] for kind in ("first", "rewrite", "edits_only")}
    reasons = Counter()
    complete = short = 0
    for sample in samples:
        info = sample["scene"]
        bins[info["group"]].append(sample["i"])
        if info["first_mask"]:
            reasons[info["first_mask"]] += 1
        if info["min_thought"] is not None:
            short += info["min_thought"] <= 2048
            complete += info["plan"] and info["finish"]
    return {
        **bins,
        "first_masked": dict(reasons),
        "with_plan_and_finish": complete,
        "thought_le2048": short,
    }


def coverage(samples):
    """A counterfactual loss mask. A trajectory still needs at least one positive scene."""
    contexts = []
    masks = []
    for cap in (8192, 16384, 24576, 32768, 40960, LIMIT):
        usable = [r for r in samples if r["length"] <= cap]
        contexts.append(
            {
                "limit": cap,
                "videos": len(usable),
                "targets": sum(r["targets"] for r in usable),
            }
        )
    for cap in (512, 1024, 2048, 4096, 8192, LONG):
        videos = plans = scenes = cot = targets = retained = 0
        for r in samples:
            keep = [turn for n, turn in r["positive"] if n <= cap]
            if not any(map(supervises_scene, keep)):
                continue
            videos += 1
            retained += len(keep)
            plans += sum(t.get("stage") == "plan_only" for t in keep)
            scenes += sum(map(supervises_scene, keep))
            cot += sum(t["cot"] for t in keep)
            targets += sum(t["targets"] for t in keep)
        masks.append(
            {
                "limit": cap,
                "videos": videos,
                "turns": retained,
                "plans": plans,
                "scenes": scenes,
                "cot": cot,
                "targets": targets,
            }
        )
    require(
        contexts[-1]["videos"] == masks[-1]["videos"] == len(samples)
        and contexts[-1]["targets"] == masks[-1]["targets"],
        "The reference coverage must reproduce actual training labels",
    )
    # Labels end in <|im_end|> and an extra newline. Generation halts at the end marker.
    segments = [t for r in samples for _, t in r["positive"] if t.get("stage") == "segment"]
    new_tokens = [t["targets"] - 1 for t in segments]
    thinking = [t["cot"] for t in segments]
    return {
        "contexts": contexts,
        "masks": masks,
        "scene_replies": {
            "output": percentiles(new_tokens),
            "thought": percentiles(thinking),
            "over_8192": sum(n > 8192 for n in new_tokens),
            "over_12288": sum(n > 12288 for n in new_tokens),
            "thought_over_2048": sum(n > 2048 for n in thinking),
        },
    }


def cohort_metadata(records, stats, fingerprints):
    """Independently reconstruct the trainer manifest from the local compressed archives."""
    groups = {}
    for key in SPLITS:
        group = [item for item in records if item["partition"] == key]
        if not group:
            continue
        s = stats[key]["counts"]
        meta = {
            "first": group[0]["i"],
            "videos": len(group),
            "tasks": [item["id"] for item in group],
            "parts": fingerprints[key],
            "peak": max(item["n"] for item in group),
            "length": s["input"],
            **{k: s[k] for k in ("turns", "supervised", "images", "vision_tokens", "cot", "targets")},
        }
        meta["sha256"] = digest(json.dumps(meta, sort_keys=True).encode())
        groups[key] = meta
    return groups


def load_archive(path, fingerprints=None):
    archive = path.read_bytes()
    checksum = path.with_suffix(path.suffix + ".sha256").read_text().split()
    require(checksum == [digest(archive), path.name], "Wrong training shard hash")
    top = path.name.partition(".")[0]
    with tarfile.open(path, "r|gz") as obj:
        data = {}
        for member in obj:
            require(member.isdir() or member.isfile(), "Links are not permitted")
            if member.isdir():
                continue
            part = Path(member.name).relative_to(top)
            require(".." not in part.parts and part.as_posix() not in data, "Unexpected archive member")
            with obj.extractfile(member) as f:
                data[part.as_posix()] = f.read()
    manifest = json.loads(data.pop("manifest.json"))
    proof = json.loads(data.pop("verified.json"))
    rows = data.pop("episodes.jsonl")
    audit = data.pop("audit.jsonl")
    require(
        digest(rows) == manifest["episodes_sha256"] == proof["summary"]["sha256"]
        and digest(audit) == manifest["audit_sha256"],
        "Training or audit contents changed",
    )
    images = {name.removeprefix("images/"): digest(buf) for name, buf in data.items()}
    require(images == manifest["images"], "Image checksum mismatch")
    begin, end = manifest["first"], manifest["last"]
    require(top == f"full-{begin:04d}-{end:04d}", "Wrong shard name")
    if fingerprints is not None:
        require(subset(begin) == subset(end), "A shard crosses a split boundary")
        fingerprints[subset(begin)].append([top, digest(rows), digest(audit)])
    for i, tid, row, check, analysis in zip(
        range(begin, end + 1),
        manifest["tasks"],
        map(json.loads, rows.splitlines()),
        proof["checks"],
        map(json.loads, audit.splitlines()),
        strict=True,
    ):
        require(
            tid == row["task"] == check["task"] == analysis["task"] and analysis["decoded_again"],
            "Wrong conversation order",
        )
        require(
            row["mp4_sha256"] == analysis["mp4_sha256"]
            and check["length"] <= 49152
            and check["turns"] == len(row["turns"]) == analysis["steps"],
            "Inconsistent master or processor length",
        )
        media = [images[name] for name in row["images"]]
        require(len(media) == check["images"] == row["text"].count("<|image_pad|>"), "Missing image")
        positive = [t for t in row["turns"] if not t["ignore"]]
        require(len(positive) == check["supervised"] == len(check["spans"]), "Missing target")
        prev = 0
        for (a, b, c), turn in zip(check["spans"], positive, strict=True):
            require(
                prev < a < b < c <= check["length"]
                and b - a == turn["cot"]
                and c - a == turn["targets"]
                and turn["verdict"] in ("accept", "partial", "view", "finish")
                and turn["has_reasoning"],
                "Incorrect supervision boundaries",
            )
            prev = c
        require(
            sum(t["cot"] for t in positive) == check["cot"]
            and sum(t["targets"] for t in positive) == check["targets"],
            "Token count mismatch",
        )
        yield i, row, check, analysis, media


def load_view(root, receipt):
    folder = root / "gallery" / f"{receipt['ordinal']:04d}"
    require(
        digest((folder / "preview.mp4").read_bytes()) == receipt["preview_sha256"], "Changed preview"
    )
    js = (folder / "record.js").read_bytes()
    require(js.startswith(HANDLER) and js.endswith(TRAILER), "Unexpected entry format")
    data = base64.b64decode(js[len(HANDLER) : -len(TRAILER)], validate=True)
    require(digest(data) == receipt["data_sha256"], "Corrupt offline record")
    return json.loads(data)


def rollup(rows):
    counts = Counter()
    styles = Counter()
    kinds = Counter()
    omitted = Counter()
    subjects = Counter()
    lengths = defaultdict(list)
    positives = defaultdict(list)
    by_stage = defaultdict(list)
    for x in rows:
        styles[x["preset"]] += 1
        subjects[x["subject"]] += 1
        counts["videos"] += 1
        counts["images"] += x["images"]
        counts["vision_tokens"] += x["vision"]
        counts["cot"] += x["cot"]
        counts["targets"] += x["targets"]
        counts["frames"] += x["frames"]
        counts["input"] += x["n"]
        counts["raw_thought_tokens"] += sum(x["thought"])
        counts["has_view"] += "view" in x["actions"]
        counts["has_repair"] += any("edit" in op for op in x["actions"])
        counts["has_mask"] += any(x["ignore"])
        counts["all_cot"] += all(x["thought"])
        counts["uses_frames"] += x["images"] > 0
        counts["finish_positive"] += not x["ignore"][-1]
        counts["supervised_scene_le2048"] += x["short_scene"]
        for key, num in (
            ("tokens", x["n"]),
            ("cot_per_video", x["cot"]),
            ("turns", len(x["actions"])),
            ("raw_thought_per_video", sum(x["thought"])),
            ("duration", x["frames"] // 30),
        ):
            lengths[key].append(num)
        for action, mask, n, stage in zip(
            x["actions"], x["ignore"], x["thought"], x["stages"], strict=True
        ):
            kinds[action] += 1
            counts["turns"] += 1
            lengths["raw_thought_per_action"].append(n)
            if mask:
                omitted[mask] += 1
                continue
            counts["supervised"] += 1
            by_stage[stage].append(n)
            positives["thought"].append(n)
            counts["positive_gt2048"] += n > 2048
    counts["post"] = counts["targets"] - counts["cot"]
    return {
        "counts": dict(counts),
        "distributions": {k: percentiles(v) for k, v in lengths.items()},
        "positive_thought": percentiles(positives["thought"]),
        "by_stage": {k: percentiles(v) for k, v in by_stage.items()},
        "presets": dict(styles),
        "kinds": dict(kinds),
        "masked": dict(omitted),
        "languages": dict(Counter(x["language"] for x in rows)),
        "aspects": dict(Counter(x["aspect"] for x in rows)),
        "types": dict(Counter(x["type"] for x in rows)),
        "subjects": dict(subjects.most_common(12)),
    }


def inspect(root, count, require_master=False):
    receipts = {}
    for path in sorted((root / "receipts").glob("previews-*.json")):
        for r in json.loads(path.read_text()):
            require(r["ordinal"] not in receipts, "Repeated preview ordinal")
            receipts[r["ordinal"]] = r
    master = root / "trajectories.jsonl"
    if require_master:
        require(master.is_file(), "Missing original conversations")
    master_lines = master.read_bytes().splitlines() if master.is_file() else []
    if require_master:
        require(len(master_lines) == count, "Wrong original count")
    tokenizer = resources()[0]
    records = []
    tracked = []
    unique = defaultdict(set)
    artifacts = defaultdict(set)
    fingerprints = defaultdict(list)
    for path in sorted((root / "qwen").glob("full-????-????.tar.gz")):
        if len(records) >= count:
            break
        for i, row, check, audit, media in load_archive(path, fingerprints):
            require(i == len(records) + 1 and i <= count, "Nonconsecutive range")
            proof = receipts[i]
            view = load_view(root, proof)
            r = view["record"]
            if master_lines:
                require(
                    r == json.loads(master_lines[i - 1]), "Offline copy is different from raw master"
                )
            tid = r["task_id"]
            tasks = r["task"]
            m = tasks["meta"]
            prompt = tasks["prompt"]
            require(
                tid == proof["task"] == row["task"] == tasks["task_id"]
                and r["ordinal"] == i
                and proof["frames"] == r["verified_frames"] == int(view["preview"]["nb_read_frames"])
                and proof["master_sha256"] == r["video_sha256"] == row["mp4_sha256"],
                f"Master mismatch {tid}",
            )
            require(
                row["source_ids"] == m["source_ids"]
                and digest(prompt.strip().casefold().encode()) == row["prompt_sha256"]
                and digest(view["source"]["src/Segment_1.tsx"].encode()) == row["code_sha256"],
                f"Offline source changed {tid}",
            )
            require(
                r["qwen_tokens"] == check["length"]
                and r["cot_labels"] == check["cot"]
                and r["target_labels"] == check["targets"]
                and row["turns"] == r["steps"],
                "Label mismatch",
            )
            for key, keys in (
                ("tid", {tid}),
                ("mp4", {r["video_sha256"]}),
                ("sources", set(row["source_ids"])),
                ("prompt", {re.sub(r"[^a-z0-9\u3400-\u9fff]", "", prompt.casefold())}),
            ):
                require(keys and not keys & unique[key], "Duplicate " + key)
                unique[key].update(keys)
            split = subset(i)
            artifacts[split].update([*media, row["code_sha256"]])
            msgs = r["messages"]
            heads = [m for m in msgs if m["role"] == "assistant"]
            require(
                len(heads) == len(row["turns"])
                and msgs[-1]["role"] == "assistant"
                and row["turns"][-1]["verdict"] == "finish",
                "Incomplete trajectory",
            )
            names = []
            for msg in msgs:
                if isinstance(msg["content"], list):
                    for part in msg["content"]:
                        if part["type"] != "image":
                            continue
                        ref = Path(part["file"])
                        require(
                            ref.parent == Path("videos") / tid / "trace/snaps", "Reference outside task"
                        )
                        names.append(digest((root / ref).read_bytes()) + ".jpg")
            require(names == row["images"], "Observation differs from training source")
            thoughts = []
            writes = []
            for msg, turn in zip(heads, row["turns"], strict=True):
                text = (msg.get("reasoning_content") or "").strip()
                total = len(tokenizer.encode(text, add_special_tokens=False).ids) if text else 0
                thoughts.append(total)
                require(bool(total) == turn["has_reasoning"], "Reasoning flag changed")
                action = "+".join(c["name"] for c in msg["tool_calls"])
                require(action == turn["kind"], "Changed tool sequence")
                if turn["ignore"]:
                    continue
                require(
                    total <= 10000
                    and len(tokenizer.encode(text + "\n", add_special_tokens=False).ids) == turn["cot"],
                    "Incorrect thought label count",
                )
                if set(action.split("+")) <= {"write", "edit"} and "src/Segment_1.tsx" in turn["files"]:
                    writes.append(total)
            require(writes, "No positive code")
            tracked.append(
                {
                    "i": i,
                    "scene": scene_supervision(heads, row["turns"], thoughts),
                    "length": check["length"],
                    "targets": check["targets"],
                    "partition": split,
                    "positive": [
                        (n, t) for n, t in zip(thoughts, row["turns"], strict=True) if not t["ignore"]
                    ],
                }
            )
            stage = "v3" if audit["repeat_edit_path"] else "v2" if audit["edit_example"] else "v1"
            records.append(
                {
                    "i": i,
                    "id": tid,
                    "partition": split,
                    "type": m["video_type"],
                    "subject": m.get("subject") or "其他",
                    "language": m["language"],
                    "aspect": m["aspect"],
                    "brief": prompt,
                    "preset": stage,
                    "n": check["length"],
                    "cot": check["cot"],
                    "targets": check["targets"],
                    "images": check["images"],
                    "vision": check["vision_tokens"],
                    "frames": proof["frames"],
                    "short_scene": min(writes) <= 2048,
                    "thought": thoughts,
                    "actions": [t["kind"] for t in r["steps"]],
                    "ignore": [t["ignore"] for t in r["steps"]],
                    "stages": [t.get("stage") for t in r["steps"]],
                    "verdicts": [t["verdict"] for t in r["steps"]],
                }
            )
            if i % 100 == 0:
                print("cross-checked", i, flush=True)
    require(len(records) == count, "Wrong cohort size")
    require(
        not artifacts["heldout"] & (artifacts["train"] | artifacts["unused"]),
        "A validation frame or final scene is shared with the proposed training pool",
    )
    summary = {
        name: rollup([x for x in records if name == "all" or x["partition"] == name])
        for name in ("all", *SPLITS)
    }
    summary["verified"] = {
        "master": bool(master_lines),
        "sources": len(unique["sources"]),
        "videos": len(records),
        "catalog_sha256": digest(json.dumps(records, ensure_ascii=False).encode()),
    }
    (root / "verification").mkdir(exist_ok=True)
    cohorts = cohort_metadata(records, summary, fingerprints)
    (root / "verification/cohorts.json").write_text(json.dumps(cohorts, indent=1) + "\n")
    compare = {}
    for key in ("all", *SPLITS):
        samples = [s for s in tracked if key == "all" or s["partition"] == key]
        compare[key] = {**coverage(samples), "scene_writes": scene_coverage(samples)}
    compare["catalog_sha256"] = summary["verified"]["catalog_sha256"]
    (root / "verification/context.json").write_text(json.dumps(compare, indent=2) + "\n")
    (root / "verification/summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    body = json.dumps(
        {"stats": summary, "rows": records}, ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (root / "catalog.js").write_text("window.motionCatalog=" + body + ";\n")
    print(json.dumps(summary["all"]["counts"]), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--count", type=int, default=1500)
    p.add_argument("--require-master", action="store_true")
    opts = p.parse_args()
    inspect(opts.root, opts.count, opts.require_master)
