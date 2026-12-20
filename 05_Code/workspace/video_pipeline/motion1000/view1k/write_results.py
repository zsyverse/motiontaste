"""Build a local report from stored experiment evidence. No model or network access."""

import argparse
import json
import math
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from posttraining.files import require

from .challenge import BUDGET, CLOSED, WRITES
from .pack import read, sha
from .rollout import MAX_REPLY, STEPS, TOTAL


def bootstrap(base, tuned, pairs):
    """Resample entire paired videos, maintaining the label-weighted estimand."""
    require(
        [r["task"] for r in base] == [r["task"] for r in tuned] and len(base) == 50,
        "Mismatched evaluation",
    )
    rng = random.Random(1217)
    ids = range(len(base))
    result = {}
    for key in ("nll", "cot_nll", "post_cot_nll"):

        def weight(r, key=key):
            return {"nll": r["targets"], "cot_nll": r["cot"], "post_cot_nll": r["targets"] - r["cot"]}[
                key
            ]

        a = [r[key] * weight(r) for r in base]
        b = [r[key] * weight(r) for r in tuned]
        require(
            all(weight(x) == weight(y) for x, y in zip(base, tuned, strict=True)), "Changed label count"
        )
        denom = sum(map(weight, base))
        require(
            all(math.isfinite(n) and n > 0 for n in a + b)
            and math.isclose(sum(a) / denom, pairs["base"][key], rel_tol=1e-9)
            and math.isclose(sum(b) / denom, pairs["lora"][key], rel_tol=1e-9)
            and sum(x > y for x, y in zip(a, b, strict=True)) == pairs["improved_videos"][key],
            "Per-video metrics disagree with the reported aggregate",
        )

        def reduction(sample, a=a, b=b):
            return (1 - sum(b[i] for i in sample) / sum(a[i] for i in sample)) * 100

        require(
            math.isclose(reduction(ids), pairs["relative_drop_pct"][key], abs_tol=1e-7),
            "Bad paired result",
        )
        dist = sorted(reduction(rng.choices(ids, k=len(base))) for _ in range(5000))
        result[key] = [dist[125], dist[4874]]
    return result


def checked_sample(root, train):
    """Reproduce the balanced, exploratory preview sample without changing any masks."""
    review = read(root / "verification/visual_review.json")
    data = (root / "catalog.js").read_text().removeprefix("window.motionCatalog=").rstrip(";\n")
    rows = json.loads(data)["rows"][:500]
    require([r["id"] for r in rows] == train["tasks"], "Changed training order")
    salt = "motiontaste/audit/20261220/"
    selected = {}
    for r in sorted(rows, key=lambda x: sha256((salt + x["id"]).encode()).hexdigest()):
        key = (r["language"], r["aspect"], any("edit" in a for a in r["actions"]))
        selected.setdefault(key, r["i"])
    require(
        review["salt"] == salt
        and len(selected) == len(review["rows"]) == 12
        and set(selected.values()) == {n["ordinal"] for n in review["rows"]},
        "Visual review sample changed",
    )
    for item in review["rows"]:
        n = item["ordinal"]
        require(
            rows[n - 1]["id"] == item["task"]
            and 0 <= item["frame"] < rows[n - 1]["frames"]
            and sha(root / f"gallery/{n:04d}/preview.mp4") == item["preview_sha256"],
            "Visual review refers to a different clip",
        )
    return review["rows"]


def verify_delivery(root, summary, cohorts, info):
    """Bind the published counts to the same archives as the trainer and evaluator."""
    counts = summary["all"]["counts"]
    v = root / "verification"
    if (v / "visual_review.json").exists():
        info["visual"] = checked_sample(root, cohorts["train"])
    teacher = v / "full500/teacher_reference/challenge.json"
    if teacher.is_file():
        rows = read(teacher)
        require(
            [x["task"] for x in rows] == [cohorts["heldout"]["tasks"][n - 501] for n in WRITES]
            and all(x["stage_pass"] for x in rows),
            "The reference code replay differs from the fixed test",
        )
        info["reference_writes"] = len(rows)
    if "master" in info:
        master = info["master"]
        require(
            summary["verified"]["master"]
            and master["sha256"] == sha(root / "trajectories.jsonl")
            and all(counts[k] == master[k] for k in ("videos", "frames", "turns"))
            and counts["images"] == master["image_references"]
            and counts["supervised"] == master["supervised_turns"]
            and summary["verified"]["sources"] == master["sources"],
            "Published catalogue differs from approved training archives",
        )
        inventory = root / "receipts/SHA256SUMS"
        sums = {Path(line.split("  ", 1)[1]): line[:64] for line in inventory.read_text().splitlines()}
        originals = {}
        for path in sorted((root / "videos").glob("*/out/final.mp4")):
            rel = path.relative_to(root)
            require(sha(path) == sums[rel], "Local MP4 mismatch")
            originals[rel.parts[1]] = rel.as_posix()
        info["originals"] = originals
        if (v / "archive.json").is_file():
            archive = read(v / "archive.json")
            require(
                archive["manifest"] == master["sha256"] == sums[Path("trajectories.jsonl")]
                and archive["videos"] == counts["videos"]
                and archive["files_including_checksums"] == len(sums) + 1
                and archive["sums_sha256"] == sha(inventory)
                and (root / "receipts" / (archive["archive"] + ".sha256")).read_text().split()
                == [archive["archive_sha256"], archive["archive"]],
                "Delivery receipt mismatch",
            )
            info["archive"] = archive
    if "billing" in info:
        bill, record = info["billing"], info["ledger"]
        cost = sum(bill[x + "_micro_cny"] for x in ("probe", "included", "excluded"))
        require(
            record["completed"] == bill["attempts"]
            and record["eligible"] == bill["qualified"] == counts["videos"]
            and not (record["in_progress"] or record["unsettled"] or bill["pending"])
            and record["calls_including_probes"] == bill["calls"]
            and cost == bill["estimated_micro_cny"] == round(record["estimated_cny"] * 1e6)
            and cost < 200_000_000,
            "Acquisition ledger differs from catalogue",
        )
    if "step_pack" in info:
        split = read(v / "steps/split.json")
        order = read(v / "steps/chronology.json")
        require(
            order
            == {
                "trained_500": cohorts["train"]["tasks"],
                "validation_50": cohorts["heldout"]["tasks"],
                "later_950": cohorts["unused"]["tasks"],
            }
            and set(split["val"]) == set(order["validation_50"])
            and set(split["train"]) == set(order["trained_500"] + order["later_950"]),
            "Split mismatch between single-action and whole-video exports",
        )
        parts = info["step_pack"]["splits"]
        for dst, src in (("rows", "supervised"), ("cot", "cot"), ("targets", "targets")):
            require(
                parts["val"][dst] == summary["heldout"]["counts"][src]
                and parts["train"][dst] + parts["val"][dst] == counts[src],
                "Different positive labels in step and video exports",
            )
        info["curriculum"] = {
            k: len(indices) for k, indices in read(v / "steps/curriculum.json").items()
        }


def check_session(folder, variant, scores, challenge, offset, max_steps=STEPS):
    """Match both machine logs and record the two prompts shared by the models."""
    info = read(folder / "session.json")
    events = info["events"]
    digests = [e["digest"] for e in events if "digest" in e]
    rounds = max(len(x["actions"]) for x in scores) - offset + int(bool(challenge))
    require(
        info["variant"] == variant
        and events[0]["job"] == info["job"]
        and [e["number"] for e in events if "digest" in e] == list(range(1, rounds + 1))
        and events[-1] == {"rounds": rounds}
        and 1 <= rounds <= max_steps + int(bool(challenge))
        and [e["variant"] for e in events if e.get("phase") == "model_ready"] == [variant],
        "Incomplete inference session",
    )
    actual = [e for e in events if "step" in e]
    expected = []
    for trial in scores:
        actions = trial["actions"]
        require(
            [a["step"] for a in actions] == list(range(1, len(actions) + 1))
            and offset < len(actions) <= offset + max_steps
            and sum(a["output"] for a in actions) <= TOTAL
            and all(0 <= a["output"] <= MAX_REPLY for a in actions)
            and (trial["stop"] != "step_limit" or len(actions) == offset + max_steps)
            and trial["accepted"] == (trial["stop"] == "accept"),
            "Invalid rollout length or completion",
        )
        for a in actions[offset:]:
            final = a is actions[-1] and trial["stop"] != "step_limit"
            expected.append(
                {
                    "step": a["step"],
                    "task": trial["task"],
                    "tokens": a["output"],
                    "cot": a["cot"],
                    "tools": a.get("tools"),
                    "result": trial["stop"] if final else a["verdict"],
                }
            )
    require(actual == sorted(expected, key=lambda x: x["step"]), "Incomplete step log")
    if challenge:
        require(
            [e for e in events if e.get("phase") == "code_write"]
            == [{"phase": "code_write", "tasks": [x["task"] for x in challenge], "budget": BUDGET}]
            and [e for e in events if e.get("phase") == "code_score"]
            == [
                {
                    "phase": "code_score",
                    "task": x["task"],
                    "verdict": x["verdict"],
                    "passed": x["stage_pass"],
                }
                for x in challenge
            ]
            and all(0 <= x["tokens"] <= BUDGET for x in challenge),
            "Incomplete code-generation log",
        )
        return {"initial": digests[0], "given_plan": digests[-1]}
    return {"continuation": digests[0]}


def check_previews(folder, checks):
    for item in checks:
        for preview in item.get("previews", []):
            name = preview["snap"]
            require(
                Path(name).name == name
                and name.lower().endswith((".jpg", ".jpeg", ".png"))
                and sha(folder / name) == preview["sha256"],
                "Missing or changed student preview",
            )


def check_generation(folder, variant, scores, challenge, offset=0):
    """Compare recorded GPU lengths to renderer receipts, then verify submitted media."""
    record = read(folder / "replies.json")
    feedback = read(folder / "feedback.json")
    require(record["variant"] == variant, "Wrong inference variant")
    replies = list(record["responses"])

    def take(tid, proof):
        item = next(r for r in replies if r["task"] == tid)
        replies.remove(item)
        require(
            item["input"] == proof["input"]
            and item["output"] == proof.get("tokens", proof.get("output"))
            and item["stopped"] == proof["stopped"]
            and item["cot"] == proof["cot"],
            "Mismatch between student and renderer",
        )
        if item.get("issue"):
            proof["issue"] = item["issue"]
        return item

    for trial in scores:
        tid = trial["task"]
        require(trial == read(folder / tid / "result.json"), "Closed-loop result changed")
        notes = {x["step"]: x["items"] for x in feedback[tid]}
        for action in trial["actions"]:
            if action["step"] > offset:
                take(tid, action)
            if action.get("tools"):
                items = notes.pop(action["step"])
                require([x["tool"] for x in items] == action["tools"], "Mismatched tool feedback")
                check_previews(folder / tid / "trace/snaps", items)
                action["checks"] = items
        require(not notes, "Unpaired tool response")
        trial["files"] = [
            path.relative_to(folder / tid).as_posix()
            for path in [
                folder / tid / "video_plan.json",
                folder / tid / "src/Shared.tsx",
                *sorted((folder / tid / "src").glob("Segment_*.tsx")),
            ]
            if path.is_file()
        ]
        if trial["accepted"]:
            media = folder / tid / "out/final.mp4"
            require(
                trial["stop"] == "accept"
                and trial["actions"][-1]["verdict"] == "finish"
                and read(media.with_name("quality_gate.json"))["verdict"] == "accept"
                and sha(media) == trial["video_sha256"],
                "Missing or changed student video",
            )
            trial["file"] = media.relative_to(folder.parents[2]).as_posix()
    replay = folder / "write_feedback.json"
    details = {x["task"]: x for x in read(replay)} if replay.exists() else {}
    if replay.exists():
        require(set(details) == {x["task"] for x in challenge if x["parsed"]}, "Incomplete code replay")
    for row in challenge:
        item = take(row["task"], row)
        if row["task"] in details:
            check = details[row["task"]]
            require(
                check["action_sha256"] == item["action_sha256"]
                and check["stage_pass"] == row["stage_pass"]
                and check["verdict"] == row["verdict"],
                "Changed code or result on replay",
            )
            row["checks"] = check["checks"]
            check_previews(folder / "write_snaps" / row["task"], row["checks"])
        if row["thinking"]:
            saved = read(folder / "code_writes" / (row["task"] + ".json"))
            require(
                sha256(saved["action"].encode()).hexdigest() == item["action_sha256"],
                "Different generated code",
            )
    require(not replies, "Unpaired student responses")


def check_continuation(folder, variant, scores):
    """Only extend step-limited trials. Keep all original outcomes in the denominator."""
    timed = [s for s in scores if s["stop"] == "step_limit"]
    extra = folder.parent / ("extended-" + variant)
    if timed and not (extra / "scores.json").exists():
        return None
    extended = []
    if timed:
        extended = read(extra / "scores.json")
        proof = read(extra / "continuation.json")
        require(
            proof["parent"] == variant + "-" + read(folder / "session.json")["job"]
            and proof["scores_sha256"] == sha(folder / "scores.json")
            and proof["steps"] == 2 * STEPS
            and proof["total"] == TOTAL
            and read(extra / "replies.json")["run"] == read(folder / "replies.json")["run"],
            "Changed continuation settings",
        )
        check_session(extra, variant, extended, [], STEPS)
        check_generation(extra, variant, extended, [], STEPS)
        for first, second, record in zip(timed, extended, proof["proofs"], strict=True):
            used = sum(x["output"] for x in first["actions"])
            images = [
                shot["sha256"]
                for action in first["actions"]
                for op in action["checks"]
                for shot in op.get("previews", [])
            ]
            require(
                first["task"] == second["task"] == record["task"]
                and record["images"] == images
                and second["actions"][:STEPS] == first["actions"]
                and record["spent"] == used
                and record["remaining"] == TOTAL - used,
                "Changed history or extra budget on continuation",
            )
    return {
        "continued": extended,
        "accepted": sum(s["accepted"] for s in scores + extended),
    }


def check_thought_cap(parent, closed):
    d = parent.parent / "probe-lora"
    if not (d / "probe.json").is_file():
        return None
    retry = read(d / "scores.json")
    receipt = read(d / "probe.json")
    main = read(parent / "session.json")
    original = next(e["digest"] for e in main["events"] if e.get("number") == 2)
    digests = check_session(d, "lora", retry, [], 1, max_steps=1)
    require(
        receipt["parent"] == "lora-" + main["job"]
        and receipt["scores_sha256"] == sha(parent / "scores.json")
        and receipt["request"] == original == digests["continuation"]
        and receipt["cap"] == 2048
        and receipt["max_output"] == MAX_REPLY,
        "The caption, plan or token budget changed in the capped probe",
    )
    check_generation(d, "lora", retry, [], 1)
    response = read(d / "replies.json")["responses"]
    forced = [
        trial["task"]
        for trial in retry
        if next(r["forced"] for r in response if r["task"] == trial["task"])
    ]
    require(forced == receipt["forced"], "Conflicting forced tokens")
    for old, new in zip(closed, retry, strict=True):
        original, limited = old["actions"][1], new["actions"][1]
        applied = new["task"] in forced
        require(
            len(new["actions"]) == 2
            and old["task"] == new["task"]
            and old["actions"][0] == new["actions"][0]
            and original["input"] == limited["input"]
            and limited["cot"] <= receipt["cap"]
            and (limited["cot"] == receipt["cap"] if applied else original == limited),
            "Changed planning or unconstrained output",
        )
    return {"cases": retry, "forced": forced, "limit": receipt["cap"]}


def render(root):
    v = root / "verification"
    training = v / "full500/train"
    hold = v / "full500/heldout"
    summary = read(v / "summary.json")
    previous = read(v / "dual40/updates.json")
    updates = read(training / "updates.json") if (training / "updates.json").is_file() else previous
    manifest = read(v / "dual40/train_manifest.json")
    cohorts = read(v / "cohorts.json")
    require(
        cohorts["train"] == manifest == read(training / "train_manifest.json"),
        "Local training set differs from JS2",
    )
    require(updates[: len(previous)] == previous, "Rewritten first updates")
    ids = [t["task"] for step in updates for t in step["videos"]]
    require(
        len(ids) == 2 * len(updates) == len(set(ids)) and set(ids) <= set(manifest["tasks"]),
        "Batch duplication",
    )
    require(
        all(
            j == x["step"]
            and len(x["videos"]) == 2
            and math.isclose(x["loss"], mean(t["loss"] for t in x["videos"]), abs_tol=1e-6)
            and all(math.isfinite(t["grad_before_clip"]) for t in x["videos"])
            for j, x in enumerate(updates, 1)
        ),
        "Invalid updates",
    )
    historical = read(v / "heldout/metrics.json")
    outcomes = read(v / "heldout/next_action_comparison.json")
    info = {
        "diagnostic": {
            "base": historical["base_nll"],
            "lora": historical["lora_nll"],
            "actions": {k: outcomes[k]["all"] for k in ("teacher", "base", "lora")},
        },
        "loss": [x["loss"] for x in updates],
        "initial_steps": len(previous),
        "training_set": {
            k: manifest[k]
            for k in ("videos", "targets", "cot", "length", "supervised", "turns", "peak", "images")
        },
        "bytes": sum(p.stat().st_size for p in (root / "qwen").glob("*.tar.gz")),
        "parts": len(list((root / "qwen").glob("*.tar.gz"))),
    }
    for key, file in (
        ("ledger", "ledger.json"),
        ("billing", "billing.json"),
        ("master", "master.json"),
        ("step_pack", "steps/verified.json"),
        ("host", "full500/host.json"),
        ("context", "context.json"),
    ):
        if (v / file).exists():
            info[key] = read(v / file)
    verify_delivery(root, summary, cohorts, info)
    if "context" in info:
        require(
            info["context"]["catalog_sha256"] == summary["verified"]["catalog_sha256"],
            "Old coverage table",
        )
    overlap = None
    if (v / "overlap.json").exists():
        overlap = read(v / "overlap.json")
        require(
            overlap["train"] == manifest["tasks"]
            and not set(overlap["heldout"]) & set(manifest["tasks"])
            and len(set(overlap["heldout"])) == 50
            and overlap["pairs"] == 25000,
            "Wrong overlap comparison",
        )
        info["overlap"] = overlap["metrics"]
    if (training / "complete.json").is_file():
        done = read(training / "complete.json")
        require(
            len(ids) == done["trained_videos"] == len(manifest["tasks"]) == 500
            and done["updates"] == len(updates) == 250
            and done["dataset_sha256"] == manifest["sha256"],
            "Unfinished training",
        )
        for key in ("cot", "targets", "turns", "supervised"):
            require(
                done[key] == sum(t[key] for x in updates for t in x["videos"]) == manifest[key], key
            )
        info["trained"] = done
        adapter = root / "Qwen3.5-9B-Video500-LoRA/adapter_model.safetensors"
        if adapter.exists():
            require(sha(adapter) == done["adapter_sha256"], "Bad local adapter")
            info["adapter"] = str(adapter.parent.relative_to(root))
    if (hold / "paired.json").exists():
        pairs = read(hold / "paired.json")
        require(
            pairs["adapter_sha256"] == info["trained"]["adapter_sha256"], "Wrong evaluation adapter"
        )
        require(
            pairs["targets"] == summary["heldout"]["counts"]["targets"], "Validation label mismatch"
        )
        info["paired"] = pairs
        plain, tuned = read(hold / "base.json"), read(hold / "lora.json")
        info["ci"] = bootstrap(plain, tuned, pairs)
        raw = read(hold / "manifest.json")
        require(raw == cohorts["heldout"], "Local validation set differs from JS2")
        require(
            {r["task"] for r in plain} == set(raw["tasks"])
            and all(
                sum(r[k] for r in plain) == raw[k]
                for k in ("length", "targets", "cot", "images", "turns")
            ),
            "Per-video evidence for the wrong tasks",
        )
        info["per_video"] = [
            {
                "ordinal": 501 + raw["tasks"].index(x["task"]),
                **{k: [x[k], y[k]] for k in ("nll", "cot_nll", "post_cot_nll")},
            }
            for x, y in zip(plain, tuned, strict=True)
        ]
        if overlap is not None:
            require(raw["tasks"] == overlap["heldout"], "Changed holdout order")
        require(
            set(raw["tasks"]).isdisjoint(manifest["tasks"]) and raw["videos"] == 50, "Held-out overlap"
        )
        info["free"] = {}
        for k in ("base", "lora"):
            d = v / "full500" / k
            if not (d / "challenge.json").exists():
                continue
            scores, challenge = read(d / "scores.json"), read(d / "challenge.json")
            for indices, rows in ((CLOSED, scores), (WRITES, challenge)):
                require(
                    [t["task"] for t in rows] == [raw["tasks"][n - 501] for n in indices],
                    "Free set mismatch",
                )
            prompts = check_session(d, k, scores, challenge, 0)
            check_generation(d, k, scores, challenge)
            info["free"][k] = {
                "input_digests": prompts,
                "extended": check_continuation(d, k, scores),
                "code": challenge,
                "closed": scores,
                "code_pass": sum(t["stage_pass"] for t in challenge),
                "accepted": sum(t["accepted"] for t in scores),
                "stops": dict(Counter(t["stop"] for t in scores)),
            }
        if len(info["free"]) == 2:
            first, second = (info["free"][k] for k in ("base", "lora"))
            info["write_probe"] = check_thought_cap(v / "full500/lora", second["closed"])
            require(
                first["input_digests"] == second["input_digests"]
                and all(
                    a["input"] == b["input"] for a, b in zip(first["code"], second["code"], strict=True)
                )
                and read(v / "full500/base/replies.json")["run"]
                == read(v / "full500/lora/replies.json")["run"],
                "Inputs or student implementation changed between models",
            )
    body = json.dumps(info, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (root / "results.js").write_text("window.motionEvidence=" + body.replace("<", r"\u003c") + ";\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    data = render(parser.parse_args().directory)
    print("Verified updates", len(data["loss"]), "paired evaluation", bool(data.get("paired")))
