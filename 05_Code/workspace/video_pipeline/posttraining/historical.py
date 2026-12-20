"""Validate the earlier CoT run without applying the newer teacher's trace format."""

from collections import Counter

from PIL import Image

from harness import context, feedback
from harness.results import decision_verdict

from .catalog import task_map
from .files import (
    ARCHIVE,
    BASELINE,
    PIPELINE,
    RUN,
    SHORT,
    local,
    read,
    records,
    require,
    sha,
    unique,
)
from .packing import check_target
from .traces import replay


def legacy_verdict(ops):
    # The archived compiler used the phrase below for a still incomplete workspace.
    normalized = [
        dict(op, result=op.get("result", "").replace("\nWrite in one batch:", "\nMissing files:"))
        for op in ops
    ]
    try:
        return decision_verdict(normalized)
    except ValueError:
        # Some early logs only retain the tail of a long check. Never infer ACCEPT.
        return "unknown"


def archived_steps():
    tasks = task_map(ARCHIVE / "tasks_200.jsonl")
    require(tasks == task_map(SHORT / "tasks_200.jsonl"), "Different teacher task manifests")
    results = {}
    checks = Counter()
    for tid, task in tasks.items():
        root = (ARCHIVE / "videos" / tid).resolve()
        require(
            root.parent in (ARCHIVE / "videos", PIPELINE / "pilot_three_5/videos") and root.name == tid,
            f"Unexpected archive reference: {tid}",
        )
        summary = read(root / "run_summary.json")
        require(summary["prompt"] == task["prompt"], f"{tid}: archive prompt mismatch")
        trace = root / "trace"
        turns = read(trace / "turns.json")
        require(len(turns) == summary["steps"], f"{tid}: archive step count")
        files = {}
        for i, step in enumerate(turns, 1):
            ops = step["ops"]
            for op in ops:
                if replay(files, op, check_hash=False):
                    checks["replayed_writes"] += 1
            outcome = legacy_verdict(ops)
            results[(tid, i)] = (outcome, "+".join(op["tool"] for op in ops), trace)
            checks["steps"] += 1
        require(feedback.digest(files) == feedback.fingerprint(root), f"{tid}: final source mismatch")
        checks["final_sources"] += 1
    return results, dict(checks)


def check_archive():
    """Verify actual fitted labels and image bytes. Preserve separately indexed legacy contexts."""
    steps, checks = archived_steps()
    source = BASELINE / "data"
    stats = read(source / "stats.json")
    split = read(source / "split.json")
    require(set(split["val"]) == set(read(RUN / "holdout.json")), "Earlier holdout differs")
    require(not set(split["train"]) & set(split["val"]), "Archive partition conflict")
    tok, template = context.resources()
    prompt = [{"role": "user", "content": "q"}]
    prefix = template.render(
        messages=prompt, tools=[], add_generation_prompt=True, enable_thinking=True
    )
    image_hashes = read(source / "images.json")
    images = {}
    for name, digest in image_hashes.items():
        path = local(ARCHIVE / "pack/images", name)
        require(sha(path) == digest, f"Corrupt archive image: {name}")
        with Image.open(path) as image:
            image.verify()
    outcomes = {}
    report = {"checks": checks, "image_files": len(image_hashes)}
    for part in ("train", "val"):
        name = "agent_" + part
        data = source / f"{name}.jsonl"
        require(sha(data) == stats[name]["sha256"], f"Archived pack changed: {part}")
        rows = unique(records(data), lambda row: (row["task"], row["step"]), name)
        require(
            len(rows) == stats[name]["rows"] and {k[0] for k in rows} == set(split[part]),
            f"Archived pack members changed: {part}",
        )
        images[part] = {image for r in rows.values() for image in r["images"]}
        require(images[part] <= image_hashes.keys(), "Unverified archive image")
        counts = Counter()
        labels = 0
        for key, row in rows.items():
            check_target(row)
            label, kind, trace = steps[key]
            require(kind == row["kind"], f"Archive kind mismatch: {key}")
            decision = read(trace / f"decisions/{row['step']:04d}.json")
            target = decision["target"]
            response = template.render(
                messages=prompt + [target], tools=[], add_generation_prompt=False, enable_thinking=True
            )
            require(prefix + row["answer"] == response, f"Archive action mismatch: {key}")
            ids = tok.encode(row["answer"], add_special_tokens=False).ids
            require(
                len(ids) == row["target_tokens"] and ids.count(tok.token_to_id("</think>")) == 1,
                f"Archive labels mismatch: {key}",
            )
            labels += ids.index(tok.token_to_id("</think>"))
            counts[label] += 1
            outcomes[key] = label
        logged = read(BASELINE / "results/agent/supervision.json")[part]
        require(
            labels == logged["cot_tokens"]
            and sum(r["target_tokens"] for r in rows.values()) == logged["labels"],
            f"Archived supervision mismatch: {part}",
        )
        report[part] = dict(
            tasks=len(split[part]),
            rows=len(rows),
            outcomes=dict(counts),
            legacy_inputs=sum(r["legacy"] for r in rows.values()),
            nonconsecutive_index=sum(row["index"] + 1 != row["step"] for row in rows.values()),
            unknown=[list(k) for k in rows if outcomes[k] == "unknown"],
        )
    require(images["train"] | images["val"] == image_hashes.keys(), "Archive image index mismatch")
    train_hashes = {image_hashes[i] for i in images["train"]}
    val_hashes = {image_hashes[i] for i in images["val"]}
    report["shared_image_hashes"] = len(train_hashes & val_hashes)
    return report, outcomes
