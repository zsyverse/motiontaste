"""Collect the 2,527-trajectory four-tool collection and the single-turn LoRA pilot.

Run directly to merge these measurements into an existing snapshot without
recomputing the historical audit: python3 -B paper/gen/wide.py
"""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER.parent / "reports/sft_deepseek_20261220"
TRIAL = PAPER.parent / "reports/singleturn_20261220"
EXPLICIT = ("failed", "reject", "tool_error")
PANELS = {"draft-first": "scenes/pair-1-0.jpg", "draft-final": "scenes/pair-1-1.jpg"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def trajectories(summary):
    """Recount every reply so that the step labels, not the summary, carry the claim."""
    path = DATA / "release/agent/train.jsonl"
    require(digest(path) == summary["sha256"], "Trajectory file differs from its summary")
    masks, stages, lost_stages = Counter(), Counter(), Counter()
    rows = replies = affected = lost = recoveries = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            turns = json.loads(line)["turns"]
            rows += 1
            replies += len(turns)
            bad = [t["ignore"] in EXPLICIT for t in turns]
            kept = [t for t in turns if t["ignore"] is None]
            masks.update(t["ignore"] for t in turns if t["ignore"])
            stages.update(t["stage"] for t in kept)
            if any(bad):
                affected += 1
                lost += len(kept)
                lost_stages.update(t["stage"] for t in kept)
            recoveries += sum(
                bad[j - 1] and turns[j]["ignore"] is None and turns[j]["verdict"] == "accept"
                for j in range(1, len(turns))
            )
    supervised = sum(stages.values())
    require(
        rows == summary["rows"]
        and replies == summary["turns"]
        and supervised == summary["supervised"]
        and dict(masks) == summary["masks"],
        "Step labels disagree with the release summary",
    )
    explicit = sum(masks[k] for k in EXPLICIT)
    return {
        "train": rows,
        "replies": replies,
        "supervised": supervised,
        "failed": masks["failed"],
        "reject": masks["reject"],
        "toolError": masks["tool_error"],
        "review": masks["review"],
        "noReasoning": masks["missing_reasoning"],
        "long": masks["long"],
        "unusable": masks["missing_reasoning"] + masks["long"],
        "explicit": explicit,
        "explicitRate": 100 * explicit / replies,
        "affected": affected,
        "affectedRate": 100 * affected / rows,
        "lost": lost,
        "lostRate": 100 * lost / supervised,
        "kept": supervised - lost,
        "intact": rows - affected,
        "keptRepairs": stages["repair"] - lost_stages["repair"],
        "recoveries": recoveries,
        "repairs": stages["repair"],
        "lostRepairs": lost_stages["repair"],
        "lostRepairRate": 100 * lost_stages["repair"] / stages["repair"],
        "segments": stages["segment"] + stages["plan_with_code"],
        "lostSegments": lost_stages["segment"] + lost_stages["plan_with_code"],
        "views": stages["view"],
        "targets": summary["targets"],
        "cot": summary["cot"],
        "cotRate": 100 * summary["cot"] / summary["targets"],
    }


def collection():
    summary = read(DATA / "release/summary.json")
    stats = trajectories(summary["agent"]["train"])
    split = summary["split"]["train"]
    single = summary["single"]["train"]
    stats.update(
        {
            "val": summary["agent"]["validation"]["rows"],
            "context": summary["context"],
            "en": split["language"]["en"],
            "zh": split["language"]["zh"],
            "single.rows": single["rows"],
            "single.plan": single["modes"]["plan"],
            "single.scene": single["modes"]["scene"],
            "single.direct": single["modes"]["direct"],
            "single.targets": single["targets"],
        }
    )
    require(
        summary["teacher"] == "deepseek-flash" and single["videos"] == stats["train"],
        "Unexpected teacher or request count",
    )

    audit = read(DATA / "scenes/summary.json")
    drafts, shown = audit["groups"], audit["decisions"]["pp-v74-0188"]
    require(
        shown["status"] == "accept" and shown["result"] == "remove",
        "The illustrated first draft is no longer a technically accepted, flagged revision",
    )
    lineage = read(DATA / "scenes/lineage.json")["counts"]
    same, edited = drafts["unchanged"], drafts["replayed"]
    require(
        sum(same.values()) == lineage["unchanged"]
        and sum(drafts["all"].values()) == sum(lineage.values()),
        "First-draft lineage differs from the review groups",
    )
    stats.update(
        {
            "draft.total": sum(drafts["all"].values()),
            "draft.flawed": drafts["all"]["remove"],
            "draft.flawedRate": 100 * drafts["all"]["remove"] / sum(drafts["all"].values()),
            "draft.same": sum(same.values()),
            "draft.sameFlawed": same["remove"],
            "draft.sameRate": 100 * same["remove"] / sum(same.values()),
            "draft.edited": sum(edited.values()),
            "draft.editedFlawed": edited["remove"],
            "draft.editedRate": 100 * edited["remove"] / sum(edited.values()),
        }
    )

    chosen = read(DATA / "episodes/selection/selection.json")
    review, moves = chosen["stats"]["final"], chosen["stats"]["transitions"]
    require(
        chosen["inputs"]["scenes/summary.json"] == digest(DATA / "scenes/summary.json")
        and moves["edited/remove/keep"] + moves["edited/remove/remove"] == edited["remove"]
        and len(chosen["include"]["train"]) == chosen["stats"]["train"]["rows"]
        and len(chosen["include"]["repair"]) == chosen["stats"]["repair"]["rows"],
        "Episode selection no longer matches the first-draft review",
    )
    visual = sum(1 for _ in (DATA / "episodes/visual/edits.jsonl").open())
    stats.update(
        {
            "draft.repaired": moves["edited/remove/keep"],
            "draft.unrepaired": moves["edited/remove/remove"],
            "final.keep": review["keep"],
            "final.flawed": review["remove"],
            "final.unavailable": review["unavailable"],
            "agent.rows": chosen["stats"]["train"]["rows"],
            "agent.supervised": chosen["stats"]["train"]["supervised"],
            "agent.targets": chosen["stats"]["train"]["targets"],
            "repair.rows": chosen["stats"]["repair"]["rows"],
            "repair.supervised": chosen["stats"]["repair"]["supervised"],
            "repair.targets": chosen["stats"]["repair"]["targets"],
            "repair.visual": visual,
        }
    )

    clean = read(DATA / "clean/summary.json")["single"]["train"]
    stats.update(
        {
            "clean.rows": clean["rows"],
            "clean.videos": clean["videos"],
            "clean.plan": clean["modes"]["plan"],
            "clean.scene": clean["modes"]["scene"],
            "clean.direct": clean["modes"]["direct"],
            "clean.targets": clean["targets"],
            "clean.cot": clean["cot"],
        }
    )
    files = [
        DATA / name
        for name in (
            "release/summary.json",
            "scenes/summary.json",
            "scenes/lineage.json",
            "episodes/selection/selection.json",
            "episodes/visual/edits.jsonl",
            "clean/summary.json",
        )
    ]
    return {"wide." + k: v for k, v in stats.items()}, files


def trial():
    result = read(TRIAL / "comparison.json")
    protocol = read(TRIAL / "protocol.json")
    require(
        result["protocol"] == digest(TRIAL / "protocol.json")
        and protocol["base"] == "Qwen3.5-9B"
        and protocol["dtype"] == "bf16"
        and len({v["validation_sha256"] for v in result["validation"].values()}) == 1,
        "Single-turn trial records are inconsistent",
    )
    stats = {
        "rank": protocol["lora"]["rank"],
        "alpha": protocol["lora"]["alpha"],
        "seed": protocol["seed"],
        "briefs": len(protocol["generation"]["briefs"]),
        "given": len(protocol["generation"]["given_plan"]),
        "briefCap": protocol["generation"]["max_new_tokens"]["scene"],
        "givenCap": protocol["generation"]["max_new_tokens"]["given_plan"],
    }
    for name, run in result["training"].items():
        for field in ("rows", "videos", "targets", "cot", "updates"):
            stats[f"{name}.{field}"] = run[field]
    for name, score in result["validation"].items():
        for part in ("plan", "scene", "all"):
            stats[f"{name}.{part}"] = score[part]["nll"]
    whole = result["validation"]["base"]
    stats.update(
        {
            "val.rows": whole["all"]["count"],
            "val.plan": whole["plan"]["count"],
            "val.scene": whole["scene"]["count"],
            "val.targets": whole["all"]["targets"],
        }
    )
    for name, pairs in result["paired"].items():
        for other, pair in pairs.items():
            key = f"{name}.vs.{other}"
            require(pair["subjects"] == result["paired"]["mixed"]["base"]["subjects"], key)
            stats[key + ".mean"] = pair["change"]
            stats[key + ".low"] = pair["lower"]
            stats[key + ".high"] = pair["upper"]
            stats[key + ".lower"] = pair["lower_loss"]
    stats["val.videos"] = result["paired"]["mixed"]["base"]["subjects"]
    for key, group in result["samples"].items():
        model, _, mode = key.partition("-")
        require(group["attempted"] == stats["given" if mode == "given" else "briefs"], key)
        stats[f"{model}.{mode}.pass"] = group["accepted"]
        stats[f"{model}.{mode}.length"] = group["counts"].get("length", 0)
        stats[f"{model}.{mode}.open"] = sum(case["cot"] is None for case in group["cases"])

    first = read(TRIAL / "first-writes-596321b1974abeba.json")
    require(first["rows"] == stats["code.rows"], "Scene audit covers a different training file")
    decisions = first["decisions"].values()
    stats["code.audited.flawed"] = first["counts"]["all"]["remove"]
    require(
        stats["code.audited.flawed"] == sum(d["result"] == "remove" for d in decisions)
        and len(first["decisions"]) == first["rows"],
        "Scene audit counts disagree with its decisions",
    )
    files = [
        TRIAL / "comparison.json",
        TRIAL / "protocol.json",
        TRIAL / "first-writes-596321b1974abeba.json",
    ]
    return {"st." + k: v for k, v in stats.items()}, files


def frames():
    """Copy the first-draft and delivered frames of one recorded training trajectory."""
    panels = {}
    for name, source in PANELS.items():
        target = PAPER / "figs" / (name + ".jpeg")
        if not target.exists() or digest(target) != digest(DATA / source):
            shutil.copyfile(DATA / source, target)
        panels[name] = {"sha256": digest(target), "source": source}
    return panels


def measure():
    metrics, files = collection()
    extra, more = trial()
    metrics.update(extra)
    root = PAPER.parent / "reports"
    sources = {"wide-" + "-".join(p.relative_to(root).parts): digest(p) for p in files + more}
    return metrics, sources, frames()


def main():
    path = PAPER / "generated/evidence.json"
    snapshot = read(path)
    metrics, sources, panels = measure()
    snapshot["metrics"].update(metrics)
    snapshot["sources"].update(sources)
    snapshot["frames"].update(panels)
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"Merged {len(metrics)} measurements and {len(panels)} frames")


if __name__ == "__main__":
    main()
