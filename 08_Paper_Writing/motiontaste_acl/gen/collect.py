"""Build one bilingual evidence snapshot from the verified, local experiment reports."""

import hashlib
import json
import shutil
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
BATCH = PAPER.parent / "video_pipeline/motion200"
REPORTS = BATCH / "posttraining"
SNAPSHOT = PAPER / "generated"
FIGURES = PAPER / "figs"
MODELS = ("base", "archive", "short")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, contents):
    if path.is_file() and path.read_text() == contents:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(contents, encoding="utf-8")
    tmp.replace(path)


def measured_inputs():
    study = read(REPORTS / "study.json")
    sources = read(REPORTS / "audit_files.json") | study["experiment_inputs"]
    for name, digest in sources.items():
        check(
            Path(name).name == name and sha(REPORTS / name) == digest,
            f"{name} changed. Run python3 -B video_pipeline verify first.",
        )
    sources["study.json"] = sha(REPORTS / "study.json")
    panels = {}
    for name, ref in study["panels"].items():
        src = (BATCH / ref["file"]).resolve()
        check(src.is_relative_to(BATCH / "videos") and sha(src) == ref["sha256"], "Frame drift")
        dest = FIGURES / (name + ".jpeg")
        if not dest.exists() or sha(dest) != ref["sha256"]:
            shutil.copyfile(src, dest)
        panels[name] = {k: ref[k] for k in ("sha256", "step", "frame", "line")}
    return study, sources, panels


def values(study):
    summary = read(REPORTS / "summary.json")
    catalog = read(REPORTS / "catalog.json")
    curriculum = read(REPORTS / "curriculum.json")
    val = read(REPORTS / "validation.json")
    old = read(REPORTS / "archive.json")
    live = read(REPORTS / "rollouts.json")
    counts = read(REPORTS / "screening.json")
    data = {}

    def put(prefix, mapping):
        for k, v in mapping.items():
            if type(v) in (int, float):
                data[prefix + "." + k] = v

    put("pool", catalog)
    put("split", catalog["splits"])
    put("probe", live["fixed_states"])
    put("checks", summary["checks"])
    review = summary["review"]
    put("review", review)
    (slack,) = review["read_time_slack"]
    (minimum,) = review["min_samples"]
    data["checkRate"] = 100 * slack
    data["checkMinimum"] = minimum
    data["lowered"] = len(review["lowered_lines"])
    data["loweredCore"] = review["lowered_by_policy"].get("core", 0)
    accepted = [review["final_text"][part] for part in ("train", "val")]
    for field in ("items", "below_nominal_movies", "below_nominal_items", "without_required_text"):
        data["reading." + field] = sum(group[field] for group in accepted)
    put("batch", study["teacher"])
    put("mode", study["teacher"]["modes"])
    put("duration", study["teacher"]["duration"])
    put("final", summary["original_outcomes"])
    put("train", summary["train"])
    put("val", summary["val"])
    put("skipped", summary["skipped"])
    put("screen", counts)
    put("affected", counts["affected"])
    put("bad", counts["failures"])
    put("legacy", old["checks"])
    put("old", old)
    put("settings", live["settings"])
    put("teacher", summary["original_settings"])
    put("follow", curriculum["after_failure_or_rejection"]["outcomes"])
    put("follow", curriculum["after_failure_or_rejection"])
    data.update(
        {
            "seen": study["benchmark_exposure"],
            "common": len(val["common_tasks"]),
            "unshared": len(val["common_tasks"]) - len(val["related"]),
            "draws": val["bootstrap_draws"],
            "resampleSeed": val["seed"],
            "longRaw": summary["long_raw"]["rows"],
            "threshold": summary["long_threshold"],
            "complete": len(curriculum["all_steps_retained"]),
            "skippedTotal": sum(summary["skipped"].values()),
            "holdout": len(read(BATCH / "retrain_v3/holdout.json")),
            "beforeAssets": curriculum["before_asset_isolation"]["rows"],
            "assetGroups": len(catalog["media"]["shared_image_groups"]),
            "cases": len(live["models"]["qwen-base"]["tasks"]),
            "runs": sum(len(r["tasks"]) for r in live["models"].values()),
        }
    )
    for group in ("train", "val"):
        put("old." + group, old[group])
        put("old." + group, old[group]["outcomes"])
        put(group, summary[group]["outcomes"])
    for key, group in counts["by_verdict"].items():
        put("result." + key, group)
    for key, group in counts["policies"].items():
        put("policy." + key, group)
        put("stage." + key, group["stage"])
    for key, group in summary["policy"].items():
        put("mask." + key, group)
    for key, group in counts["role_policy"].items():
        put("role." + key, group)
        data["role." + key + ".total"] = sum(group.values())
    for key, group in curriculum["views"].items():
        put(key, group)
        put(key, group["stage"])
    for name in ("archive", "short"):
        run = val[name]
        put("fit." + name, run["training"])
        put("fit." + name, run["training"]["supervision"]["train"])
        for tag, group in run["groups"].items():
            prefix = name + "." + tag
            put(prefix, group)
            for metric, short in (("nll", "all"), ("post_cot_nll", "action"), ("cot_nll", "thought")):
                z = group[metric]
                put(prefix + "." + short, z)
                for k, v in z.items():
                    if isinstance(v, dict):
                        put(prefix + "." + short + "." + k, v)
    for name in MODELS:
        r = live["models"]["qwen-" + name]
        put("probe." + name, live["fixed_states"]["models"]["qwen-" + name]["totals"])
        put("run." + name, r["totals"])
        put("run." + name, r["stops"])
        put("edit." + name, r["edits"])
        diagnostics = r["edit_diagnostics"]
        put("history." + name, diagnostics)
        put("miss." + name, diagnostics["missing_details"])
        sizes = diagnostics["by_batch_size"]
        put("large." + name, sizes["four_plus"])
        for field in ("edits", "saved"):
            data["small." + name + "." + field] = sizes["one"][field] + sizes["two_or_three"][field]
        data["edit." + name + ".total"] = sum(r["edits"].values())
        data["run." + name + ".rate"] = 100 * r["totals"]["steps"] / r["totals"]["calls"]
    data["oldBad"] = data["old.train.failed"] + data["old.train.reject"]
    data["oldBadRate"] = 100 * data["oldBad"] / data["old.train.rows"]
    data["lost"] = data["affected.rows"] - data["bad.rows"]
    data["lostNonflagged"] = data["lost"] - counts["affected"]["outcomes"]["review"]
    data["badAction"] = data["bad.target_tokens"] - data["bad.supervised_cot"]
    data["failedRate"] = 100 * data["bad.rows"] / data["train.rows"]
    data["taskRate"] = 100 * data["bad.tasks"] / data["train.tasks"]
    data["tokenRate"] = 100 * data["bad.target_tokens"] / data["train.target_tokens"]
    data["coreRate"] = 100 * data["mask.core.target_tokens"] / data["train.target_tokens"]
    data["shareThought"] = 100 * data["train.supervised_cot"] / data["train.target_tokens"]
    data["segRate"] = 100 * data["role.segment.core"] / data["role.segment.total"]
    data["finishRate"] = 100 * data["role.finish.core"] / data["role.finish.total"]
    data["valBad"] = data["val.failed"] + data["val.reject"]
    data["deltaFailed"] = 100 * (
        1 - data["short.failed.action.short"] / data["short.failed.action.base"]
    )
    data["oldUnknown"] = old["train"]["outcomes"].get("unknown", 0)
    return data


def main():
    SNAPSHOT.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    study, sources, panels = measured_inputs()
    metrics = values(study)
    from view_pilot import measure

    extra, receipts, figures = measure()
    metrics.update(extra)
    sources.update(receipts)
    panels.update(figures)
    from wide import measure as wide

    extra, receipts, figures = wide()
    metrics.update(extra)
    sources.update(receipts)
    panels.update(figures)
    from rl import measure as rl

    extra, receipts = rl()
    metrics.update(extra)
    sources.update(receipts)
    from bench import measure as bench

    extra, receipts = bench(metrics["split.benchmark_400"])
    metrics.update(extra)
    sources.update(receipts)
    result ={"sources": sources, "frames": panels, "metrics": metrics}
    write(
        SNAPSHOT / "evidence.json", json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(f"Collected {len(metrics)} measurements and {len(panels)} source frames")


if __name__ == "__main__":
    main()
