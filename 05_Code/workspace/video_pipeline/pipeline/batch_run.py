"""批量运行：从提示词池取任务，逐条调用 pipeline.run_v1，汇总成功率、轮数与成本。

    # 抽样并运行（同名批次再次运行会跳过已完成的任务，失败的任务带 --resume 续跑）
    python3 -m pipeline.batch_run --batch batch_pilot10_en --sample 10 --language en --concurrency 2

    # 只重新汇总已有结果
    python3 -m pipeline.batch_run --batch batch_pilot10_en --summarize-only

每条任务一个子进程，项目目录为 <流水线目录>/<batch>/<task_id>/，日志在同目录的 run.log。
抽样结果写在 <batch>/manifest.jsonl，之后以它为准，不会重新抽。
"""

import argparse
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_POOL = ROOT_DIR.parent / "seed_sources" / "prompt_pool" / "pool.jsonl"
SPLIT_INDEX = ROOT_DIR.parent / "dataset" / "split_index.tsv"

# 抽样时按时长分层，保证短、中、长都有
DURATION_BUCKETS = [(0, 10), (10, 20), (20, 40), (40, 75)]


def _duration_s(task: dict[str, Any]) -> float:
    return task["canvas"]["durationInFrames"] / task["canvas"]["fps"]


def sample_tasks(pool_path: Path, n: int, language: str, seed: int, max_duration_s: float) -> list[dict[str, Any]]:
    """从池里抽 n 条不带图片素材的 T2V 任务：画幅按池内比例定配额，时长分层轮流取。"""
    rows = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # 测试集、验证集及与它们同来源的任务不能拿来试跑或生成训练数据（划分见 dataset/README.md）
    if SPLIT_INDEX.exists():
        held = {line.split("\t")[0] for line in SPLIT_INDEX.read_text(encoding="utf-8").splitlines()
                if line.split("\t")[1] in ("benchmark_400", "heldout_related", "val_holdout_500")}
        rows = [r for r in rows if r["task_id"] not in held]
    rows = [
        r for r in rows
        if r.get("mode") == "T2V" and not r.get("assets")
        and r["meta"].get("language") == language and _duration_s(r) <= max_duration_s
    ]
    rng = random.Random(seed)
    buckets = [[r for r in rows if lo <= _duration_s(r) < hi or (hi == DURATION_BUCKETS[-1][1] and _duration_s(r) == hi)]
               for lo, hi in DURATION_BUCKETS]
    for bucket in buckets:
        bucket.sort(key=lambda r: r["task_id"])
        rng.shuffle(bucket)
    # 画幅按池内比例定配额（最大余数法），再在各时长层里轮流取对应画幅的任务
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["meta"].get("aspect")] = counts.get(r["meta"].get("aspect"), 0) + 1
    exact = {a: n * c / len(rows) for a, c in counts.items()} if rows else {}
    quota = {a: int(v) for a, v in exact.items()}
    for a in sorted(exact, key=lambda a: exact[a] - quota[a], reverse=True)[: n - sum(quota.values())]:
        quota[a] += 1
    wanted = [a for a, q in sorted(quota.items(), key=lambda kv: -kv[1]) for _ in range(q)]
    rng.shuffle(wanted)

    picked: list[dict[str, Any]] = []
    for i, aspect in enumerate(wanted):
        order = buckets[i % len(buckets):] + buckets[: i % len(buckets)]
        for bucket in order:
            hit = next((r for r in bucket if r["meta"].get("aspect") == aspect), None)
            if hit is not None:
                bucket.remove(hit)
                picked.append(hit)
                break
    return picked


def run_task(task: dict[str, Any], batch_dir: Path, model: str, extra_args: list[str]) -> dict[str, Any]:
    project_dir = batch_dir / task["task_id"]
    summary_path = project_dir / "run_summary.json"
    if summary_path.exists():
        return {"task_id": task["task_id"], "status": "done", "skipped": True}

    project_dir.mkdir(parents=True, exist_ok=True)
    canvas = task["canvas"]
    cmd = [
        sys.executable, "-m", "pipeline.run_v1",
        "--prompt", task["prompt"],
        "--project-dir", str(project_dir),
        "--width", str(canvas["width"]), "--height", str(canvas["height"]), "--fps", str(canvas["fps"]),
        "--duration", str(max(1, round(_duration_s(task)))),
        "--model", model,
        *extra_args,
    ]
    # 上次留下了规划就续跑，只重做没完成的部分
    if (project_dir / "video_plan_v1.json").exists():
        cmd.append("--resume")

    t0 = time.time()
    with (project_dir / "run.log").open("a", encoding="utf-8") as log:
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT_DIR), stdout=log, stderr=subprocess.STDOUT, check=False)
    return {
        "task_id": task["task_id"],
        "status": "done" if proc.returncode == 0 and summary_path.exists() else "failed",
        "exit_code": proc.returncode,
        "wall_sec": round(time.time() - t0, 1),
        "skipped": False,
    }


def summarize(batch_dir: Path, manifest: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task in manifest:
        project_dir = batch_dir / task["task_id"]
        row: dict[str, Any] = {
            "task_id": task["task_id"],
            "aspect": task["meta"].get("aspect"),
            "target_s": round(_duration_s(task), 1),
            "detail": task["meta"].get("detail"),
            "status": "not_run",
        }
        log_path = project_dir / "run.log"
        if (project_dir / "run_summary.json").exists():
            s = json.loads((project_dir / "run_summary.json").read_text(encoding="utf-8"))
            reviews = s.get("review") or {}
            usage = s.get("llmUsage") or {}
            row.update(
                status="done",
                actual_s=s.get("durationS"),
                segments=s.get("segments"),
                elapsed_sec=s.get("elapsedSec"),
                coder_attempts=s.get("coderAttempts"),
                render_repaired=len(s.get("segmentsRenderRepaired") or []),
                review_rounds=[r.get("rounds") for r in reviews.values()],
                review_outcomes=[r.get("outcome") for r in reviews.values()],
                segments_edited=sum(1 for r in reviews.values() if r.get("edited")),
                layout_warnings=len(s.get("layoutWarnings") or []),
                text_warnings=len(s.get("warnings") or []),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                truncated_calls=usage.get("truncated_calls"),
            )
        elif log_path.exists():
            tail = [ln for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            row.update(status="failed", error=tail[-1][:300] if tail else "")
        rows.append(row)

    done = [r for r in rows if r["status"] == "done"]
    all_ok = [r for r in done if r["review_outcomes"] and all(o == "ok" for o in r["review_outcomes"])]
    report = {
        "batch": batch_dir.name,
        "tasks": len(rows),
        "done": len(done),
        "failed": sum(1 for r in rows if r["status"] == "failed"),
        "not_run": sum(1 for r in rows if r["status"] == "not_run"),
        "all_segments_review_ok": len(all_ok),
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in done) / len(done), 1) if done else None,
        "total_prompt_tokens": sum(r["prompt_tokens"] or 0 for r in done),
        "total_completion_tokens": sum(r["completion_tokens"] or 0 for r in done),
        "rows": rows,
    }
    (batch_dir / "batch_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch runner over the prompt pool")
    parser.add_argument("--batch", required=True, help="批次名，同时是流水线目录下的输出文件夹名")
    parser.add_argument("--pool", default=str(DEFAULT_POOL))
    parser.add_argument("--sample", type=int, default=10, help="首次运行时抽多少条")
    parser.add_argument("--language", default="en")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--max-duration", type=float, default=75.0, help="只抽目标时长不超过它的任务（秒）")
    parser.add_argument("--concurrency", type=int, default=2, help="同时跑几条（每条内部还会并行写各段并起浏览器）")
    parser.add_argument("--model", default="MiniMax-M4")
    parser.add_argument("--summarize-only", action="store_true")
    args, extra = parser.parse_known_args()  # 其余参数原样传给 run_v1，例如 --review-rounds 2

    batch_dir = ROOT_DIR / args.batch
    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = batch_dir / "manifest.jsonl"
    if manifest_path.exists():
        manifest = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        manifest = sample_tasks(Path(args.pool), args.sample, args.language, args.seed, args.max_duration)
        manifest_path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in manifest), encoding="utf-8")
    print(f"[batch] {batch_dir.name}: {len(manifest)} tasks", flush=True)

    if not args.summarize_only:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [pool.submit(run_task, task, batch_dir, args.model, extra) for task in manifest]
            for fut in as_completed(futs):
                res = fut.result()
                print(f"[batch] {res['task_id']}: {res['status']}" + (" (已完成，跳过)" if res.get("skipped") else f" in {res.get('wall_sec')}s"), flush=True)

    report = summarize(batch_dir, manifest)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
