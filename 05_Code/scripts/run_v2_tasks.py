#!/usr/bin/env python3
"""对一个任务文件逐条运行分阶段流水线 run_v2（run_v2 本身一次只跑一条）。

  python3 05_Code/scripts/run_v2_tasks.py --tasks <任务.jsonl> --batch-dir <批次目录名> [--model qwen3.5-9b]
        [--parallel 2] [--limit 20] [--render-rejected] [--dry-run]

- 只跑 T2V 和 I2V；V2C 任务跳过（run_v2 不接收参考视频）。
- 每条任务的工作区是 workspace/video_pipeline/<批次目录名>/<task_id>/，成片在其中的 out/final.mp4，
  评测脚本可以直接把 <批次目录> 当作 --videos。
- 已有 run_summary.json 的任务不重跑；中途失败的带 --resume 接着做。
- 任务时长按 durationInFrames / fps 四舍五入到整秒（run_v2 的 --duration 是整数）。
- 只把提示词、画布、图片交给流水线，不传核对项。
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VP = Path(__file__).resolve().parents[1] / "workspace" / "video_pipeline"


def command(task: dict, batch_dir: str, model: str, render_rejected: bool) -> list[str]:
    cv = task["canvas"]
    ws = VP / batch_dir / task["task_id"]
    cmd = [sys.executable, "-m", "pipeline.run_v2", "--prompt", task["prompt"],
           "--project-dir", f"{batch_dir}/{task['task_id']}",
           "--width", str(cv["width"]), "--height", str(cv["height"]),
           "--duration", str(max(1, round(cv["durationInFrames"] / cv["fps"]))), "--model", model]
    if task.get("assets"):
        cmd += ["--assets", json.dumps(task["assets"], ensure_ascii=False)]
    if render_rejected:
        cmd.append("--render-rejected")
    if ws.exists():
        cmd.append("--resume")
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--batch-dir", required=True, help="批次目录名，建在 workspace/video_pipeline/ 下")
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟测试用）")
    ap.add_argument("--render-rejected", action="store_true", help="验收没通过也渲染成片")
    ap.add_argument("--dry-run", action="store_true", help="只打印要跑的命令")
    a = ap.parse_args()

    tasks = [json.loads(line) for line in open(a.tasks, encoding="utf-8") if line.strip()]
    todo = [t for t in tasks if t.get("mode") != "V2C"]
    skipped_v2c = len(tasks) - len(todo)
    if a.limit:
        todo = todo[:a.limit]
    todo = [t for t in todo if not (VP / a.batch_dir / t["task_id"] / "run_summary.json").exists()]
    print(f"{len(tasks)} tasks in file, {skipped_v2c} V2C skipped, {len(todo)} to run", flush=True)

    def one(t: dict) -> tuple[str, int]:
        cmd = command(t, a.batch_dir, a.model, a.render_rejected)
        if a.dry_run:
            print(" ".join(cmd[:3]), t["task_id"], cmd[cmd.index("--width"):], flush=True)
            return t["task_id"], 0
        log = VP / a.batch_dir / f"{t['task_id']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:
            rc = subprocess.run(cmd, cwd=VP, stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"{t['task_id']} exit {rc}", flush=True)
        return t["task_id"], rc

    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        results = list(ex.map(one, todo))
    failed = [tid for tid, rc in results if rc]
    print(f"done: {len(results) - len(failed)} ok, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    main()
