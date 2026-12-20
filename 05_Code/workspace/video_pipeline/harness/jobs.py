"""CLI settings and workspace selection. Importing this module starts no jobs."""

import argparse
import json
import math
import os
from pathlib import Path

from pipeline.contract import task_media

from . import context
from .task import ROOT


def _seconds(x: float) -> int | float:
    """整秒照旧写成整数；小数秒保留两位（30 fps 下换回帧数仍是原来的帧数）。"""
    return round(x) if abs(x - round(x)) < 1e-6 else round(x, 2)


def parser(studio):
    names = " / ".join(t["name"] for t in context.ACTIVE_TOOLS) if studio else "legacy harness"
    ap = argparse.ArgumentParser(description="MotionTaste · " + names)
    ap.add_argument("--prompt")
    ap.add_argument("--project-dir")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--duration", type=float, default=20)
    ap.add_argument(
        "--assets",
        help='带图片的题目（单条）：JSON 列表 [{"file": "assets/x.png", "width": 1200, "height": 800}]',
    )
    ap.add_argument(
        "--assets-root",
        default=str(ROOT.parent / "seed_sources/prompt_pool"),
        help="题目图片的根目录（file 相对它）",
    )
    ap.add_argument("--tasks")
    ap.add_argument("--batch-dir")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument(
        "--base-url",
        default=os.environ.get("HARNESS_BASE_URL"),
        help="默认：deepseek-* 走官方接口，其余走本机 vLLM",
    )
    ap.add_argument(
        "--reasoning-effort",
        choices=["minimal", "low", "medium", "high", "max"],
        help="传给服务端的思考强度，DeepSeek 紧凑模式默认 low",
    )
    ap.add_argument("--context-budget", type=int, help="Qwen 输入和输出总预算，默认 49152；0 为旧模式")
    ap.add_argument("--history-steps", type=int, help="仅回传最近 N 步及更早操作摘要，0 保留完整历史")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--max-images", type=int, default=4)
    ap.add_argument(
        "--max-tokens", type=int, help="单次回复上限，含思考；默认 deepseek-* 65536，其余 16384"
    )
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument(
        "--repetition-penalty", type=float, help="Qwen Studio 模式默认 1.10，设为 1.0 关闭重复惩罚"
    )
    ap.add_argument("--seed", type=int, help="Qwen 推理采样种子")
    ap.add_argument("--one-observation", action="store_true")
    ap.add_argument(
        "--retry-model-errors",
        action="store_true",
        help="续跑因模型服务报错且没有交付产物的任务，保留原报告",
    )
    ap.add_argument(
        "--reasoning-style",
        choices=["auto", "original", "short"],
        default="auto",
        help="新建 Studio DeepSeek low 任务默认用短思考软预算，续跑沿用原配置",
    )
    reasoning = ap.add_mutually_exclusive_group()
    reasoning.add_argument(
        "--thinking", dest="no_thinking", action="store_false", help="开启模型思考（默认）"
    )
    reasoning.add_argument("--no-thinking", action="store_true", help="关闭模型思考")
    ap.set_defaults(no_thinking=False)
    return ap


def prepare_jobs(argv, setup, *, studio):
    """Check arguments, resolve workspaces and skip completed runs."""
    ap = parser(studio)
    args = ap.parse_args(argv)
    if (
        bool(args.tasks) == bool(args.prompt)
        or (args.tasks and not args.batch_dir)
        or (args.prompt and not args.project_dir)
    ):
        ap.error("choose --tasks with --batch-dir or --prompt with --project-dir")
    if args.max_steps <= 0 or args.max_images < 0 or args.parallel <= 0:
        ap.error("max-steps and parallel must be positive, max-images must be nonnegative")
    if args.repetition_penalty is not None and not 0 < args.repetition_penalty <= 2:
        ap.error("--repetition-penalty must be in (0, 2]")
    if args.model.lower().startswith("qwen"):
        if args.repetition_penalty is None and studio:
            args.repetition_penalty = 1.10
    elif args.repetition_penalty is not None or args.seed is not None:
        ap.error("--repetition-penalty and --seed are supported for Qwen only")
    if args.context_budget is None:
        args.context_budget = 0 if args.history_steps == 0 else 49152
    if args.history_steps is None:
        args.history_steps = 4 if args.context_budget else 0
    if args.context_budget and (args.context_budget < 4096 or not args.history_steps):
        ap.error("compact mode requires --context-budget >= 4096 and --history-steps > 0")
    if args.max_tokens is not None and args.max_tokens <= 0:
        ap.error("--max-tokens must be positive")
    if args.history_steps < 0:
        ap.error("--history-steps must be nonnegative")
    ds = args.model.lower().startswith("deepseek")
    if args.reasoning_style == "short" and (args.no_thinking or not studio):
        ap.error("short reasoning requires thinking and a Studio harness")
    if args.no_thinking:
        args.reasoning_effort = None
    elif ds and args.context_budget and not args.reasoning_effort:
        args.reasoning_effort = "low"
    if args.context_budget:
        context.resources()
    args.base_url = args.base_url or (
        "https://api.deepseek.com/v1" if ds else "http://127.0.0.1:31064/v1,http://127.0.0.1:31067/v1"
    )
    if not any(u.strip() for u in args.base_url.split(",")):
        ap.error("--base-url must include an endpoint")
    args.max_tokens = args.max_tokens or (65536 if ds else 16384)
    args.api_key = (
        os.environ.get("HARNESS_API_KEY")
        or (os.environ.get("DEEPSEEK_API_KEY") if ds else None)
        or "EMPTY"
    )
    if args.tasks:
        jobs = []
        for line in Path(args.tasks).read_text().splitlines():
            if line.strip():
                t = json.loads(line)
                c = t["canvas"]
                if t["task_id"] in ("", ".", "..") or Path(t["task_id"]).name != t["task_id"]:
                    ap.error("task_id must be a single directory name")
                jobs.append(
                    (
                        Path(args.batch_dir) / t["task_id"],
                        t["prompt"],
                        c["width"],
                        c["height"],
                        _seconds(c["durationInFrames"] / c["fps"]),
                        task_media(t.get("assets")),
                    )
                )
    else:
        jobs = [
            (
                Path(args.project_dir),
                args.prompt,
                args.width,
                args.height,
                _seconds(args.duration),
                task_media(json.loads(args.assets) if args.assets else None),
            )
        ]
    if len({job[0].resolve() for job in jobs}) != len(jobs):
        ap.error("duplicate task directory in batch")
    todo = []
    for d, prompt, w, h, dur, media in jobs:
        d = d.resolve()
        if not math.isfinite(dur) or dur <= 0 or w <= 0 or h <= 0:
            ap.error("canvas dimensions and duration must be positive")
        if (d / "task.json").exists():
            old = json.loads((d / "task.json").read_text())
            if (
                old["prompt"],
                old["width"],
                old["height"],
                old["duration_s"],
                old.get("media") or [],
            ) != (prompt, w, h, dur, media):
                raise ValueError(f"{d}: task does not match this workspace. Choose another directory.")
        if (d / "run_summary.json").exists():
            prior = json.loads((d / "run_summary.json").read_text())
            if (
                not args.retry_model_errors
                or not str(prior.get("stop", "")).startswith("model_error:")
                or prior.get("accepted")
                or prior.get("rendered")
            ):
                print(f"{d.name}: already done, skipped")
                continue
            if not (d / "trace/context.json").is_file():
                raise ValueError(f"{d}: missing settings for safe continuation.")
        if len(media) > args.max_images:
            ap.error(f"{d.name} requires at least --max-images {len(media)} for its input assets.")
        if not (d / "trace/turns.json").exists() and not (d / "trace/context.json").exists():
            setup(d, prompt, w, h, dur, media, args.assets_root)
        todo.append(d)
    return args, todo
