"""Offline entry points. Never import a training launcher or model client here."""

import argparse
import os
import shutil
import subprocess
from importlib.util import find_spec
from pathlib import Path

from .files import PIPELINE, ROOT, IntegrityError, require


def doctor():
    missing = []
    for module in ("requests", "jinja2", "PIL", "tokenizers"):
        ready = find_spec(module) is not None
        if module == "tokenizers" and not ready:
            ready = (PIPELINE / ".cache/qwen_deps/tokenizers").is_dir()
        if not ready:
            missing.append(module)
    base = Path(os.environ.get("QWEN_BASE") or PIPELINE / ".cache/qwen9")
    for name in ("tokenizer.json", "chat_template.jinja"):
        if not (base / name).is_file():
            missing.append(name)
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            missing.append(name)
    require(not missing, "Missing offline dependencies: " + ", ".join(missing))
    from harness.context import resources

    tokenizer, _ = resources()
    require(tokenizer.token_to_id("</think>") is not None, "Wrong tokenizer")
    print("Offline checks ready. The local Qwen tokenizer and chat template are readable.")
    for exe in ("pdflatex", "xelatex", "bibtex", "pdftoppm", "node"):
        print(exe, shutil.which(exe) or "not found (optional)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -B video_pipeline",
        description="MotionTaste · 离线核验和四阶段全量后训练资料。不会调用模型、训练或渲染视频。",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="显示四阶段全量训练方案")
    commands.add_parser("doctor", help="检查本地依赖和 Qwen 分词器")
    commands.add_parser("catalog", help="检查全局划分、素材和历史题目使用")
    commands.add_parser("references", help="完整解码 V2C 参考素材，核对画幅表和重复文件")
    commands.add_parser("stages", help="验证筛选索引并刷新阶段统计")
    commands.add_parser("study", help="复核旧批次、两套 LoRA、验证损失和 12 条评测轨迹")
    commands.add_parser("review", help="重建本地复核网页，检查证据链接")
    for name, help_text in (
        ("audit", "检查任务、轨迹、媒体、训练行、阶段视图并刷新网页"),
        ("verify", "完整审计并复算论文所用的全部实验结果"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--decode",
            action="store_true",
            help="使用 FFmpeg 重新解码全部短思考成片。默认核对原解码缓存与实际文件哈希。",
        )
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            print((ROOT / "docs/POST_TRAINING.md").read_text())
            return
        if args.command == "doctor":
            return doctor()
        if args.command == "references":
            from .references import main as references

            return references()
        if args.command == "catalog":
            from .exposure import main as catalog

            return catalog()
        if args.command in ("audit", "verify"):
            from .audit import audit

            audit(full_decode=args.decode)
        if args.command in ("audit", "verify", "stages"):
            from .curriculum import main as stages

            stages()
        if args.command in ("review", "audit", "verify"):
            from .review import build

            build()
        if args.command in ("study", "verify"):
            from .study import analysis

            analysis()
    except (
        IntegrityError,
        FileNotFoundError,
        ModuleNotFoundError,
        subprocess.SubprocessError,
    ) as error:
        parser.error(str(error))
