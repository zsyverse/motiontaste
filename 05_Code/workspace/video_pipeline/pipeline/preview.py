"""镜头预览：把一段渲染到指定的几帧并量测（看帧修复每一轮都要用）。

- prepare_preview_support / write_preview_entry：生成预览入口文件；
- render_segment_preview：渲染静帧 + 量文字块，返回运行时异常、排版检查结果和静帧路径；
- _measurement_text：把异常和量测警告整理成给模型看的文字。
"""

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from .layout_check import analyze_layout

ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = ROOT_DIR / "renderer" / "template"
RENDER_SCRIPT = ROOT_DIR / "renderer" / "render_final.mjs"

# 每次预览要打包并起一个 Chromium，16 GB 机器上同时跑两个比较稳
_RENDER_SLOTS = threading.Semaphore(2)

MAX_IMAGES_PER_ROUND = 8


def prepare_preview_support(src_dir: Path) -> None:
    """把预览要用的模板文件放进 src/（排版探针与样式表）。"""
    for name in ("LayoutProbe.tsx", "style.css"):
        shutil.copyfile(TEMPLATE_DIR / name, src_dir / name)


def write_preview_entry(src_dir: Path, comp_name: str, seg_meta: dict[str, Any]) -> str:
    """生成单段预览入口 src/preview_<Segment_N>.tsx，返回文件名。"""
    font_imports = "\n".join(
        line
        for line in (TEMPLATE_DIR / "index.ts").read_text(encoding="utf-8").splitlines()
        if line.startswith("import '@fontsource")
    )
    entry = f"""// AUTO-GENERATED: single-segment preview entry for the look-and-fix loop.
import React from 'react';
import {{ AbsoluteFill, Composition, registerRoot }} from 'remotion';
{font_imports}
import './style.css';
import {{ CANVAS }} from './theme';
import {{ GlobalStage }} from './GlobalStage';
import {{ LayoutProbe, PROBE_ROOT_ATTR }} from './LayoutProbe';
import {{ SegmentScene }} from './{comp_name}';

const Preview: React.FC = () => (
  <AbsoluteFill>
    <GlobalStage />
    <AbsoluteFill {{...{{ [PROBE_ROOT_ATTR]: '' }}}}>
      <SegmentScene />
    </AbsoluteFill>
    <LayoutProbe />
  </AbsoluteFill>
);

registerRoot(() => (
  <Composition
    id="Preview"
    component={{Preview}}
    durationInFrames={{{int(seg_meta['render_frames'])}}}
    fps={{CANVAS.fps}}
    width={{CANVAS.width}}
    height={{CANVAS.height}}
  />
));
"""
    name = f"preview_{comp_name}.tsx"
    (src_dir / name).write_text(entry, encoding="utf-8")
    return name


def render_segment_preview(
    project_dir: Path, entry_name: str, frames: list[dict[str, Any]], out_dir: Path,
    shots: list[dict[str, Any]] | None = None, fps: int = 30,
) -> dict[str, Any]:
    """渲染本段的静帧并量排版。返回 {failures: [{frame, message}], layout: {...}, stills: {frame: Path}}。"""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    probe_path = out_dir / "probe.json"
    report_path = out_dir / "render_report.json"
    cmd = [
        "node", str(RENDER_SCRIPT),
        "--project", str(project_dir),
        "--out", str(out_dir / "unused.mp4"),
        "--entry", entry_name,
        "--composition", "Preview",
        "--smoke-frames", ",".join(str(f["frame"]) for f in frames),
        "--smoke-dir", str(out_dir / "frames"),
        "--probe-out", str(probe_path),
        "--report", str(report_path),
        "--smoke-only",
    ]
    with _RENDER_SLOTS:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = {"stage": "unknown", "message": (proc.stderr or proc.stdout or "")[-1500:], "failures": []}
    failures = list(report.get("failures") or [])
    if proc.returncode != 0 and not failures:
        failures = [{"frame": None, "message": str(report.get("message", ""))[:1500]}]

    try:
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        probe = {}
    ok_frames = [f for f in frames if str(f["frame"]) in probe]
    layout = analyze_layout(probe, ok_frames, out_dir / "frames", shots, fps)
    (out_dir / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
    stills = {
        f["frame"]: out_dir / "frames" / f"frame_{f['frame']:05d}.jpeg"
        for f in frames
        if (out_dir / "frames" / f"frame_{f['frame']:05d}.jpeg").exists()
    }
    return {"failures": failures, "layout": layout, "stills": stills}


def _measurement_text(obs: dict[str, Any]) -> str:
    lines: list[str] = []
    if obs["failures"]:
        lines.append("[Runtime exceptions (must be fixed)]")
        for f in obs["failures"][:4]:
            where = f"Frame {f['frame']}: " if isinstance(f.get("frame"), int) else ""
            lines.append(f"- {where}{str(f.get('message', ''))[:700]}")
    warnings = obs["layout"]["warnings"]
    if warnings:
        lines.append("[Suspicious spots found by automatic measurement (rule checks; false positives are possible, so judge together with the frames)]")
        lines.extend(f"- {w}" for w in warnings[:12])
    if not lines:
        lines.append("[Automatic measurement] Found no overlapping, clipped or too-small text (it cannot detect composition or aesthetic problems, so still judge from the frames).")
    return "\n".join(lines)


