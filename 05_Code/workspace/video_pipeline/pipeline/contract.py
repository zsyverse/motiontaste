"""按“规划 + Shared + 逐段”格式工作的公共部分：编译规划、检查交付格式、验收、拼提示词。

造训练数据（work/pipeline/contract_tools.py 导出）和推理（pipeline/run_v2.py）都调用这里，
保证 9B 训练时看到的输入和推理时一模一样——改这里的提示词措辞，两边同时生效。

交付格式：
  video_plan.json            规划（planner_v1 的规划格式：design_notes + 分段分镜 + 文字描述位置）
  src/Shared.tsx             跨段复用的组件，只能导入包和 ./theme
  src/Segment_<N>.tsx        每个章节段一个文件，export const SegmentScene: React.FC；第 0 帧 = 本段开头
                             只能导入包、./theme、./Shared、./Segment_<N-1>
  src/theme.ts、src/Root.tsx、src/LayoutProbe.tsx 由 compile_plan 按规划生成
"""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .compiler_v1 import compile_v1_globals, normalize_and_validate_plan
from .layout_check import analyze_layout, audit_offsets

PIPELINE_ROOT = Path(__file__).resolve().parent.parent
MAX_TEXTS_PER_SHOT = 12  # 规划格式写的是 10，留一点余量
HARD_CODES = {"text_overlap", "text_clipped", "text_ghost_at_shot_change", "empty_frame",
              "required_text_missing", "required_text_faint"}

ALLOWED_PKG = re.compile(r"^(react|remotion|@remotion/[\w-]+|three|@react-three/[\w-]+|simplex-noise|lucide-react)$")
FORBIDDEN = [
    (re.compile(r"Math\.random\s*\("), "Math.random() is not allowed (use a seeded function)"),
    (re.compile(r"\btransition\s*:\s*['\"`]"), "CSS transition is not allowed (animate from useCurrentFrame)"),
    (re.compile(r"@keyframes|animation\s*:"), "CSS animations are not allowed"),
    (re.compile(r"\b(setTimeout|setInterval|Date\.now)\b"), "timers / Date are not allowed"),
]


# ---------------- 题目自带的图片（I2V） ----------------
# 题目里写成 [{"file": "assets/x.png", "width", "height"}]；规划里登记成 shared_assets.media_assets 的条目；
# 图片文件放在工作区 public/<file>，代码里用 staticFile('<file>') 或 theme.ts 的 MEDIA_ASSETS 取。

def task_media(assets: list[dict] | None) -> list[dict]:
    """题目的 assets → 规划 media_assets 的条目（asset_id 取文件名，尺寸原样）。"""
    return [{"asset_id": Path(a["file"]).stem, "role": "provided image", "sandbox_path": str(a["file"]).lstrip("/"),
             "width": int(a["width"]), "height": int(a["height"])} for a in assets or []]


def install_media(ws: Path, media: list[dict], assets_root: Path) -> None:
    for m in media:
        dst = ws / "public" / m["sandbox_path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(assets_root) / m["sandbox_path"], dst)


def workspace_media(ws: Path) -> list[dict]:
    """这个工作区的题目带了哪些图片（contract.json 的 assets；纯文字题目为空）。"""
    c = ws / "contract.json"
    return (json.loads(c.read_text()).get("assets") or []) if c.exists() else []


def media_lines(media: list[dict]) -> str:
    return "\n".join(f'- {a["asset_id"]}: role="{a["role"]}", sandbox_path="{a["sandbox_path"]}", size={a["width"]}x{a["height"]}' for a in media)


def _durations_to_times(plan: dict, width: int, height: int) -> None:
    """规划格式里每个镜头写 duration_s；编译器要的是段内起止时间（同 planner_v1 的 prepare，但不缩放）。画布按任务固定。"""
    for idx, seg in enumerate(plan.get("segments") or []):
        if not isinstance(seg, dict):
            continue
        seg["segment_id"] = str(seg.get("segment_id") or f"seg_{idx + 1}")
        cursor = 0.0
        for sh in seg.get("shots") or []:
            if not isinstance(sh, dict) or "duration_s" not in sh:
                continue
            try:
                dur = max(0.5, float(sh.pop("duration_s")))
            except (TypeError, ValueError):
                dur = 4.0
            sh["local_start_s"], sh["local_end_s"] = round(cursor, 2), round(cursor + dur, 2)
            cursor += dur
    plan["meta_canvas"] = {**(plan.get("meta_canvas") or {}), "width": width, "height": height, "fps": 30}


def compile_plan(ws: Path, target_s: float, width: int = 1920, height: int = 1080) -> tuple[dict | None, list[str]]:
    p = ws / "video_plan.json"
    if not p.exists():
        return None, ["video_plan.json is missing"]
    try:
        plan = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return None, [f"video_plan.json is not valid JSON: {e}"]
    _durations_to_times(plan, width, height)
    ok, errs = normalize_and_validate_plan(plan, target_duration_s=target_s, duration_tolerance=0.3, require_layout=True)
    if not ok:
        return None, errs
    many = [f"{sh['shot_id']} lists {len(sh.get('required_texts') or [])} required_texts; list at most 10 per shot: "
            "only copy read as words, not every number of an array, table, axis or counter"
            for seg in plan["segments"] for sh in seg["shots"] if len(sh.get("required_texts") or []) > MAX_TEXTS_PER_SHOT]
    if many:
        return None, many
    registered = {str(m.get("sandbox_path", "")).lstrip("/"): m for m in (plan.get("shared_assets") or {}).get("media_assets") or [] if isinstance(m, dict)}
    missing = []
    for a in workspace_media(ws):
        m = registered.get(a["sandbox_path"])
        want = f'{{"asset_id": "{a["asset_id"]}", "role": "{a["role"]}", "sandbox_path": "{a["sandbox_path"]}", "width": {a["width"]}, "height": {a["height"]}}}'
        if not m or m.get("asset_id") != a["asset_id"] or (m.get("width"), m.get("height")) != (a["width"], a["height"]):
            missing.append(f"provided image `{a['sandbox_path']}` must be registered in shared_assets.media_assets exactly as {want}")
    if missing:
        return None, missing
    notes = str(plan.get("design_notes") or "").split()
    if len(notes) < 40:
        return None, [f"video_plan.json needs a top-level `design_notes` of 60-150 words (has {len(notes)})"]
    total = plan["meta_canvas"]["total_duration_s"]
    if abs(total - target_s) > 0.5:
        return None, [f"shot durations add up to {total}s; they must add up to exactly {target_s}s"]
    src = ws / "src"
    with tempfile.TemporaryDirectory() as tmp:
        compile_v1_globals(json.loads(json.dumps(plan)), src_dir=Path(tmp))
        shutil.copy(Path(tmp) / "theme.ts", src / "theme.ts")
    shutil.copy(PIPELINE_ROOT / "renderer/template/LayoutProbe.tsx", src / "LayoutProbe.tsx")
    fps = int(plan["meta_canvas"]["fps"])
    segs = plan["segments"]
    imports = "\n".join(f"import {{ SegmentScene as Segment_{i + 1} }} from './Segment_{i + 1}';" for i in range(len(segs)))
    seqs = []
    for i, seg in enumerate(segs):
        start = round(seg["start_s"] * fps)
        end = round(seg["end_s"] * fps)
        seqs.append(f"      <Sequence from={{{start}}} durationInFrames={{{end - start}}}><Segment_{i + 1} /></Sequence>")
    total_f = round(total * fps)
    w, h = plan["meta_canvas"]["width"], plan["meta_canvas"]["height"]
    (src / "Root.tsx").write_text(
        "// GENERATED from video_plan.json by pipeline/contract.py compile_plan. Do not edit.\n"
        "import React from 'react';\nimport { AbsoluteFill, Composition, Sequence } from 'remotion';\n"
        "import { LayoutProbe, PROBE_ROOT_ATTR } from './LayoutProbe';\n"
        f"{imports}\n\n"
        "const Video: React.FC = () => (\n  <AbsoluteFill>\n    <AbsoluteFill {...{ [PROBE_ROOT_ATTR]: '' }}>\n"
        + "\n".join(seqs) + "\n    </AbsoluteFill>\n    <LayoutProbe />\n  </AbsoluteFill>\n);\n\n"
        "export const Root: React.FC = () => (\n"
        f"  <Composition id=\"MainVideo\" component={{Video}} width={{{w}}} height={{{h}}} fps={{{fps}}} durationInFrames={{{total_f}}} />\n);\n",
        encoding="utf-8",
    )
    (ws / "video_plan.normalized.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    return plan, []


def check_imports(path: Path, allowed_local: set[str]) -> list[str]:
    errs = []
    code = path.read_text(encoding="utf-8")
    for m in re.finditer(r"""^\s*import\s[^'"]*['"]([^'"]+)['"]""", code, re.M):
        mod = m.group(1)
        if mod.startswith("."):
            if mod not in allowed_local:
                errs.append(f"{path.name}: import from '{mod}' is not allowed (allowed local modules: {', '.join(sorted(allowed_local))})")
        elif not ALLOWED_PKG.match(mod):
            errs.append(f"{path.name}: import from package '{mod}' is not allowed")
    for rx, msg in FORBIDDEN:
        if rx.search(code):
            errs.append(f"{path.name}: {msg}")
    return errs


def validate(ws: Path, target_s: float, width: int = 1920, height: int = 1080) -> list[str]:
    plan, errs = compile_plan(ws, target_s, width, height)
    if errs:
        return errs
    src = ws / "src"
    allowed_extra = {p.name for p in src.iterdir()} - {"index.ts", "style.css", "Root.tsx", "theme.ts", "Shared.tsx", "LayoutProbe.tsx"} - {
        f"Segment_{i + 1}.tsx" for i in range(len(plan["segments"]))}
    for name in sorted(allowed_extra):
        errs.append(f"src/{name}: extra file not allowed; put shared code in src/Shared.tsx or inside a Segment file")
    if (src / "Shared.tsx").exists():
        errs += check_imports(src / "Shared.tsx", {"./theme"})
    for i, seg in enumerate(plan["segments"]):
        f = src / f"Segment_{i + 1}.tsx"
        if not f.exists():
            errs.append(f"src/Segment_{i + 1}.tsx is missing (one file per segment in video_plan.json)")
            continue
        local = {"./theme", "./Shared"} | ({f"./Segment_{i}"} if i > 0 else set())
        errs += check_imports(f, local)
        if not re.search(r"export\s+const\s+SegmentScene\b", f.read_text(encoding="utf-8")):
            errs.append(f"{f.name}: must export `export const SegmentScene: React.FC`")
    media = workspace_media(ws)
    if media:
        code = "\n".join(f.read_text(encoding="utf-8") for f in [src / "Shared.tsx", *src.glob("Segment_*.tsx")] if f.exists())
        for a in media:
            if a["sandbox_path"] not in code and "MEDIA_ASSETS" not in code:
                errs.append(f"provided image `{a['sandbox_path']}` is not used in the code: show it with "
                            f"<Img src={{staticFile('{a['sandbox_path']}')}} /> or through MEDIA_ASSETS from ./theme")
    return errs


def contract_of(ws: Path) -> tuple[float, int, int]:
    c = json.loads((ws / "contract.json").read_text())
    return float(c["duration_s"]), int(c["width"]), int(c["height"])


def audit(ws: Path) -> dict:
    """渲染采样帧并量测：按渲染结果核对每条 required_texts（上屏 / 清楚 / 停留够久 / 字号），
    加上文字交叠、被裁、换镜重影、画面空等排版检查；给出入选判定 accept / review / reject。"""
    target, w, h = contract_of(ws)
    errs = validate(ws, target, w, h)
    if errs:
        gate = {"verdict": "reject", "reasons": ["delivery check failed: " + e for e in errs]}
        (ws / "out").mkdir(exist_ok=True)
        (ws / "out/quality_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1))
        return gate
    plan = json.loads((ws / "video_plan.normalized.json").read_text())
    fps = int(plan["meta_canvas"]["fps"])
    frames, shots, first = [], [], True
    for seg in plan["segments"]:
        seg_f = round(seg["start_s"] * fps)
        for sh in seg["shots"]:
            s0 = seg_f + round(sh["local_start_s"] * fps)
            n = max(1, round((sh["local_end_s"] - sh["local_start_s"]) * fps))
            picked = {}
            for off, kind in [(int(n * 0.4), "stable"), (int(n * 0.9), "stable")] + \
                    ([] if first else [(o, "shot_change") for o in (8, 20, 32) if o < n * 0.4]) + \
                    [(o, "audit") for o in audit_offsets(n, fps)]:
                picked.setdefault(s0 + min(off, n - 1), kind)
            frames += [{"frame": f, "kind": k, "segment_id": seg["segment_id"], "shot_id": sh["shot_id"]} for f, k in sorted(picked.items())]
            shots.append({**sh, "segment_id": seg["segment_id"], "duration_s": sh["local_end_s"] - sh["local_start_s"]})
            first = False
    out = ws / "out"
    shutil.rmtree(out / "audit", ignore_errors=True)
    cmd = ["node", str(PIPELINE_ROOT / "renderer/render_final.mjs"), "--project", str(ws), "--out", str(out / "final.mp4"),
           "--smoke-frames", ",".join(str(f["frame"]) for f in frames), "--smoke-dir", str(out / "audit"), "--smoke-only",
           "--probe-out", str(out / "layout_probe.json"), "--report", str(out / "audit_render.json")]
    for _ in range(4):  # 网络盘负载高时 webpack 打包偶发读文件失败（wasm-hash 读到 null）而崩溃，与视频内容无关，重试即可
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=PIPELINE_ROOT)  # 在 video_pipeline/ 下运行：Remotion 按当前目录找 node_modules/.remotion 里的浏览器，别处运行会重新下载
        if r.returncode == 0 or not any(k in r.stdout + r.stderr for k in ("webpack/lib/FileSystemInfo.js", "webpack/lib/util/hash/wasm-hash.js")):
            break
    if r.returncode != 0:
        gate = {"verdict": "reject", "reasons": ["render failed: " + (r.stdout + r.stderr)[-800:]]}
    else:
        probe = json.loads((out / "layout_probe.json").read_text())
        rep_ = analyze_layout(probe, frames, out / "audit", shots, fps)
        issues = [x for x in rep_["warnings"]]
        issues += [f"{a['shot_id']} [{a['issue']['code']}] {a['issue']['detail']}" for a in rep_.get("textAudit") or [] if a.get("issue")]
        issues = list(dict.fromkeys(issues))
        codes = [m.group(1) for i in issues for m in [re.search(r"\[(\w+)\]", i)] if m]
        hard = [i for i, c in zip(issues, codes) if c in HARD_CODES]
        # 画面空（content_sparse）对极简设计是已知误报，只记录、不影响判定
        info = [i for i, c in zip(issues, codes) if c == "content_sparse"]
        soft = [i for i, c in zip(issues, codes) if c not in HARD_CODES and c != "content_sparse"]
        gate = {"verdict": "reject" if hard else ("review" if soft else "accept"), "hard": hard, "soft": soft, "info": info,
                "texts_checked": len(rep_.get("textAudit") or []), "frames": len(frames)}
        (out / "layout_report.json").write_text(json.dumps(rep_, ensure_ascii=False, indent=1))
    (out / "quality_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1))
    return gate


SHARED_SYSTEM = """You are a Remotion (React + TypeScript) motion-graphics engineer. From the video plan, write `src/Shared.tsx`: the components and helpers that more than one segment uses (the plan's `reusable_components`, the backdrop and frame system, animation helpers). Components may animate from props or `useCurrentFrame()`. It may import only packages (react, remotion, @remotion/*, three, @react-three/*, simplex-noise, lucide-react) and `./theme`. Everything is frame-driven: no CSS transitions or animations, no Math.random(), no timers, no external assets. Output only the file."""

SEGMENT_SYSTEM = """You are a Remotion (React + TypeScript) motion-graphics engineer. Write `src/Segment_<N>.tsx` for one segment of the video plan. It exports `export const SegmentScene: React.FC`; frame 0 is the start of this segment and it lasts the segment's duration. It draws the full frame and implements every shot of the segment as the plan describes it: the texts in `required_texts` verbatim and readable, the layout, the motion beats and the end state. It may import only packages (react, remotion, @remotion/*, three, @react-three/*, simplex-noise, lucide-react), `./theme`, `./Shared` and the previous segment. Everything is frame-driven: no CSS transitions or animations, no Math.random(), no timers, no external assets. Output only the file."""


_NO_ASSETS = "no external assets"
_ONLY_MEDIA = ("no external assets except the provided images registered in the plan's `media_assets` (show them with `Img` from "
               "`remotion`, taking the path from `MEDIA_ASSETS` in `./theme` or `staticFile('<sandbox_path>')`)")


def _system_for(system: str, plan_raw: dict) -> str:
    """规划里登记了题目图片时，把“不用外部素材”换成“只用登记的图片”；纯文字题目的系统提示不变。"""
    has_media = bool((plan_raw.get("shared_assets") or {}).get("media_assets"))
    return system.replace(_NO_ASSETS, _ONLY_MEDIA) if has_media else system


def format_gate(g: dict) -> str:
    """验收结果的文字形式（Codex 运行 ./audit.sh 时看到的就是这段；修改步骤的输入里也用它）。"""
    lines = [f"verdict: {g['verdict'].upper()}"]
    for k, tag in (("reasons", "must fix"), ("hard", "must fix"), ("soft", "should fix"), ("info", "note")):
        lines += [f"- [{tag}] {i}" for i in g.get(k) or []]
    return "\n".join(lines)


# ---------------- 提示词（训练数据和推理共用） ----------------

def plan_text(plan_raw: dict) -> str:
    return json.dumps(plan_raw, ensure_ascii=False)


def build_shared_messages(plan_raw: dict, theme: str) -> list[dict]:
    return [{"role": "system", "content": _system_for(SHARED_SYSTEM, plan_raw)},
            {"role": "user", "content": f"[Video plan]\n```json\n{plan_text(plan_raw)}\n```\n\n[src/theme.ts]\n```ts\n{theme}\n```\n\nWrite src/Shared.tsx."}]


def build_segment_messages(plan_raw: dict, plan_norm: dict, idx: int, theme: str, shared: str, prev: str) -> list[dict]:
    """idx 从 0 开始；prev 是上一段代码（第一段为空）。"""
    seg = plan_norm["segments"][idx]
    dur = seg["end_s"] - seg["start_s"]
    parts = [f"[Video plan]\n```json\n{plan_text(plan_raw)}\n```", f"[src/theme.ts]\n```ts\n{theme}\n```"]
    if shared:
        parts.append(f"[src/Shared.tsx]\n```tsx\n{shared}\n```")
    if prev:
        parts.append(f"[src/Segment_{idx}.tsx (previous segment)]\n```tsx\n{prev}\n```")
    parts.append(f"Write src/Segment_{idx + 1}.tsx for `{seg['segment_id']}` ({dur:.1f} s, {round(dur * 30)} frames).")
    return [{"role": "system", "content": _system_for(SEGMENT_SYSTEM, plan_raw)}, {"role": "user", "content": "\n\n".join(parts)}]


REVISE_SYSTEM = ("You revise a motion-graphics video delivered as video_plan.json, src/Shared.tsx and src/Segment_<N>.tsx. "
                 "Think about what is wrong in the frames and the audit, then reply with a JSON list of operations, each either "
                 '{"tool": "edit_file", "path": "...", "old": "exact text that occurs once in the file", "new": "replacement"} or '
                 '{"tool": "write_file", "path": "...", "content": "the whole new file"}. '
                 "Keep the plan consistent with the code. If nothing needs to change, reply with an empty list [].")


def build_revise_messages(files: dict[str, str], audit_text: str, images: list[dict]) -> list[dict]:
    """files: {工作区内路径: 内容}；images: [{"type": "image", "file": ...}] 或已嵌好的 image_url 片段。"""
    body = "\n\n".join(f"[{p}]\n```\n{c}\n```" for p, c in sorted(files.items()))
    user = [{"type": "text", "text": f"[Current files]\n{body}\n\n[Latest audit output]\n{audit_text or '(not run)'}\n\n"
             "Look at the frames and the audit, then give the edits that fix what is wrong (plan and code must stay consistent)."}]
    return [{"role": "system", "content": REVISE_SYSTEM}, {"role": "user", "content": user + list(images)}]


def apply_ops(files: dict[str, str], ops: list[dict]) -> tuple[dict[str, str], list[str]]:
    """应用修改操作。返回 (新文件集, 应用不上的操作说明)。路径只允许交付文件。"""
    out, errs = dict(files), []
    ok_path = re.compile(r"^(video_plan\.json|src/Shared\.tsx|src/Segment_\d+\.tsx)$")
    # 兼容常见的同义字段名（没训练过的模型常写 op / old_text / new_text）；训练数据统一用 tool / old / new / content
    alias = {"tool": ("tool", "op", "type", "action", "name"), "old": ("old", "old_text", "old_string", "search", "find"),
             "new": ("new", "new_text", "new_string", "replace", "replacement"), "content": ("content", "text", "new_content", "code")}
    norm_ops = []
    for o in ops:
        if not isinstance(o, dict):
            errs.append(f"operation is not an object: {str(o)[:60]}")
            continue
        if isinstance(o.get("arguments"), dict):
            o = {**o["arguments"], "tool": o.get("name") or o.get("tool")}
        n = {"path": o.get("path") or o.get("file") or o.get("file_path")}
        for k, names in alias.items():
            v = next((o[x] for x in names if x in o and o[x] is not None), None)
            if v is not None:
                n[k] = v
        t = str(n.get("tool") or ("write_file" if "content" in n and "old" not in n else "edit_file" if "old" in n else "")).lower()
        n["tool"] = "edit_file" if t in ("edit_file", "edit", "replace", "str_replace", "modify") else \
            "write_file" if t in ("write_file", "write", "create", "create_file", "overwrite") else t
        norm_ops.append(n)
    for o in norm_ops:
        p = str(o.get("path", ""))
        if not ok_path.match(p):
            errs.append(f"path not allowed: {p}")
            continue
        if o.get("tool") == "write_file":
            out[p] = str(o.get("content", ""))
        elif o.get("tool") == "edit_file":
            cur = out.get(p, "")
            old, new = str(o.get("old", "")), str(o.get("new", ""))
            if not old or cur.count(old) != 1:
                errs.append(f"{p}: `old` text found {cur.count(old) if old else 0} times (must be exactly once)")
                continue
            out[p] = cur.replace(old, new, 1)
        else:
            errs.append(f"unknown tool: {o.get('tool')}")
    return out, errs


def tsc_check(files: list[Path], strict: bool = False) -> tuple[bool, str]:
    """TypeScript 检查（约 2 秒，不起浏览器）。默认宽松：只拦语法错误、导入/导出对不上、调用不存在的函数这类会让打包或渲染失败的问题；
    严格模式会把能正常渲染的代码也判错（Codex 交的代码只保证能打包渲染），推理时不用。"""
    cfg = {"compilerOptions": {"target": "ES2022", "module": "ESNext", "moduleResolution": "bundler", "jsx": "react-jsx",
                               "strict": strict, "noImplicitAny": False, "noEmit": True, "skipLibCheck": True,
                               "esModuleInterop": True, "allowSyntheticDefaultImports": True,
                               "lib": ["ES2022", "DOM", "DOM.Iterable"]},
           "files": [str(f.resolve()) for f in files]}
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=str(PIPELINE_ROOT), delete=False, encoding="utf-8") as tf:
        json.dump(cfg, tf)
        cfg_path = Path(tf.name)
    try:
        p = subprocess.run([str(PIPELINE_ROOT / "node_modules/.bin/tsc"), "-p", str(cfg_path)], capture_output=True, text=True, timeout=180)
        out = (p.stdout + p.stderr).strip()
        return p.returncode == 0, out[:3000]
    except subprocess.TimeoutExpired:
        return False, "tsc timed out"
    finally:
        cfg_path.unlink(missing_ok=True)
