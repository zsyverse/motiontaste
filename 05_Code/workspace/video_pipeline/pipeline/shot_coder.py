"""模块 3：逐镜头 Coder（面向小模型的生成单位）+ 每个镜头的看帧修复循环。

为什么按镜头而不是按章节段写：
- 一整段（2~3 个镜头）的代码实测 600~1300 行，一次写完超出 9B 级模型的可靠输出长度；
  一个镜头控制在 SHOT_LINE_BUDGET 行以内，单次输出约 3~5K token。
- 同一段内的镜头**顺序**生成：写第 k 镜时能看到第 k-1 镜的完整代码，可以直接 import
  它导出的子组件，保证同一元素前后长得一样；不同章节段之间仍然并行。
- 段文件 Segment_N.tsx 不再由模型写，而是确定性生成的拼接代码（相邻镜头 8 帧交叉淡入）。

每个镜头的循环：初稿 →（Lint + tsc，不过就带报错重写）→ 渲染本镜头几帧 → 模型看帧和量测
→ 回复 <ok/> 或按行号给出修改 → 复渲验证；改坏了退回上一版。
全部尝试（含失败的初稿、每轮的帧和回复）都存进 trajectory/<Shot_i_j>/。
"""

import difflib
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from .compiler_v1 import fit_font_px, min_text_px
from .layout_check import audit_offsets
from .llm import chat_completion_ex, encode_image_data_url
from .preview import _measurement_text, prepare_preview_support, render_segment_preview, write_preview_entry
from .shared_coder import _autofix_static_file, _extract_code, _lint_common, _run_tsc_check, read_shared_code

ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = ROOT_DIR / "renderer" / "template"

SHOT_LINE_BUDGET = 380      # 提示词里要求的单镜头行数
SHOT_LINE_HARD_LIMIT = 650  # 超过才打回要求压缩；380～650 之间收下并标记 overBudget（打回重写一次的代价比多几十行高）
SHOT_CROSSFADE_FRAMES = 8   # 段内相邻镜头的交叉淡入帧数
MAX_IMAGES_PER_ROUND = 4

SHOT_CODER_SYSTEM_PROMPT = """You are a Remotion (React + TypeScript) motion-graphics engineer. Each time you write the component code for **one shot**. It must export `export const ShotScene: React.FC`.

[The top of the file is provided by the pipeline. Do not write any `import` statement.] These names are already available; there are no other libraries or functions:
- `React`; from remotion: `AbsoluteFill`, `useCurrentFrame`, `useVideoConfig`, `interpolate`, `spring`, `Easing`, `Sequence`, `Img`, `staticFile`;
- `THEME`: colours `THEME.palette.*`, fonts `THEME.fonts.*`, sizes `THEME.typeScale.*` (fields are in the theme.ts shown in the task);
- `BOX`: the pixel box of every element in this shot; `BOX.elementId` is `{x, y, w, h}`. `PREV_BOX`: the previous shot's boxes (exists only when the task says there is a previous shot);
- `<Slot box={BOX.xxx} style={...}>children</Slot>`: absolutely positions its children at the box; children fill it with `width:'100%', height:'100%'`; boxes are always canvas coordinates, also for a `Slot` nested inside another `Slot`;
- `useEnter(delay)`: takes exactly one argument and returns an entrance progress 0→1 (a spring) starting at frame `delay`;
- `ramp(frame, from, to)`: returns 0→1 as `frame` goes from `from` to `to`, clamped at both ends; `ramp(frame, from, to, a, b)` returns a→b;
- `lerpBox(boxA, boxB, t)`: interpolates between two boxes, t from 0 to 1;
- the shared components listed in the task and the sub-components exported by the previous shot.

[Example]
```tsx
const Title: React.FC = () => {
  const t = useEnter(0);
  return (
    <Slot box={BOX.headline} style={{ opacity: t, transform: `translateY(${(1 - t) * 24}px)` }}>
      <div style={{ fontFamily: THEME.fonts.title, fontSize: THEME.typeScale.title, fontWeight: 800, color: THEME.palette.text_primary }}>Title text</div>
    </Slot>
  );
};

export const ShotScene: React.FC = () => {
  const frame = useCurrentFrame();
  const glow = ramp(frame, 30, 50);
  const chipBox = lerpBox(PREV_BOX.key_chip, BOX.key_chip, useEnter(0));
  return (
    <AbsoluteFill>
      <Title />
      <Slot box={chipBox} style={{ border: `2px solid ${THEME.palette.accent}`, opacity: 0.6 + 0.4 * glow }} />
    </AbsoluteFill>
  );
};
```

[Hard rules]
1. Frame-driven: every animation is computed from `useCurrentFrame()`, `useEnter` and `ramp`; frame numbers start at 0 at the beginning of this shot. Prefer `useEnter` and `ramp`; avoid calling `interpolate` / `spring` directly. CSS `transition` / `@keyframes`, `Math.random()`, timers, `Date` and external network resources are forbidden.
2. Transparent background: the outermost element is `<AbsoluteFill>` with no background colour (the backdrop comes from outside). Colours and fonts come only from `THEME`. All styling is inline `style` objects.
3. Place by box: put each element with `<Slot box={BOX.elementId}>` and fill that box. An element whose layout entry names a `component` is drawn with that shared component and nothing else (vary it through its props), so it looks the same in every shot. Do not compute your own coordinates and do not shrink the main subject.
4. Continuity with the previous shot: if an element id also exists in `PREV_BOX`, it must start from its previous position and move to this shot's position: `lerpBox(PREV_BOX.id, BOX.id, useEnter(0))`, and look the same as before: draw it with the same component and the same prop values the previous shot ends with (if the previous shot drew it with its own exported sub-component instead of a shared component, use that sub-component too). The first frame of this shot must match the last frame of the previous shot. Elements that are new in this shot enter staggered with `useEnter(delayFrames)`.
5. Export sub-components with `export const` so the next shot can reuse them.
6. Copy: render each `required_texts` text verbatim, inside the element box named by its `region`. For regions that have a [Suggested font size] in the task, use that size. Otherwise the main title is 64-96px bold, body text is at least 26px, and no text is smaller than 18px. When a line does not fit, wrap it inside the box instead of shrinking the font.
7. The last {crossfade} frames of the shot are a cross-fade buffer into the next shot: keep the composition stable and do not clear the screen. Every fact listed in `end_state` must already hold before then.
8. Length: at most {budget} lines; longer files are sent back. A shot lasts only a few seconds, so draw the elements in the spec clearly and stop: use array `map` for repeated elements, reuse style objects, write no comments, add no decoration beyond the spec.

Output only the code (without imports) inside `<code>...</code>`."""

def _free_layout_prompt(base: str) -> str:
    """规划不给位置框时（2026-12-10 起）的写代码提示词：位置、大小由模型按 placement 和画布自己定。"""
    pairs = [
        ("- `BOX`: the pixel box of every element in this shot; `BOX.elementId` is `{x, y, w, h}`. `PREV_BOX`: the previous shot's boxes (exists only when the task says there is a previous shot);\n"
         "- `<Slot box={BOX.xxx} style={...}>children</Slot>`: absolutely positions its children at the box; children fill it with `width:'100%', height:'100%'`; boxes are always canvas coordinates, also for a `Slot` nested inside another `Slot`;",
         "- `<Slot box={{ x, y, w, h }} style={...}>children</Slot>`: absolutely positions its children at a pixel box you choose (canvas coordinates, also when nested); children fill it with `width:'100%', height:'100%'`. You may also position with your own absolute styles;"),
        ("    <Slot box={BOX.headline} style={{ opacity: t, transform: `translateY(${(1 - t) * 24}px)` }}>",
         "    <Slot box={{ x: 120, y: 96, w: 980, h: 120 }} style={{ opacity: t, transform: `translateY(${(1 - t) * 24}px)` }}>"),
        ("  const chipBox = lerpBox(PREV_BOX.key_chip, BOX.key_chip, useEnter(0));",
         "  const chipBox = lerpBox({ x: 1300, y: 420, w: 220, h: 96 }, { x: 860, y: 520, w: 220, h: 96 }, useEnter(0));"),
        ("3. Place by box: put each element with `<Slot box={BOX.elementId}>` and fill that box. An element whose layout entry names a `component` is drawn with that shared component and nothing else (vary it through its props), so it looks the same in every shot. Do not compute your own coordinates and do not shrink the main subject.",
         "3. Lay out the shot yourself, as a good motion designer would: follow each element's `placement` in the spec, give the main subject the room it needs, align edges, space things deliberately, and keep everything about 6% inside the canvas edges. Write the pixel positions as named constants at the top of the file so the next shot can reuse them. An element whose layout entry names a `component` is drawn with that shared component and nothing else (vary it through its props), so it looks the same in every shot."),
        ("4. Continuity with the previous shot: if an element id also exists in `PREV_BOX`, it must start from its previous position and move to this shot's position: `lerpBox(PREV_BOX.id, BOX.id, useEnter(0))`, and look the same as before:",
         "4. Continuity with the previous shot: if an element id also appears in the previous shot's spec, it must start exactly where the previous shot's code leaves it (read its final position there) and move to its place in this shot, e.g. with `lerpBox(previousBox, newBox, useEnter(0))`, and look the same as before:"),
        ("6. Copy: render each `required_texts` text verbatim, inside the element box named by its `region`. For regions that have a [Suggested font size] in the task, use that size. Otherwise the main title is 64-96px bold, body text is at least 26px, and no text is smaller than 18px. When a line does not fit, wrap it inside the box instead of shrinking the font.",
         "6. Copy: render each `required_texts` text verbatim, in the element named by its `region`. The main title is 64-96px bold, body text is at least the readable minimum given in the task, and no text overlaps other text or runs off the canvas. When a line does not fit, wrap it instead of shrinking the font."),
        ("8. Length: at most {budget} lines; longer files are sent back. A shot lasts only a few seconds, so draw the elements in the spec clearly and stop: use array `map` for repeated elements, reuse style objects, write no comments, add no decoration beyond the spec.",
         "8. Length: at most {budget} lines; longer files are sent back. Use array `map` for repeated elements, reuse style objects, and write no comments. Spend the lines on drawing the subject well and on motion that explains it, not on decoration the spec does not ask for."),
    ]
    for a, b in pairs:
        assert base.count(a) == 1, a[:60]
        base = base.replace(a, b)
    return base


SHOT_CODER_FREE_SYSTEM_PROMPT = _free_layout_prompt(SHOT_CODER_SYSTEM_PROMPT)

REPAIR_PROMPT = """Your shot code does not compile under TypeScript. Below are the current file (the numbers on the left are line numbers, not part of the code) and the errors.

```
{numbered}
```

[Errors]
{errors}

Fix only what the errors point at and leave everything else unchanged. Replace by line number; you may give several edits:
<edit start="first line" end="last line">
new code for those lines
</edit>
Reminders: do not write imports; `useEnter(delay)` takes one argument; `ramp(frame, from, to, a, b)`; `BOX.elementId` exists only when the task lists boxes; any function not in the list of available names does not exist, so use one from the list instead."""

HEADER_END = "// ---- provided by the pipeline above, do not edit; the shot code starts on the next line ----"
LEGACY_HEADER_END = "// ---- 以上由流水线提供，不要修改；镜头代码从下一行开始 ----"  # 2026-12-10 之前生成的文件用的是这一行

JUDGE_SYSTEM_PROMPT = """You review shots of a motion-graphics video. You are shown one shot's spec, a few frames it actually rendered, and automatic measurements taken on those frames. Your only job is to decide whether the shot has problems that are **actually visible**. You do not write code.

Report only the kinds below, and only when you can say which frame and which element:
1. Text overlapping other text, clipped, running off the canvas, too small to read, or a `required_texts` text missing;
2. An element clearly not where the spec places it, shrunk into a small patch, or large empty areas in the frame;
3. In the later frame, a statement in `end_state` that does not hold, or an element that should be there and is not;
4. An element shared with the previous shot whose position or look does not connect.

Reply rules:
- The picture matches the spec and has none of the problems above: reply with `<ok/>` only. This is the most common outcome. When you are unsure whether something counts as a problem, reply `<ok/>` too: every issue you report causes the code to be changed once, and a change is itself a risk. Do not nitpick matters of taste such as colour or style, and do not report offsets of a few pixels.
- When the task lists "issues raised and edited last time": first check whether they are resolved. If they are, reply `<ok/>`. Keep reporting only if a previous issue is still there or a clear new problem appeared (text overlapping, clipped, an element missing); do not switch to a fresh batch of small details.
- There are problems: list at most the 3 most serious, one per line, stating the frame, the element, what it looks like now and what it should look like:
  <issue>Frame 36: the title "Find one by one" is only about 20px tall; it should fill the headline box (about 70px font size)</issue>
- Output nothing else."""

FIX_PROMPT = """The review found the problems below in this shot's picture. Fix only these:

{issues}

{progress}

[Current file (the numbers on the left are line numbers, not part of the code)]
```
{numbered}
```

Replace by line number; you may give several edits:
<edit start="first line" end="last line">
new code for those lines (leave empty to delete the lines)
</edit>
To insert only, set start..end to one adjacent line and repeat that line in the new code. Do not write imports, do not touch parts that have no problem, and keep the existing design and copy."""


def strip_header(code: str) -> str:
    """去掉流水线提供的文件头，只留模型写的部分（新旧两种分隔行都认）。"""
    for marker in (HEADER_END, LEGACY_HEADER_END):
        if marker in code:
            return code.split(marker, 1)[1]
    return code


def shot_component(seg_idx: int, shot_idx: int) -> str:
    return f"Shot_{seg_idx + 1}_{shot_idx + 1}"


def shot_frame_plan(seg_spec: dict[str, Any], seg_meta: dict[str, Any], fps: int) -> list[dict[str, int]]:
    """每个镜头在段内的起始帧、自身帧数、Sequence 时长（含交叉淡出或段尾转场缓冲）。"""
    shots = seg_spec["shots"]
    bounds = [int(round(float(s["local_start_s"]) * fps)) for s in shots] + [int(seg_meta["base_frames"])]
    plan = []
    for i in range(len(shots)):
        own = max(1, bounds[i + 1] - bounds[i])
        last = i == len(shots) - 1
        tail = int(seg_meta["render_frames"]) - bounds[i + 1] if last else SHOT_CROSSFADE_FRAMES
        plan.append({"start": bounds[i], "frames": own, "sequence_frames": own + max(0, tail), "tail": max(0, tail)})
    return plan


def write_segment_glue(src_dir: Path, seg_idx: int, n_shots: int, frame_plan: list[dict[str, int]]) -> Path:
    """确定性生成 Segment_N.tsx：把前 n_shots 个镜头按时间拼起来，相邻镜头交叉淡入。"""
    comp = f"Segment_{seg_idx + 1}"
    names = [shot_component(seg_idx, i) for i in range(n_shots)]
    imports = "\n".join(f"import {{ ShotScene as {n} }} from './{n}';" for n in names)
    blocks = []
    for i, name in enumerate(names):
        fp = frame_plan[i]
        fade_in = i > 0
        fade_out = i < len(frame_plan) - 1  # 段内最后一镜不淡出（段间转场由外层处理）
        blocks.append(
            f"""      <Sequence from={{{fp['start']}}} durationInFrames={{{fp['sequence_frames']}}} layout="none">
        <AbsoluteFill style={{{{ opacity: shotOpacity(frame - {fp['start']}, {fp['frames']}, {str(fade_in).lower()}, {str(fade_out).lower()}) }}}}>
          <{name} />
        </AbsoluteFill>
      </Sequence>"""
        )
    code = f"""// AUTO-GENERATED BY MODULE 3 (shot assembler). DO NOT EDIT BY HAND.
import React from 'react';
import {{ AbsoluteFill, Sequence, interpolate, useCurrentFrame }} from 'remotion';
{imports}

const FADE = {SHOT_CROSSFADE_FRAMES};
const clamp = {{ extrapolateLeft: 'clamp', extrapolateRight: 'clamp' }} as const;
const shotOpacity = (local: number, frames: number, fadeIn: boolean, fadeOut: boolean): number =>
  (fadeIn ? interpolate(local, [0, FADE], [0, 1], clamp) : 1) *
  (fadeOut ? interpolate(local, [frames, frames + FADE], [1, 0], clamp) : 1);

export const SegmentScene: React.FC = () => {{
  const frame = useCurrentFrame();
  return (
    <AbsoluteFill>
{chr(10).join(blocks)}
    </AbsoluteFill>
  );
}};
"""
    path = src_dir / f"{comp}.tsx"
    path.write_text(code, encoding="utf-8")
    return path


_IMPORT_RE = re.compile(r"^[ \t]*import\b[^;]*?(?:from\s*)?['\"][^'\"]+['\"][ \t]*;?[ \t]*$", re.MULTILINE | re.DOTALL)
_TRANSITION_RE = re.compile(r"""\btransition\s*:\s*(['"`])[^'"`\n]*\1\s*,?""")
_REMOTION_NAMES = ["AbsoluteFill", "Easing", "Img", "Sequence", "interpolate", "spring", "staticFile", "useCurrentFrame", "useVideoConfig"]
_KIT_NAMES = ["Slot", "useEnter", "ramp", "lerpBox"]


def exported_names(code: str) -> list[str]:
    return [n for n in re.findall(r"export\s+(?:const|function)\s+([A-Za-z_]\w*)", code) if n != "ShotScene"]


def _declares(body: str, name: str) -> bool:
    return re.search(rf"\b(?:const|let|var|function|class|type|interface)\s+{re.escape(name)}\b", body) is not None


def assemble_shot(
    raw_code: str, *, shot_id: str, prev_shot_id: str | None, prev_name: str | None,
    prev_exports: list[str], shared_names: list[str],
    earlier_exports: list[tuple[str, list[str]]] | None = None,
) -> str:
    """模型只写镜头主体；import 和位置框常量由这里确定性地拼在前面。

    小模型最常见的编译错误是导入不存在的 API、把工具函数的来源写错——文件头固定之后这类错误不再可能出现。
    模型自己声明了同名标识符时，对应的导入会被省掉，避免重复声明。
    """
    body = strip_header(raw_code)
    body = _IMPORT_RE.sub("", body)
    body = _TRANSITION_RE.sub("", body)
    # interpolate 没有 `clamp` 选项（小模型常这样写）：true 换成正确的两个选项，false 直接去掉
    body = re.sub(r"\{\s*clamp\s*:\s*true\s*\}", "{ extrapolateLeft: 'clamp', extrapolateRight: 'clamp' }", body)
    body = re.sub(r",\s*\{\s*clamp\s*:\s*false\s*\}", "", body)
    body = body.strip("\n") + "\n"

    def pick(names: list[str]) -> str:
        return ", ".join(n for n in names if not _declares(body, n))

    lines = ["import React from 'react';"]
    for names, mod in ((_REMOTION_NAMES, "remotion"), (["THEME"], "./theme"), (["LAYOUT"], "./layout"),
                       (_KIT_NAMES, "./kit"), (shared_names, "./SharedAssets"),
                       (prev_exports, f"./{prev_name}" if prev_name else ""),
                       *[(names, f"./{stem}") for stem, names in (earlier_exports or [])]):
        chosen = pick(names) if mod else ""
        if chosen:
            lines.append(f"import {{ {chosen} }} from '{mod}';")
    if not _declares(body, "Box"):
        lines.append("import type { Box } from './kit';")
    if not _declares(body, "BOX"):
        lines.append(f"const BOX = LAYOUT.{shot_id};")
    if prev_shot_id and not _declares(body, "PREV_BOX"):
        lines.append(f"const PREV_BOX = LAYOUT.{prev_shot_id};")
    lines.append(HEADER_END)
    return "\n".join(lines) + "\n" + body


def format_tsc_errors(
    err: str, code: str, file_name: str, limit: int = 8, box_ids: dict[str, list[str]] | None = None
) -> str:
    """把 tsc 输出整理成“第几行 + 该行源码 + 报错”，只留前几条，长的类型展开截短。"""
    src = code.splitlines()
    out: list[str] = []
    for m in re.finditer(rf"{re.escape(file_name)}\((\d+),\d+\): error TS\d+: ([^\n]*)", err or ""):
        ln = int(m.group(1))
        line = src[ln - 1].strip() if 1 <= ln <= len(src) else ""
        msg = m.group(2)
        hint = ""
        missing = re.match(r"Property '(\w+)' does not exist on type", msg)
        if missing and box_ids and re.search(rf"\b(?:PREV_)?BOX\.{missing.group(1)}\b", line):
            which = "PREV_BOX" if f"PREV_BOX.{missing.group(1)}" in line else "BOX"
            hint = f"\n    {which} only has these ids: {', '.join(box_ids.get(which, []))}"
            msg = f"`{which}.{missing.group(1)}` does not exist."
        if msg.startswith("No overload matches") and "interpolate(" in line:
            hint = ("\n    interpolate(value, [inStart, inEnd], [outStart, outEnd], options); options may only contain "
                    "extrapolateLeft / extrapolateRight ('clamp' or 'extend') and easing, and the two arrays must have the same length")
        out.append(f"- Line {ln}: {msg[:240]}\n    Code on that line: {line[:200]}{hint}")
        if len(out) >= limit:
            break
    return "\n".join(out) if out else (err or "")[:1500]


def misplaced_hooks(code: str) -> list[str]:
    """Hook 必须每帧都以相同次数调用。提前 `return` 之后、或条件表达式里的 Hook 在单帧预览里不会报错，
    但整片渲染跨帧时会抛 React #310——只能靠静态检查在这里拦住。"""
    out: list[str] = []
    lines = code.splitlines()
    after_return = False
    for i, line in enumerate(lines, 1):
        if re.match(r"^(?:export\s+)?(?:const|function)\s+[A-Z]\w*", line):
            after_return = False
        if re.search(r"^\s+if\s*\(.*\)\s*\{?\s*return\b", line) or (
            re.search(r"^\s+if\s*\(.*\)\s*\{?\s*$", line) and i < len(lines) and lines[i].lstrip().startswith("return")
        ):
            after_return = True
        m = re.search(r"\buse[A-Z]\w*\(", line)
        if not m:
            continue
        if after_return:
            out.append(f"Line {i}: hook `{m.group(0)[:-1]}` is called after an early `return`. Call all hooks at the top of the component, before any `return`.")
        elif re.search(r"\?|&&|\|\|", line[: m.start()]):
            out.append(f"Line {i}: hook `{m.group(0)[:-1]}` is called inside a condition. Call it unconditionally at the top of the component and use the value conditionally.")
    return out[:4]


def lint_shot(code: str, enforce_budget: bool = True) -> list[str]:
    issues: list[str] = misplaced_hooks(code)
    if "export const ShotScene" not in code and "export function ShotScene" not in code:
        issues.append("Missing required named export `export const ShotScene: React.FC`")
    issues.extend(_lint_common(code))
    lines = code.count("\n") + 1
    if enforce_budget and lines > SHOT_LINE_HARD_LIMIT:
        issues.append(
            f"File has {lines} lines; the limit is {SHOT_LINE_BUDGET}. Render repeated items with array `map`, "
            "merge duplicated style objects, drop comments and unused code."
        )
    return issues


def _runaway_repetition(text: str) -> bool:
    """输出末尾是否陷入了重复：最后 24 行去掉数字后几乎是同一行。"""
    tail = [re.sub(r"\d+", "#", ln.strip()) for ln in text.splitlines()[-25:-1] if ln.strip()]
    return len(tail) >= 20 and len(set(tail)) <= 2


def _numbered(code: str) -> str:
    return "\n".join(f"{i:>4}| {line}" for i, line in enumerate(code.splitlines(), 1))


def _align_span(lines: list[str], a: int, b: int, body: list[str], lo: int, hi: int) -> tuple[int, int]:
    """行号偏了一两行时按内容对齐：替换内容的首行 / 末行若与范围附近（而不是范围边界上）的原文相同，
    就把范围的起点 / 终点挪到那一行。lo、hi 是允许挪到的最小起点和最大终点（1 起算，含）。"""
    solid = [x.strip() for x in body if x.strip()]
    if not solid:
        return a, b
    first, last = solid[0], solid[-1]

    def sim(x: str, y: str) -> float:
        return 1.0 if x == y else difflib.SequenceMatcher(None, x, y).ratio()

    def snap(at: int, want: str, candidates: range) -> int:
        # 边界行本身就像替换内容的这一行（原样或小改）：范围没偏，不动
        if sim(lines[at - 1].strip(), want) >= 0.6:
            return at
        scored = [(sim(lines[j - 1].strip(), want), -abs(j - at), j) for j in candidates]
        best = max(scored, default=(0.0, 0, at))
        return best[2] if best[0] >= 0.75 else at

    a = snap(a, first, range(max(lo, a - 4), min(b, a + 4) + 1))
    b = snap(b, last, range(max(a, b - 4), min(hi, b + 6) + 1))
    return a, b


def apply_line_edits(code: str, reply: str, align: bool = False) -> tuple[str | None, str]:
    """应用模型回复。`<code>` 整文件替换；否则按 `<edit start end>` 的行号从后往前替换。
    align=True 时先按内容把偏掉的行号范围对齐（见 _align_span），用于原样应用后编译不过时再试一次。"""
    # 有 <edit> 就按局部修改处理——有的模型会把 <edit> 块再包一层 <code>
    if "<code>" in reply and not re.search(r"<edit\s+start=", reply):
        new_code = _extract_code(reply)
        return (new_code, "full_file") if new_code.strip() else (None, "empty <code> block")

    edits = re.findall(r'<edit\s+start="?(\d+)"?\s+end="?(\d+)"?\s*>\n?(.*?)\n?</edit>', reply, re.DOTALL)
    # 模型把格式说明里的占位文字原样抄进了修改内容：不是代码，整条回复作废
    if any("leave empty to delete the lines" in body for _, _, body in edits):
        return None, "an <edit> block contains the format placeholder text instead of real code"
    if not edits:
        return None, "reply contains neither <ok/>, <edit start=.. end=..> blocks nor a <code> block"
    lines = code.splitlines()
    spans = sorted(((int(a), int(b), body) for a, b, body in edits), key=lambda e: e[0])
    problems = []
    for i, (a, b, _) in enumerate(spans):
        if not 1 <= a <= b <= len(lines):
            problems.append(f"<edit start={a} end={b}> is outside the file (the file has {len(lines)} lines)")
        if i > 0 and a <= spans[i - 1][1]:
            problems.append(f"<edit start={a} end={b}> overlaps the line range of the previous edit")
    if problems:
        return None, "\n".join(problems)
    for idx in range(len(spans) - 1, -1, -1):
        a, b, body = spans[idx]
        new = body.splitlines() if body.strip() else []
        if align and new:
            lo = spans[idx - 1][1] + 1 if idx > 0 else 1
            hi = spans[idx + 1][0] - 1 if idx + 1 < len(spans) else len(lines)
            a, b = _align_span(lines, a, b, new, lo, hi)
        # 小模型常见错误：行号范围只写了一两行，替换内容却把后面的原有代码也重写了一遍。
        # 替换内容的最后一行若与范围之后不远处的某一行原文相同，就把范围延伸到那一行，避免代码重复。
        if len(new) > (b - a + 1) + 2 and new[-1].strip():
            tail = new[-1].strip()
            limit = spans[idx + 1][0] - 1 if idx + 1 < len(spans) else len(lines)
            for j in range(b, min(limit, b + len(new) + 12)):
                if lines[j].strip() == tail and len(tail) > 3:
                    b = j + 1
                    break
        lines[a - 1 : b] = new
    return "\n".join(lines) + "\n", f"{len(spans)} edit(s)"


def _error_weight(err: str | None) -> int:
    """编译报错的轻重：语法错误（TS1xxx，多半是括号被改坏）比类型错误重得多——
    一条语法错误会掩盖后面所有的类型错误，只比条数会选错。"""
    text = err or ""
    return max(1, text.count("error TS")) + (100 if re.search(r"error TS1\d{3}\b", text) else 0)


def pick_line_edit(code: str, reply: str, evaluate: Any) -> tuple[str | None, str]:
    """应用局部修改；原样应用后过不了检查时，再试一次按内容对齐行号的版本，取报错少的那个。

    evaluate(候选代码) -> (处理后的代码, 报错条数；0 表示通过)。不调用模型。
    """
    plain, note = apply_line_edits(code, reply)
    if plain is None:
        return None, note
    plain, n_plain = evaluate(plain)
    if n_plain == 0:
        return plain, note
    aligned, _ = apply_line_edits(code, reply, align=True)
    if aligned is None:
        return plain, note
    aligned, n_aligned = evaluate(aligned)
    if aligned != plain and n_aligned < n_plain:
        return aligned, "line ranges aligned by content; " + note
    return plain, note


def _shot_task_prompt(
    seg_spec: dict[str, Any],
    shot_idx: int,
    comp_name: str,
    fp: dict[str, int],
    *,
    theme_code: str,
    shared_code: str,
    layout_for_shots: dict[str, Any],
    prev_code: str | None,
    prev_name: str | None,
    for_review: bool = False,
    canvas: tuple[int, int] | None = None,
    prev_spec: dict[str, Any] | None = None,
) -> str:
    """镜头的任务输入。for_review=True 时去掉 theme、共享组件和上一镜代码——审片只需要规格和位置框，
    这三块占了输入的大半，每轮重复发送既费额度也挤占小模型的上下文。"""
    shots = seg_spec["shots"]
    shot = shots[shot_idx]
    # 位置框已在 layout.ts 里，规格里去掉重复的 box / box_px，省上下文
    slim = json.loads(json.dumps(shot, ensure_ascii=False))
    for item in slim.get("layout") or []:
        item.pop("box", None)
        item.pop("box_px", None)
    neighbors = []
    if prev_spec:
        where = "" if shot_idx > 0 else " (the last shot of the previous segment; elements with the same id carry on from there)"
        neighbors.append(f"Previous shot {prev_spec['shot_id']}{where}: {str(prev_spec.get('visual_blueprint', ''))[:160]}")
    if shot_idx < len(shots) - 1:
        neighbors.append(f"Next shot {shots[shot_idx + 1]['shot_id']}: {str(shots[shot_idx + 1].get('visual_blueprint', ''))[:160]}")
    parts = [
        f"Write the component file `{comp_name}.tsx` for shot `{shot['shot_id']}` (export `export const ShotScene: React.FC`).",
        f"This shot has {fp['sequence_frames']} frames: the first {fp['frames']} are the shot itself and the last {fp['tail']} are the hand-over buffer into the next shot or segment.",
        *([f"Canvas {canvas[0]}×{canvas[1]} px ({'portrait' if canvas[1] > canvas[0] else 'landscape'}); all coordinates are in this canvas."] if canvas else []),
        *([] if any(layout_for_shots.values()) or not canvas else
          [f"Readable minimum: body text {min_text_px('body', *canvas)}px, small labels (source, axis) {min_text_px('source', *canvas)}px."]),
        f"Goal of this segment: {seg_spec.get('chapter_goal', '')}",
        *neighbors,
        *([] if for_review else [f"[theme.ts (`THEME` is already imported)]\n```ts\n{theme_code}\n```"]),
    ]
    if any(layout_for_shots.values()):
        parts.append(
        "[Boxes] `BOX` is this shot's, `PREV_BOX` is the previous shot's (it does not exist when there is no previous shot):\n```json\n"
        + json.dumps(
            {("BOX" if sid == shot["shot_id"] else "PREV_BOX"): v for sid, v in layout_for_shots.items()},
            ensure_ascii=False, separators=(",", ":"),
        ).replace("},", "},\n")
        + "\n```")
    if not for_review and seg_spec.get("uses_components") and shared_code.strip():
        parts.append(f"[Shared components (already imported; use them where they fit)]\n```tsx\n{shared_code}\n```")
    if not for_review and prev_code and prev_name:
        parts.append(
            f"[Full code of the previous shot `{prev_name}.tsx` (its exported sub-components are already imported and can be reused directly; do not redefine a component with the same name)]\n"
            f"```tsx\n{prev_code}\n```"
        )
    hints = font_hints(shot, layout_for_shots.get(shot["shot_id"], {}))
    if hints:
        parts.append(
            "[Suggested font size (px, already computed from the box and the text length; use it as is and do not make it smaller; when a line does not fit, wrap inside the box instead of shrinking)]\n"
            + ", ".join(f"{k}: {v}" for k, v in hints.items())
        )
    parts.append(f"[Spec of this shot]\n```json\n{json.dumps(slim, ensure_ascii=False, separators=(',', ':'))}\n```")
    if not for_review:
        parts.append("Output the shot code (without imports) inside `<code>...</code>`.")
    return "\n\n".join(parts)


def font_hints(shot: dict[str, Any], boxes: dict[str, Any]) -> dict[str, int]:
    """按位置框和文字长度算出每个文字区域的建议字号（允许折行）——小模型不擅长自己做这类数值估算。"""
    by_region: dict[str, list[str]] = {}
    for t in shot.get("required_texts") or []:
        if isinstance(t, dict) and t.get("region") in boxes and str(t.get("text", "")).strip():
            by_region.setdefault(t["region"], []).append(str(t["text"]))
    return {
        region: int(max(18, min(96, fit_font_px(list(dict.fromkeys(texts)), boxes[region]["w"], boxes[region]["h"]))))
        for region, texts in by_region.items()
    }


def _fingerprint(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _review_frames(seg_id: str, shot_id: str, fp: dict[str, int], has_prev: bool, fps: int = 30) -> list[dict[str, Any]]:
    """本镜头要看的帧（段内帧号）：40% 与 90% 处（stable）；有上一镜时再看开头第 8、20 帧（shot_change）；
    另加每约 0.5 秒一帧的 audit 帧，只用来核对 required_texts，不发图给模型。"""
    picked: dict[int, dict[str, Any]] = {}

    def add(local: float, kind: str) -> None:
        f = fp["start"] + min(max(int(round(local)), 0), fp["frames"] - 1)
        picked.setdefault(f, {"frame": f, "kind": kind, "segment_id": seg_id, "shot_id": shot_id})

    add(fp["frames"] * 0.4, "stable")
    add(fp["frames"] * 0.9, "stable")
    if has_prev:
        for offset in (8, 20):
            if offset < fp["frames"] * 0.4:
                add(offset, "shot_change")
    for offset in audit_offsets(fp["frames"], fps):
        add(offset, "audit")
    return [picked[f] for f in sorted(picked)]


def build_shot(
    seg_spec: dict[str, Any],
    seg_meta: dict[str, Any],
    seg_idx: int,
    shot_idx: int,
    frame_plan: list[dict[str, int]],
    *,
    plan_layout: dict[str, Any],
    project_dir: Path,
    src_dir: Path,
    fps: int,
    model: str,
    max_attempts: int,
    review_rounds: int,
    use_vision: bool,
    reuse_existing: bool,
    prev_report: dict[str, Any] | None,
    extra_feedback: str | None = None,
    canvas: tuple[int, int] | None = None,
    earlier_shots: list[tuple[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """生成并审一个镜头。返回该镜头的记录。

    earlier_shots 是前面各段的全部镜头 [(组件名, 镜头规格)]：段的第一个镜头把上一段最后一镜当作“上一镜”，
    这样跨段延续的元素也能从原位置接上、复用同一个子组件。"""
    seg_id = seg_spec["segment_id"]
    shot = seg_spec["shots"][shot_idx]
    shot_id = shot["shot_id"]
    comp = shot_component(seg_idx, shot_idx)
    shot_file = src_dir / f"{comp}.tsx"
    fp = frame_plan[shot_idx]
    traj = project_dir / "trajectory" / comp

    theme_path, shared_path = src_dir / "theme.ts", src_dir / "SharedAssets.tsx"
    support = [theme_path, src_dir / "layout.ts", src_dir / "kit.tsx", shared_path]
    before = [(c, sp) for c, sp in (earlier_shots or []) if (src_dir / f"{c}.tsx").exists()]
    before += [(shot_component(seg_idx, i), seg_spec["shots"][i]) for i in range(shot_idx)]
    prev_files = [src_dir / f"{c}.tsx" for c, _ in before]
    prev_name = before[-1][0] if before else None
    prev_spec = before[-1][1] if before else None
    prev_code = prev_files[-1].read_text(encoding="utf-8") if prev_files else None
    theme_code = theme_path.read_text(encoding="utf-8")
    shared_code = read_shared_code(src_dir)

    related = [shot_id] + ([prev_spec["shot_id"]] if prev_spec else [])
    layout_for_shots = {sid: plan_layout.get(sid, {}) for sid in related}
    task_prompt = _shot_task_prompt(
        seg_spec, shot_idx, comp, fp,
        theme_code=theme_code, shared_code=shared_code,
        layout_for_shots=layout_for_shots, prev_code=prev_code, prev_name=prev_name, canvas=canvas, prev_spec=prev_spec,
    )
    review_task_prompt = _shot_task_prompt(
        seg_spec, shot_idx, comp, fp,
        theme_code=theme_code, shared_code=shared_code,
        layout_for_shots=layout_for_shots, prev_code=prev_code, prev_name=prev_name, for_review=True, canvas=canvas, prev_spec=prev_spec,
    )
    base_prompt = SHOT_CODER_SYSTEM_PROMPT if plan_layout.get(shot_id) else SHOT_CODER_FREE_SYSTEM_PROMPT
    system_prompt = base_prompt.replace("{crossfade}", str(fp["tail"])).replace("{budget}", str(SHOT_LINE_BUDGET))
    fingerprint = _fingerprint(system_prompt, task_prompt)

    def tsc(extra: Path) -> tuple[bool, str | None]:
        return _run_tsc_check([*support, *prev_files, extra])

    prev_shot_id = prev_spec["shot_id"] if prev_spec else None
    # 全片更早的镜头导出的子组件也可用；同名时以离本镜头最近的为准
    earlier_exports: list[tuple[str, list[str]]] = []
    taken: set[str] = set()
    for pf in reversed(prev_files):
        names = [n for n in exported_names(pf.read_text(encoding="utf-8")) if n not in taken]
        taken.update(names)
        if names:
            earlier_exports.append((pf.stem, names))
    prev_exports = exported_names(prev_code) if prev_code else []
    shared_names = sorted(f.stem[len("Shared_"):] for f in src_dir.glob("Shared_*.tsx"))

    cur_ids = set(plan_layout.get(shot_id, {}))
    prev_ids = set(plan_layout.get(prev_shot_id, {})) if prev_shot_id else set()

    # 规划里指定了由某个共享组件来画的元素：镜头必须用它（直接用，或经由前面镜头导出的子组件），不许自己重画
    bound = {str(it["element_id"]): str(it["component"]) for it in shot.get("layout") or []
             if it.get("component") in shared_names}

    def missing_components(code: str) -> list[str]:
        used = set(re.findall(r"<([A-Z]\w*)", strip_header(code)))
        text = code + "".join(pf.read_text(encoding="utf-8") for pf in prev_files
                              if used & set(exported_names(pf.read_text(encoding="utf-8"))))
        return [
            f"Element `{eid}` must be drawn with the shared component `<{comp}>` (change its look only through its props) "
            "so it looks the same in every shot. Do not redraw it with your own SVG."
            for eid, comp in bound.items() if not re.search(rf"<{comp}\b", text)
        ]

    def normalize(raw_code: str) -> str:
        # 引用了本镜头没有、但上一镜有的位置框（照抄上一镜代码时常见）：改用上一镜的位置，元素留在原地
        raw_code = re.sub(
            r"(?<![A-Za-z_])BOX\.(\w+)",
            lambda m: f"PREV_BOX.{m.group(1)}" if m.group(1) not in cur_ids and m.group(1) in prev_ids else m.group(0),
            raw_code,
        )
        return assemble_shot(raw_code, shot_id=shot_id, prev_shot_id=prev_shot_id, prev_name=prev_name,
                             prev_exports=prev_exports, shared_names=shared_names,
                             earlier_exports=earlier_exports[1:])

    record: dict[str, Any] = {
        "shot_id": shot_id, "component_name": comp, "file": str(shot_file), "fingerprint": fingerprint,
        "passed": False, "reused": False, "attempts": 0, "history": [], "review": None, "warnings": [],
    }

    # ---------- 沿用 ----------
    if reuse_existing and not prev_report and (traj / "record.json").exists():
        try:
            prev_report = json.loads((traj / "record.json").read_text(encoding="utf-8"))
        except ValueError:
            prev_report = None
    reusable = (
        reuse_existing and extra_feedback is None and shot_file.exists() and prev_report
        and prev_report.get("fingerprint") == fingerprint and prev_report.get("passed")
    )
    if reusable:
        code = shot_file.read_text(encoding="utf-8")
        if not lint_shot(code, enforce_budget=False) and tsc(shot_file)[0]:
            print(f"  [{shot_id}] 沿用已有文件", flush=True)
            record.update(prev_report)
            record["reused"] = True
            write_segment_glue(src_dir, seg_idx, shot_idx + 1, frame_plan)
            return record

    # ---------- 接手已有初稿 ----------
    # 续跑时没有这个镜头的完成记录，但磁盘上有一份能通过 Lint + tsc 的文件（上次在它之后的步骤中断，
    # 或输入有不影响编译的小变化）：不重写，直接进入看帧修复，省一次完整的初稿调用。
    adopted = False
    if reuse_existing and extra_feedback is None and not reusable and shot_file.exists():
        code = shot_file.read_text(encoding="utf-8")
        if not lint_shot(code, enforce_budget=False) and tsc(shot_file)[0]:
            adopted = True
            record["passed"] = True
            record["adopted"] = True
            record["overBudget"] = code.count("\n") + 1 > SHOT_LINE_BUDGET
            traj.mkdir(parents=True, exist_ok=True)
            print(f"  [{shot_id}] 接手已有初稿（{code.count(chr(10)) + 1} 行，Lint + tsc PASS），直接看帧", flush=True)

    # ---------- 初稿：通过 Lint + tsc ----------
    if adopted:
        pass
    elif extra_feedback is None or not shot_file.exists():
        if traj.exists():
            shutil.rmtree(traj)
        traj.mkdir(parents=True)
        base_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_prompt},
        ]
        # 每次调用只带“任务 + 当前文件 + 最近一次的问题”，不累积历史：上下文不随重试变长。
        # 编译报错用按行号的局部修改来修（小模型整文件重写容易引入新错）；连续两次修不好就重新起稿。
        follow_up: list[dict[str, Any]] = []
        mode, code, repairs_in_row = "draft", "", 0
        best: tuple[str, int, str | None] | None = None
        box_ids = {"BOX": list(plan_layout.get(shot_id, {})),
                   "PREV_BOX": list(plan_layout.get(prev_shot_id, {})) if prev_shot_id else []}
        for attempt in range(1, max_attempts + 1):
            record["attempts"] = attempt
            raw, truncated = chat_completion_ex(
                base_messages + follow_up, model=model, temperature=0.3 if mode == "draft" else 0.2,
                max_tokens=8192, tag="coder_shot_draft" if mode == "draft" else "coder_shot_repair",
                meta={"shot_id": shot["shot_id"], "attempt": attempt, "mode": mode},
            )
            (traj / f"draft_{attempt}_reply.txt").write_text(raw, encoding="utf-8")
            edit_note = ""
            if mode == "repair" and not truncated:
                def evaluate(cand: str) -> tuple[str, int]:
                    cand = normalize(cand)
                    shot_file.write_text(cand, encoding="utf-8")
                    if lint_shot(cand, enforce_budget=False):
                        return cand, 999
                    ok_, err_ = tsc(shot_file)
                    return cand, 0 if ok_ else _error_weight(err_)

                candidate, edit_note = pick_line_edit(code, raw, evaluate)
                if candidate is not None:
                    code = candidate
            elif not truncated:
                code = normalize(_autofix_static_file(_extract_code(raw)))
            shot_file.write_text(code, encoding="utf-8")
            (traj / f"draft_{attempt}.tsx").write_text(code, encoding="utf-8")
            n_lines = code.count(chr(10)) + 1
            next_mode = "draft"
            if truncated and _runaway_repetition(raw):
                problem = (
                    "Your previous output kept repeating almost the same line at the end until it was cut off. Do not write repeated elements one by one; "
                    "generate them with `Array.from({ length: n }).map((_, i) => ...)` and keep the count at 40 or fewer. Rewrite the complete code."
                )
                follow_up = [{"role": "user", "content": problem}]
            elif truncated:
                problem = (
                    f"Your previous output was cut off and the file is incomplete. Rewrite it as complete code of at most {SHOT_LINE_BUDGET} lines: "
                    "use `map` for repeated elements, merge style objects, write no comments."
                )
                follow_up = [{"role": "user", "content": problem}]
            else:
                # 最后一次尝试不再因为超行数打回：能编译就收下并标记，留给数据筛选决定要不要
                lint = lint_shot(code, enforce_budget=attempt < max_attempts) + missing_components(code)
                ok, err = (False, None) if lint else tsc(shot_file)
                if not lint and ok:
                    record["overBudget"] = n_lines > SHOT_LINE_BUDGET
                    record["passed"] = True
                    record["history"].append({"attempt": attempt, "mode": mode, "ok": True})
                    print(f"  [{shot_id}] {'初稿' if mode == 'draft' else '修编译'} 第 {attempt} 次 -> PASS ({n_lines} 行)", flush=True)
                    break
                if lint:
                    problem = "Static checks failed. Fix these and output the complete code again (without imports):\n" + "\n".join(f"- {x}" for x in lint)
                    follow_up = [
                        {"role": "assistant", "content": f"<code>\n{strip_header(code)}\n</code>"},
                        {"role": "user", "content": problem},
                    ]
                else:
                    n_err = (err or "").count("error TS")
                    if mode == "repair" and best is not None and n_err > best[1]:
                        # 这次修改让报错变多了：丢弃它，回到修改前的版本
                        code, err = best[0], best[2]
                        shot_file.write_text(code, encoding="utf-8")
                        edit_note = "the edit produced more errors and was rolled back to the version before it; change only the lines the errors point at and keep each <edit> range as small as possible"
                    else:
                        best = (code, n_err, err)
                    problem = format_tsc_errors(err or "", code, shot_file.name, box_ids=box_ids)
                    if mode == "repair" and edit_note and "edit(s)" not in edit_note and edit_note != "full_file":
                        problem = f"Your previous edit was not applied: {edit_note}\n" + problem
                    if repairs_in_row < 2:
                        next_mode = "repair"
                        follow_up = [{"role": "user", "content": REPAIR_PROMPT.format(numbered=_numbered(code), errors=problem)}]
                    else:
                        follow_up, best = [], None  # 重新起稿
            repairs_in_row = repairs_in_row + 1 if next_mode == "repair" else 0
            record["history"].append({"attempt": attempt, "mode": mode, "ok": False, "truncated": truncated, "problem": problem[:1500]})
            (traj / f"draft_{attempt}_feedback.txt").write_text(problem, encoding="utf-8")
            print(f"  [{shot_id}] {'初稿' if mode == 'draft' else '修编译'} 第 {attempt} 次 -> {'截断' if truncated else 'FAIL'}", flush=True)
            mode = next_mode
        if not record["passed"]:
            return record
    else:
        record["passed"] = True
        traj.mkdir(parents=True, exist_ok=True)

    write_segment_glue(src_dir, seg_idx, shot_idx + 1, frame_plan)

    # ---------- 看帧修复 ----------
    finished_review = _finished_review(traj) if adopted else None
    if finished_review is not None:
        # 接手的初稿上次已经审到“没问题”：不再重审
        record["review"] = finished_review
        print(f"  [{shot_id}] 上次看帧修复已以“没问题”结束，沿用", flush=True)
    elif review_rounds > 0:
        record["review"] = _review_shot(
            seg_spec, seg_meta, seg_idx, shot_idx, fp,
            task_prompt=review_task_prompt, system_prompt=system_prompt, tsc=tsc, traj=traj, normalize=normalize,
            project_dir=project_dir, src_dir=src_dir, fps=fps, model=model,
            max_rounds=review_rounds, use_vision=use_vision, extra_feedback=extra_feedback,
        )
    final_code = shot_file.read_text(encoding="utf-8")
    record["lines"] = final_code.count("\n") + 1
    record["warnings"] = []  # required_texts 改为按渲染结果核对（见 layout_check.audit_required_texts）
    # 每个镜头做完就落盘：别的镜头中途报错（例如接口余额不足）时，--resume 仍能沿用它
    (traj / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def _canvas_note(stills: dict[int, Path]) -> str:
    """附图的实际尺寸说明（静帧按画布的一半渲染）；量测和位置框里的坐标都按原画布。"""
    try:
        with Image.open(next(iter(stills.values()))) as img:
            w, h = img.size
    except (OSError, StopIteration):
        return "thumbnails at half the canvas size"
    return f"thumbnails {w}×{h}, original canvas {w * 2}×{h * 2}; coordinates in the boxes and measurements are in the original canvas"


def _review_summary(rounds: list[dict[str, Any]], outcome: str, traj: Path) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "rounds": len(rounds),
        "edited": any(str(r["action"]).endswith("edit(s)") or r["action"] == "full_file" for r in rounds),
        "layoutWarningsBefore": len(rounds[0]["layoutWarnings"]),
        "layoutWarningsAfter": len(rounds[-1]["layoutWarnings"]),
        "runtimeErrorsBefore": rounds[0]["runtimeErrors"],
        "runtimeErrorsAfter": 0 if outcome == "reverted" else rounds[-1]["runtimeErrors"],
        "trajectory": str(traj),
        "history": rounds,
    }


def _finished_review(traj: Path) -> dict[str, Any] | None:
    """磁盘上有一份以 `<ok/>` 结束的审片记录时返回它的汇总，否则返回 None。"""
    try:
        rounds = json.loads((traj / "review.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not rounds or rounds[-1].get("action") != "ok":
        return None
    return _review_summary(rounds, "ok", traj)


def _review_shot(
    seg_spec: dict[str, Any],
    seg_meta: dict[str, Any],
    seg_idx: int,
    shot_idx: int,
    fp: dict[str, int],
    *,
    task_prompt: str,
    system_prompt: str,
    tsc: Any,
    traj: Path,
    project_dir: Path,
    src_dir: Path,
    fps: int,
    model: str,
    max_rounds: int,
    use_vision: bool,
    extra_feedback: str | None,
    normalize: Any = lambda c: c,
) -> dict[str, Any]:
    seg_id = seg_spec["segment_id"]
    shot = seg_spec["shots"][shot_idx]
    shot_id = shot["shot_id"]
    comp = shot_component(seg_idx, shot_idx)
    shot_file = src_dir / f"{comp}.tsx"
    seg_comp = f"Segment_{seg_idx + 1}"
    # 预览只渲染到本镜头为止的段（后面的镜头还没写）
    preview_meta = {**seg_meta, "render_frames": fp["start"] + fp["sequence_frames"]}
    entry = write_preview_entry(src_dir, seg_comp, preview_meta)
    frames = _review_frames(seg_id, shot_id, fp, has_prev=shot_idx > 0, fps=fps)

    rounds: list[dict[str, Any]] = []
    good_code: str | None = None
    outcome = "max_rounds"
    notes: list[str] = []
    good_prev: tuple[str, int] | None = None
    prev_issues: list[str] | None = None
    stalled = False

    for round_idx in range(max_rounds + 1):
        code = shot_file.read_text(encoding="utf-8")
        round_dir = traj / f"round_{round_idx}"
        obs = render_segment_preview(project_dir, entry, frames, round_dir, shots=[shot], fps=fps)
        (round_dir / "code.tsx").write_text(code, encoding="utf-8")
        rec: dict[str, Any] = {
            "round": round_idx, "runtimeErrors": len(obs["failures"]),
            "layoutWarnings": obs["layout"]["warnings"], "action": None,
        }
        rounds.append(rec)
        print(
            f"  [{shot_id}] 看帧 第 {round_idx} 轮：{len(obs['stills'])} 帧，异常 {len(obs['failures'])}，"
            f"量测警告 {len(obs['layout']['warnings'])}", flush=True,
        )
        if obs["failures"] and good_code is not None:
            shot_file.write_text(good_code, encoding="utf-8")
            rec["action"], outcome = "reverted_runtime_error", "reverted"
            break
        if not obs["failures"]:
            good_code = code
        with_images = use_vision and bool(obs["stills"])
        n_warn = len(obs["layout"]["warnings"])
        # 改完之后量测警告反而变多：这次修改是退步，撤回并停止（不让模型来回折腾）
        if good_prev is not None and n_warn > good_prev[1] and not obs["failures"]:
            shot_file.write_text(good_prev[0], encoding="utf-8")
            rec["action"], outcome = "reverted_more_warnings", "reverted"
            break
        if not obs["failures"]:
            good_prev = (code, n_warn)
        if round_idx == max_rounds:
            # 最后一次只做不调用模型的复检：渲染不抛异常、量测警告没变多就收下。
            # edited = 改过且复检通过（没有再审一次）；max_rounds = 复检时仍有运行时异常
            rec["action"] = "final_check"
            if not obs["failures"] and any(str(r["action"]).endswith("edit(s)") for r in rounds[:-1]):
                outcome = "edited"
            break
        measurements = _measurement_text(obs)
        if extra_feedback and round_idx == 0:
            measurements = f"[Exception thrown by this shot during the full render (must be fixed)]\n{extra_feedback[:1500]}\n" + measurements

        # ---- 第一步：审片（只看规格、画面、量测，不看代码，只回答有没有问题）----
        forced = bool(obs["failures"]) or bool(extra_feedback and round_idx == 0)
        if not with_images and not n_warn and not forced:
            rec["action"] = "ok"
            rec["note"] = "no images and no measured warnings"
            outcome = "ok"
            break
        earlier = ""
        if notes:
            earlier = "[Issues raised and edited last time (the frames you see now are after that edit)]\n" + "\n".join(f"- {n}" for n in notes[-1].split(" | ")) + "\n\n"
        judge_text = f"{task_prompt}\n\n{earlier}{measurements}\n\n" + (
            f"Frames actually rendered ({_canvas_note(obs['stills'])}):" if with_images else "No frames are attached this time; judge from the measurements only."
        )
        judge_content: list[dict[str, Any]] | str = judge_text
        image_parts: list[dict[str, Any]] = []
        if with_images:
            for f in [f for f in frames if f["frame"] in obs["stills"] and f["kind"] != "audit"][:MAX_IMAGES_PER_ROUND]:
                local = f["frame"] - fp["start"]
                note = "just after the shot change" if f["kind"] == "shot_change" else "settled"
                image_parts.append({"type": "text", "text": f"Frame {local} of this shot ({local / fps:.1f}s, {note}):"})
                image_parts.append({"type": "image_url", "image_url": {"url": encode_image_data_url(obs["stills"][f["frame"]])}})
            judge_content = [{"type": "text", "text": judge_text}, *image_parts]
        verdict, _ = chat_completion_ex(
            [{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": judge_content}],
            model=model, temperature=0.1, max_tokens=1024, tag="coder_shot_judge",
            meta={"shot_id": shot_id, "round": round_idx},
        )
        (round_dir / "judge.txt").write_text(verdict, encoding="utf-8")
        issues = [i.strip() for i in re.findall(r"<issue>(.*?)</issue>", verdict, re.DOTALL) if i.strip()][:3]
        if forced and not issues:
            issues = ["The render threw an exception; see the measurements below."]
        # 审片说没问题，但量测到了文字交叠或被裁：以量测为准（小模型审片偏宽松），把量测结果当作问题清单
        if not issues:
            hard = [w for w in obs["layout"]["warnings"] if re.search(r"\[(text_overlap|text_clipped|required_text_\w+)\]", str(w))]
            if hard:
                issues = [str(w) for w in hard[:3]]
                rec["issuesFromMeasurement"] = True
        rec["issues"] = issues
        if not issues:
            rec["action"] = "ok"
            outcome = "ok"
            break
        # 同样的问题连续两轮都在：模型修不动它，停下来而不是空转
        if prev_issues is not None and len(issues) >= len(prev_issues) and stalled:
            rec["action"], outcome = "no_progress", "no_progress"
            break
        stalled = prev_issues is not None and len(issues) >= len(prev_issues)
        prev_issues = issues

        # ---- 第二步：修改（代码 + 问题清单 → 按行号的局部修改）----
        progress = f"This is edit {round_idx + 1}; at most {max_rounds - round_idx - 1} more edit(s) are allowed after it."
        if notes:
            progress += "\nAlready edited earlier (do not go back and forth on the same spot):\n" + "\n".join(f"- Edit {i}: {n}" for i, n in enumerate(notes, 1))
        fix_text = FIX_PROMPT.format(
            issues="\n".join(f"{i}. {x}" for i, x in enumerate(issues, 1)) + ("\n\n" + measurements if (n_warn or forced) else ""),
            progress=progress, numbered=_numbered(code),
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_prompt},
            {"role": "assistant", "content": "<code>\n(submitted; see the line-numbered file in the next message)\n</code>"},
            # 修改这一步不再附图：问题已经由审片写成文字，再发一遍图片只是多花输入
            {"role": "user", "content": fix_text},
        ]
        new_code: str | None = None
        base = code  # 第二次尝试时可能换成“已应用修改但编译不过”的版本，在它上面修
        for attempt in (1, 2):
            reply, truncated = chat_completion_ex(
                messages, model=model, temperature=0.3, max_tokens=8192, tag="coder_shot_review",
                meta={"shot_id": shot_id, "round": round_idx, "attempt": attempt},
            )
            (round_dir / f"reply_{attempt}.txt").write_text(reply, encoding="utf-8")
            def evaluate(cand: str) -> tuple[str, int]:
                cand = _autofix_static_file(normalize(cand))
                shot_file.write_text(cand, encoding="utf-8")
                if lint_shot(cand, enforce_budget=False):
                    return cand, 999
                ok_, err_ = tsc(shot_file)
                return cand, 0 if ok_ else _error_weight(err_)

            candidate, note = (None, "output truncated") if truncated else pick_line_edit(base, reply, evaluate)
            problem = note
            if candidate is not None:
                candidate = _autofix_static_file(candidate)
                shot_file.write_text(candidate, encoding="utf-8")
                lint = lint_shot(candidate, enforce_budget=False)
                ok, err = (False, None) if lint else tsc(shot_file)
                if not lint and ok:
                    new_code = candidate
                    rec["action"] = note
                    rec["note"] = " | ".join(issues)[:300]
                    notes.append(rec["note"])
                    break
                problem = (
                    "Static checks failed:\n" + "\n".join(lint) if lint
                    else "TypeScript compile failed:\n" + format_tsc_errors(err or "", candidate, shot_file.name)
                )
                shot_file.write_text(code, encoding="utf-8")
            if attempt == 1 and candidate is not None:
                # 修改应用上了但编译不过：保留这次修改，把改完的文件带行号和报错交回去，只修报错处。
                # （原先是撤回后让模型整套重改，报错里的行号却指向模型看不到的那个版本。）
                base = candidate
                rec["repairOnTop"] = True
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": task_prompt},
                    {"role": "assistant", "content": "<code>\n(submitted; see the line-numbered file in the next message)\n</code>"},
                    {"role": "user", "content": REPAIR_PROMPT.format(numbered=_numbered(candidate), errors=problem)},
                ]
            elif attempt == 1:
                messages.append({"role": "assistant", "content": reply if not truncated else "(output was cut off)"})
                messages.append(
                    {"role": "user", "content": "Your edit could not be applied; the file is still the version before it (line numbers unchanged). Give the edit again:\n" + problem}
                )
            else:
                rec["action"], rec["note"] = "edit_rejected", problem[:300]

        if rec["action"] == "ok":
            outcome = "ok"
            break
        if new_code is None:
            outcome = "edit_rejected"
            break

    (traj / "review.json").write_text(json.dumps(rounds, ensure_ascii=False, indent=2), encoding="utf-8")
    return _review_summary(rounds, outcome, traj)


def build_segment(
    seg_spec: dict[str, Any],
    seg_meta: dict[str, Any],
    seg_idx: int,
    *,
    only_shots: dict[int, str] | None = None,
    prev_report: dict[str, Any] | None = None,
    **kw: Any,
) -> dict[str, Any]:
    """顺序生成一段内的各镜头并拼成 Segment_N.tsx。only_shots={镜头下标: 报错} 时只回修这些镜头。"""
    frame_plan = shot_frame_plan(seg_spec, seg_meta, kw["fps"])
    prev_shots = {s.get("shot_id"): s for s in (prev_report or {}).get("shots") or []}
    shots: list[dict[str, Any]] = []
    for shot_idx, shot in enumerate(seg_spec["shots"]):
        if only_shots is not None and shot_idx not in only_shots:
            shots.append(prev_shots.get(shot["shot_id"]) or {"shot_id": shot["shot_id"], "passed": True, "attempts": 0})
            continue
        rec = build_shot(
            seg_spec, seg_meta, seg_idx, shot_idx, frame_plan,
            prev_report=prev_shots.get(shot["shot_id"]),
            extra_feedback=(only_shots or {}).get(shot_idx),
            **kw,
        )
        shots.append(rec)
        if not rec["passed"]:
            break
    passed = len(shots) == len(seg_spec["shots"]) and all(s.get("passed") for s in shots)
    if passed:
        write_segment_glue(kw["src_dir"], seg_idx, len(shots), frame_plan)
    reviews = [s["review"] for s in shots if s.get("review")]
    return {
        "segment_id": seg_spec["segment_id"],
        "component_name": seg_meta["component_name"],
        "file": str(kw["src_dir"] / f"{seg_meta['component_name']}.tsx"),
        "passed": passed,
        "reused": bool(shots) and all(s.get("reused") for s in shots),
        "attempts": sum(int(s.get("attempts") or 0) for s in shots),
        "lines": sum(int(s.get("lines") or 0) for s in shots),
        "warnings": [w for s in shots for w in s.get("warnings") or []],
        "review": {
            "outcome": "ok" if reviews and all(r["outcome"] == "ok" for r in reviews) else ("mixed" if reviews else "none"),
            "rounds": sum(r["rounds"] for r in reviews),
            "edited": any(r["edited"] for r in reviews),
            "layoutWarningsBefore": sum(r["layoutWarningsBefore"] for r in reviews),
            "layoutWarningsAfter": sum(r["layoutWarningsAfter"] for r in reviews),
            "shotOutcomes": {s["shot_id"]: (s.get("review") or {}).get("outcome") for s in shots},
        },
        "shots": shots,
    }


def run_segments(
    plan: dict[str, Any],
    compiled_meta: dict[str, Any],
    *,
    project_dir: Path,
    src_dir: Path,
    model: str = "MiniMax-M4",
    max_attempts: int = 3,
    review_rounds: int = 3,
    use_vision: bool = True,
    max_workers: int = 6,
    reuse_existing: bool = False,
    prev_reports: list[dict[str, Any]] | None = None,
    only: dict[str, dict[int, str]] | None = None,
) -> list[dict[str, Any]]:
    """全片所有镜头按顺序生成。only={segment_id: {镜头下标: 报错}} 时只回修指定镜头。"""
    shutil.copyfile(TEMPLATE_DIR / "kit.tsx", src_dir / "kit.tsx")
    prepare_preview_support(src_dir)
    plan_layout = {
        shot["shot_id"]: {it["element_id"]: dict(zip(("x", "y", "w", "h"), it["box_px"])) for it in shot.get("layout") or [] if it.get("box_px")}
        for seg in plan["segments"] for shot in seg["shots"]
    }
    prev_by_id = {r.get("segment_id"): r for r in (prev_reports or [])}
    jobs = [
        (idx, seg, meta)
        for idx, (seg, meta) in enumerate(zip(plan["segments"], compiled_meta["segments_meta"]))
        if only is None or seg["segment_id"] in only
    ]
    results: list[dict[str, Any]] = []
    if not jobs:
        return results
    # 全片按顺序写：每个镜头都能看到它前面那个镜头（跨段也一样），元素的位置和外观才接得上
    for idx, seg, meta in jobs:
        earlier = [
            (shot_component(j, k), sh)
            for j, other in enumerate(plan["segments"][:idx]) for k, sh in enumerate(other["shots"])
        ]
        results.append(build_segment(
            seg, meta, idx,
            only_shots=(only or {}).get(seg["segment_id"]) if only is not None else None,
            prev_report=prev_by_id.get(seg["segment_id"]),
            plan_layout=plan_layout, project_dir=project_dir, src_dir=src_dir,
            fps=compiled_meta["canvas"]["fps"], model=model, max_attempts=max_attempts,
            canvas=(compiled_meta["canvas"]["width"], compiled_meta["canvas"]["height"]),
            review_rounds=review_rounds, use_vision=use_vision, reuse_existing=reuse_existing,
            earlier_shots=earlier,
        ))
    order = {s["segment_id"]: i for i, s in enumerate(plan["segments"])}
    results.sort(key=lambda r: order[r["segment_id"]])
    return results
