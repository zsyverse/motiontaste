"""任务说明和工具定义。这些文字就是训练样本里的系统提示、用户消息和 tools，推理时必须逐字相同，改动前先确认训练数据也跟着改。

2026-12-11 加了 read_file（模型要能看 compile 生成的 src/theme.ts）。数据转换脚本（data/work/pipeline/trajectory_tools.py）
直接导入这里的 AGENT_SYSTEM 和 AGENT_TOOLS，并把 Codex 读 src/theme.ts、src/Root.tsx 的操作还原成 read_file；
改这里的文字后要重新转换、导出智能体样本。"""
from pathlib import Path

from pipeline.planner_v1 import PLANNER_SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent.parent  # video_pipeline/

AGENT_SYSTEM = """You are a motion-graphics agent working in a Remotion workspace. You design and build one finished video and deliver it in the data format the task describes (video_plan.json, src/Shared.tsx, src/Segment_<N>.tsx). Work like a professional: write the plan, compile it, write the shared components and the segments, render and look at stills, run the audit, revise until the audit accepts it and the picture is good, then render the full video and finish. Use only the tools you are given."""

AGENT_TOOLS = [
    {"name": "write_file", "description": "Create or overwrite a file in the workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace one exact occurrence of `old` with `new` in a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]}},
    {"name": "read_file", "description": "Read a text file of the workspace: video_plan.json or a file under src/ (including the generated src/theme.ts and src/Root.tsx).", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "run", "description": "Run one of the workspace scripts: ./compile.sh, ./validate.sh, ./audit.sh, ./check.sh <frames|full>.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "view_images", "description": "Look at rendered still frames (paths under out/).", "parameters": {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}}}, "required": ["paths"]}},
    {"name": "finish", "description": "Finish the task with a short summary.", "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]

AVAILABLE = '`remotion` (useCurrentFrame, interpolate, spring, Sequence, AbsoluteFill, Easing…), `@remotion/transitions`, `@remotion/shapes`, `@remotion/paths`, `@remotion/motion-blur`, `@remotion/three` + `three` + `@react-three/fiber`, `simplex-noise`, `lucide-react`, Tailwind v4 classes. Fonts already loaded (use these family names): Inter Variable, JetBrains Mono Variable, Space Grotesk Variable, DM Sans Variable, Playfair Display Variable, Orbitron Variable, Noto Sans SC Variable, Noto Serif SC Variable, Nunito Variable, Fredoka Variable, Fraunces Variable, Caveat Variable, Space Mono, Archivo Black, Anton, Bebas Neue, Abril Fatface, DM Serif Display, Instrument Serif, Press Start 2P, VT323.'

TASK = """# Task: make this video as a professional motion designer would, and deliver it in our data format

You are in a Remotion project (this directory is your workspace). Design and build one finished video from the brief below. You decide the visual idea, the layout, the motion and how many times you check and revise. What is fixed is only the **format of the delivery**, because the result becomes training data: the plan teaches a planner model, `Shared.tsx` teaches a model that writes the shared components from the plan, and each segment file teaches a coder model that gets the plan, the theme, `Shared.tsx` and the previous segment.

## Brief (verbatim from the client)

{brief}

## Canvas

{w}×{h}, 30 fps, exactly {dur} s.

## What to deliver

1. `video_plan.json`: the plan of the whole video, in the format described in `PLAN_FORMAT.md` (segments → shots, durations, the on-screen copy in `required_texts`, layout described in words, motion beats, end state). Shot durations must add up to exactly {dur} s. `required_texts` lists only copy a viewer reads as words (titles, labels, captions, values the brief calls out), at most 10 per shot: numbers of an array, table, axis or counter are described in `layout`, not listed.
   Run `./compile.sh` after writing or changing it: it validates the plan and generates `src/theme.ts` (`THEME` and `CANVAS` from your `design_tokens`), `src/Root.tsx` (plays the segments back to back) and `src/LayoutProbe.tsx` (measurement only). Never edit those files.
2. `src/Shared.tsx`: the components and helpers used by more than one segment (the plan's `reusable_components`, the frame/backdrop system, animation helpers). Components may animate.
3. `src/Segment_<N>.tsx`, one file per segment of the plan (`Segment_1.tsx` for `seg_1`, …), each exporting `export const SegmentScene: React.FC`. Frame 0 is the start of that segment; it lasts the segment's duration. It draws the full frame itself (background included) and implements all shots of that segment as the plan describes them.

Import rules (checked by `./validate.sh`): a segment file may import only packages (`react`, `remotion`, `@remotion/*`, `three`/`@react-three/*`, `simplex-noise`, `lucide-react`), `./theme`, `./Shared`, and the previous segment (`./Segment_<N-1>`). `Shared.tsx` may import only packages and `./theme`. No other files in `src/`.

**The plan must match the video.** If you change the video while revising, update `video_plan.json` so it still describes what is on screen, then run `./compile.sh` again.

## Explain your work (this is part of the delivery)

Your explanations become the reasoning a smaller model learns from, so write them for a colleague who will redo the job:

- `video_plan.json` has a top-level `design_notes` string (60–150 words): the visual idea and why it fits this brief, why the video is split into these segments and shots, and what each segment must make clear to the viewer.
- Before each step, write 1–3 sentences in your reply saying what you are about to do and why (e.g. which segment you write next and how it builds on the shared components).
- After you look at stills or the audit output and before you change any file, write what you saw (which frame, which element, what is wrong or what works) and what you will change.

Be concrete: name elements, frames, timings, colours. Avoid empty phrases such as "for a better effect" or "to improve quality".

## Rules for the code

- Available: {available}
- Use colours and fonts from `THEME` where it makes sense; you may add named colours to `design_tokens.palette` in the plan.
- Everything is driven by `useCurrentFrame()`: no CSS transitions/animations, no `Math.random()` (use a seeded function), no timers. No network, no external assets: draw everything in code.
- Render each `required_texts` text as one text element with exactly that text (do not split one text into separately positioned pieces), so the measurement can find it.
- Only read and write inside this workspace (`../../node_modules/` may be read for type definitions).

## How to check your work

- `./check.sh 0,120,450` renders those frames of the whole video to `out/stills/frame_00000.jpeg` etc. (prints `exit=0` on success, or the error). Look at the stills with your image viewing tool, as often as you need.
- `./audit.sh` renders sample frames of every shot and measures them: each `required_texts` text must be on screen, clearly visible and shown long enough; text must not overlap other text, be clipped, or ghost across a shot change. It prints `verdict: ACCEPT`, `REVIEW` (should-fix items) or `REJECT` (must-fix items).
- Before finishing: `./validate.sh` must print `OK`, `./audit.sh` must print `ACCEPT` (or `REVIEW` only for items you judge to be false alarms — say which in your reply), then run `./check.sh full` once to render `out/final.mp4` (must print `exit=0`).

## Quality bar

The result should look like the work of a strong motion-design studio, not a template: a clear visual idea for this subject, considered colour and typography, purposeful motion that explains or sells, clean composition with no overlapping or clipped text, and every text readable long enough. Follow the brief's content, text and timing exactly where it is specific.

When done, reply with a short summary of the visual idea and anything you could not do.
"""


def plan_format() -> str:
    """规划格式说明（PLAN_FORMAT.md）：由规划提示词改写开头和结尾得到。"""
    fmt = PLANNER_SYSTEM_PROMPT
    intro = fmt.split("\n", 1)[0]
    fmt = fmt.replace(intro, "# Plan format (`video_plan.json`)\n\nThe plan is a training target for a planner model, and each segment of it is "
                      "the input a coder model will get, so it must describe everything needed to draw each segment. Write it in this "
                      "format and follow these rules.", 1)
    return fmt.replace("Output exactly one valid JSON object and nothing else.", "The file must be one valid JSON object.")


# 题目带图片（I2V）时任务说明多一节，并把“不用外部素材”换掉；纯文字题目的说明一个字不变。
PROVIDED_IMAGES = """## Provided images

The client supplied these images, and the video must use every one of them. They are in `public/` at the paths below; look at them before you plan.

{media}

- In the plan, register each one in `shared_assets.media_assets` as `{{"asset_id", "role", "sandbox_path", "width", "height"}}` with the values above copied unchanged, and list the ids a segment shows in its `uses_media`.
- In code, show an image with `<Img src={{staticFile('<sandbox_path>')}} />` (`Img` and `staticFile` from `remotion`), or take the path from `MEDIA_ASSETS` in `./theme`. Keep its aspect ratio and do not redraw it in code.
- `./validate.sh` checks that every image is registered in the plan and used in the code.

"""
_NO_ASSETS_RULE = "No network, no external assets: draw everything in code."
_ONLY_MEDIA_RULE = "No network. The only external files are the provided images in `public/`: draw everything else in code."
assert _NO_ASSETS_RULE in TASK and "## Canvas\n" in TASK


def task_text(prompt: str, width: int, height: int, duration_s: int, media: list[dict] | None = None) -> str:
    """任务说明（造数据时写成 TASK.md）。media 是 pipeline.contract.task_media() 的结果；没有图片时和原来逐字相同。"""
    tpl = TASK
    if media:
        from pipeline.contract import media_lines
        tpl = tpl.replace("## Canvas\n", PROVIDED_IMAGES.replace("{media}", media_lines(media).replace("{", "{{").replace("}", "}}")) + "## Canvas\n", 1)
        tpl = tpl.replace(_NO_ASSETS_RULE, _ONLY_MEDIA_RULE)
    return tpl.format(brief=prompt, w=width, h=height, dur=duration_s, available=AVAILABLE)


def user_message(prompt: str, width: int, height: int, duration_s: int, media: list[dict] | None = None) -> str:
    """用户消息的文字部分。带图片的题目，图片紧跟在这段文字后面一起发给模型（见 run.py）。"""
    return task_text(prompt, width, height, duration_s, media) + "\n\n---\n\n" + plan_format()
