"""Stateless tasks. An implementation sees a plan, never a hidden assistant turn."""

import json

from harness import context, four, short
from posttraining.files import require

PLAN = "video_plan.json"
CODE = ("src/Shared.tsx", "src/Segment_1.tsx")
TARGETS = {"plan": (PLAN,), "scene": CODE, "direct": (PLAN, *CODE)}
WRITE = next(t for t in four.TOOLS if t["name"] == "write")
SYSTEM = (
    "Design refined original motion graphics in Remotion. Complete the requested stage in one "
    "write call. Think briefly about composition, timing and accuracy. Return the complete files. "
    "No tool feedback or follow-up turn is available."
)
HEADER = "<|im_start|>assistant\n<think>\n"
STOP = "<|im_end|>\n"


def question(task, mode, plan=None):
    require(mode in TARGETS and (mode == "scene") == (plan is not None), "Incorrect task inputs")
    canvas = task["canvas"]
    w, h, frames = (canvas[k] for k in ("width", "height", "durationInFrames"))
    require(canvas["fps"] == 30 and frames % 30 == 0 and 0 < frames <= 450, "Invalid canvas")
    seconds = frames // 30
    intro = (
        f"## Client brief\n{task['prompt']}\n\n## Canvas\n"
        f"{w}×{h}, 30 fps, exactly {seconds} seconds ({frames} frames). "
        "Use only original graphics. Preserve the exact requested words, numbers and language."
    )
    blocks = [intro]
    if mode == "direct":
        blocks.append(
            "## Delivery\nCreate the entire video in one write with exactly three items, in order: "
            "video_plan.json, src/Shared.tsx, src/Segment_1.tsx. Supply the full contents of each. "
            "The renderer compiles and runs them together."
        )
    if mode in ("plan", "direct"):
        schema = json.dumps(short.plan_shape(w, h, seconds), separators=(",", ":"))
        target = "Write only video_plan.json." if mode == "plan" else "For video_plan.json:"
        blocks.append(
            f"## Plan\n{target} Use this compact structure with your own palette, layout and 2–5 timed "
            "actions. Use one segment. Give design_notes in English (65–90 words). Replace all "
            "placeholders and preserve the original language on screen.\n"
            f"{schema}\n"
            'For visible words list required_texts entries as {"role":"title","text":"exact copy",'
            '"min_read_s":1.5,"region":"main"} where region is a layout element_id.'
        )
    if mode == "scene":
        require(isinstance(plan, str) and isinstance(json.loads(plan), dict), "Invalid plan")
        blocks.append(
            "## Existing video_plan.json\nThis plan has compiled. The scene files do not exist yet. "
            "Keep the plan unchanged.\n" + plan
        )
    if mode in ("scene", "direct"):
        target = (
            "Write both complete files in order:" if mode == "scene" else "In the same write include"
        )
        blocks.append(
            f"## Implementation\n{target} src/Shared.tsx (an empty module 'export {{}};' suffices) "
            "and self-contained src/Segment_1.tsx. Import React from 'react' and AbsoluteFill, "
            "useCurrentFrame and optional interpolate, Easing from 'remotion'. "
            "Export const SegmentScene: React.FC. Drive all motion with useCurrentFrame(). "
            "Clamp bounded interpolation. Put SVG elements in a positioned "
            f'<svg width={{{w}}} height={{{h}}} viewBox="0 0 {w} {h}"> inside AbsoluteFill. '
            "Keep text readable with 6% margins and no overlap. No external assets, CSS animations, "
            "Math.random, network or timers."
        )
    return "\n\n".join(blocks)


def template(user, reply=None):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if reply is not None:
        messages.append(reply)
    return context.resources()[1].render(
        messages=messages,
        tools=[{"type": "function", "function": WRITE}],
        add_generation_prompt=reply is None,
        enable_thinking=True,
    )


def prompt(task, mode, plan=None):
    text = template(question(task, mode, plan))
    require(
        text.endswith(HEADER)
        and text.count("<|im_start|>") == 3
        and text.count(STOP) == 2
        and "<|image_pad|>" not in text
        and "<tool_response>" not in text,
        "Non-isolated question",
    )
    return text
