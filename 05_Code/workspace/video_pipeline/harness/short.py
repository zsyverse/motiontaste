"""Four tools with a single-segment T2V brief. The full profile handles longer jobs."""

import json
import sys
from contextlib import contextmanager

from . import four, run, three

REASONING = """
Think briefly before each action. Aim for 100–300 reasoning tokens on design and timing, 40–160 on code and 20–90 on repairs. For finish, check the brief in one short sentence before acting. No code drafts or repetitive checking in reasoning. These are soft targets. Always give complete, readable code."""


def plan_shape(width, height, duration):
    """Schema for a short plan. The model fills in the brief-specific fields."""
    mid = round(duration / 2, 2)
    return {
        "design_notes": "REQUIRED: write 65–90 English words on the specific design, staging and timing",
        "meta_canvas": {"width": width, "height": height, "fps": 30, "task_mode": "T2V"},
        "design_tokens": {"palette": {"bg": "#102438", "text_primary": "#FFFFFF", "accent": "#FFCA42"}},
        "shared_assets": {"media_assets": [], "reusable_components": []},
        "segments": [
            {
                "segment_id": "seg_1",
                "uses_media": [],
                "uses_components": [],
                "shots": [
                    {
                        "narrative_role": "hook",
                        "duration_s": duration,
                        "visual_blueprint": "subject and look",
                        "layout": [
                            {
                                "element_id": "main",
                                "what": "subject",
                                "placement": "center",
                                "inside": None,
                            }
                        ],
                        "motion_beats": [
                            {"shot_time_s": [0, mid], "action": "motion A"},
                            {"shot_time_s": [mid, duration], "action": "motion B"},
                        ],
                        "required_texts": [],
                        "end_state": ["final composition"],
                    }
                ],
            }
        ],
    }


def brief_v1(prompt, width, height, duration_s, media=None):
    if media or duration_s > 15:
        return four.brief(prompt, width, height, duration_s, media)
    frames = round(duration_s * 30)
    schema = json.dumps(plan_shape(width, height, duration_s), separators=(",", ":"))
    return f"""## Client brief
{prompt}

## Canvas
{width}×{height}, 30 fps, exactly {duration_s} seconds ({frames} frames). Use only original graphics.

## Workflow
1. First write ONLY video_plan.json. Use this compact structure with your own palette, subject, layout and 2–5 timed actions. Use one segment, usually one continuous shot. Start with design_notes in English (65–90 words, even for a non-English brief). Preserve the original language for on-screen words. Replace all placeholders and keep other fields concise.
{schema}
For visible words list required_texts entries as {{"role":"title","text":"exact copy","min_read_s":1.5,"region":"main"}} where region is a layout element_id. Keep the requested language, exact spelling and capitalization. Choose sufficient reading time.
2. Next write BOTH complete files in one write, items in order: src/Shared.tsx containing 'export {{}};' and self-contained src/Segment_1.tsx. Import React from 'react', AbsoluteFill, useCurrentFrame and optional interpolate, Easing from 'remotion'. Export const SegmentScene: React.FC. Use 50–100 clear lines of TSX with arrays, loops and small drawing helpers as needed.
3. Use useCurrentFrame() for all motion. Stagger entrances and animate through the whole timeline. Clamp bounded numeric interpolation. Put every SVG element in a positioned <svg width={{{width}}} height={{{height}}} viewBox="0 0 {width} {height}"> inside AbsoluteFill. Position each text phrase in one readable element, with 6% margins, strong contrast and no overlap. No external assets, CSS animation, Math.random, network or timers.
4. Inspect automatic previews and check subject, timing, direction and copy. Fix errors with edit using exact unique old strings. Only if needed, view one frame (global 0–{frames - 1}) or one file by path. On ACCEPT and a correct result, finish alone with a brief summary. Only finish produces the MP4."""


def brief(prompt, width, height, duration_s, media=None):
    text = brief_v1(prompt, width, height, duration_s, media)
    if media or duration_s > 15:
        return text
    return text + (
        '\nExact edit syntax: {"items":[{"path":"src/Segment_1.tsx","old":"existing text","new":"replacement"}]}. '
        "Repeat path, old and new inside every edit item. The only top-level key is items. "
        "Skip optional changes when the preview already meets the brief."
    )


class OriginalStudio(four.Studio):
    def feedback(self):
        result = super().feedback()
        text = result.get("result", "")
        if text.startswith("OK:") and "\nMissing files: src/Shared.tsx, src/Segment_1.tsx." in text:
            # No dependency on generated theme.ts in self-contained one-segment briefs.
            result["result"] = (
                text.splitlines()[0] + "\nMissing files: src/Shared.tsx, src/Segment_1.tsx. "
                "Write both together now. Use export {}; then a self-contained SegmentScene."
            )
        return result


EDIT_REMINDER = (
    "\nIf ACCEPT meets the brief, finish now. For another edit include path in EVERY item, "
    'even for the same file. Example: {"items":[{"path":"src/Segment_1.tsx","old":"...","new":"..."}]}.'
)


class Studio(OriginalStudio):
    def _edit(self, args):
        result = super()._edit(args)
        if result.get("result", "").startswith("Saved "):
            result["result"] += EDIT_REMINDER
        return result


@contextmanager
def profile(*, message=brief, repeat_edit_path=True):
    previous = run.SHORT_REASONING
    try:
        run.SHORT_REASONING = REASONING
        workspace = Studio if repeat_edit_path else OriginalStudio
        with three.profile(system=four.SYSTEM, tools=four.TOOLS, workspace=workspace, message=message):
            yield
    finally:
        run.SHORT_REASONING = previous


def main():
    with profile():
        run.main(
            [
                "--model",
                "deepseek-flash",
                "--max-steps",
                "12",
                "--max-tokens",
                "12288",
                *([] if "--no-thinking" in sys.argv else ["--reasoning-style", "short"]),
                *sys.argv[1:],
            ]
        )


if __name__ == "__main__":
    main()
