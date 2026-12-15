"""第 1 步 规划：一次调用写出整份规划（全局设定 + 章节段 + 每个镜头的细节）。

模型同时看到全片所有镜头，元素命名、位置衔接和时长分配才能保持一致。
输出不合格（JSON 不合法、被截断、结构校验不过）时带着报错重问，最多 3 次。
"""

import json
from pathlib import Path
from typing import Any

from .compiler_v1 import FONT_MAP, normalize_and_validate_plan
from .llm import chat_json

def build_planner_user_input(
    prompt: str,
    *,
    task_mode: str = "T2V",
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    target_duration_s: int | None = None,
    media_assets: list[dict[str, Any]] | None = None,
) -> str:
    if media_assets:
        assets_lines = "\n".join(
            f'- {a["asset_id"]}: role="{a["role"]}", sandbox_path="{a["sandbox_path"]}", size={a["width"]}x{a["height"]}'
            for a in media_assets
        )
    else:
        assets_lines = "none"

    from math import gcd

    g = gcd(width, height) or 1
    aspect = f"{width // g}:{height // g}"
    orientation = "landscape" if width > height else ("portrait" if height > width else "square")
    aspect = f"{aspect} {orientation}"

    dur_desc = (
        f"approx ~{target_duration_s}s (flexible ±20%, prioritize natural pacing)"
        if target_duration_s
        else "auto (decide natural total duration & segment count based on content)"
    )

    return (
        f"[Task Mode] {task_mode}\n"
        f"[Canvas] {width}x{height} ({aspect}), {fps}fps, target_duration_s: {dur_desc}\n"
        "[Language] On-screen copy (required_texts) must be in the same language as the [User Prompt]. "
        "Copy given in quotation marks in the prompt is used verbatim and never translated.\n"
        f"[Input Media Assets]\n{assets_lines}\n"
        f"[Audio Cues] null\n"
        f"[User Prompt]\n{prompt}\n"
    )


PLANNER_SYSTEM_PROMPT = """You are a motion-graphics director. Turn the user's video request into one complete **video plan JSON**: the global style, the shared assets, and a detailed spec for every shot. The plan is handed to a coding model that writes one shot at a time. It cannot see the picture in your head; it can only place things and check itself against what you write.

[Structure]
1. Segments: each `segment` lasts 10-15 seconds and holds 2-3 `shots`. A video of 15 seconds or less uses a single `segment` (1-3 shots). Cut segments only at narrative scene changes.
2. Durations follow content, never an even split: a shot with a long text to read or several staged motions gets more time; a single simple motion gets less (2.5-3.5s). The shots' `duration_s` values add up to the target duration.
3. `transition_out` of a segment: use `"continue"` when the next segment carries on with the same elements (a plain dissolve, nothing slides); use `"slide_left"` or `"slide_right"` only for a real change of scene. `duration_frames` is 12-24.

[Consistency across the whole video]
4. One object, one name: an element that appears in more than one shot keeps the **same `element_id` in every shot of the video**, including across segments. Never rename it (`torus` stays `torus`, not `torus_model`).
5. No jumps: when a shot starts, every element carried over from the previous shot is where the previous shot left it; this shot's `placement` is where it ends up. Only change an element's placement when a motion beat moves or resizes it. This also holds for the first shot of a new segment.
6. A shape or container that appears in 2 or more segments is declared in `reusable_components` (`component_name` in PascalCase, at most 4); each segment lists the ones it uses in `uses_components`, and every layout element drawn by one names it in `component` (the same element always names the same component). Give each component the props needed for every state the video shows (for example `progress`, `zoom`, `highlight`).

[Global style]
0. `design_notes` (60-150 words, written first): the visual idea and why it fits this request, why the video is split into these segments and shots, and what each segment must make clear to the viewer. Be concrete (elements, colours, timing), no empty phrases.
7. Rewrite vs. keep: when the request is short or vague, fill in palette, visual motifs and pacing. Find one visual idea that belongs to this subject (its own objects, materials, diagrams or lettering) and carry it through the whole video; avoid generic looks such as white text on black, or every element sitting in its own glowing card or panel. When the request gives colours, fonts, copy or a shot list, keep them exactly.
8. `design_tokens`: a hex palette (contrast between `bg` and `text_primary` at least 4.5; `accent` must be #RRGGBB; you may add extra named #RRGGBB colours for the main objects, e.g. `"ring": "#FF7A6B"`, and refer to them by name in `visual_spec`), fonts chosen from the list below (use the font the request names when it is in the list), the title-to-body size ratio (1.8-2.8) and the spring damping.
   Fonts: {fonts}
9. Input images are registered in `media_assets` with the given width and height copied unchanged.

[Every shot]
10. `layout`: the main on-screen elements of the shot (a title counts), each with `element_id`, `what` (what it is and how it looks), and `placement`: in words, where it sits in the shot's **settled state** and roughly how big it is (e.g. "left half, vertically centred, about 40% of the canvas width"). Do not give numeric coordinates; the coder lays out the pixels.
   - Compose the frame as a designer would for this subject: one clear main subject, a deliberate hierarchy, and space used on purpose. Text must not overlap other text. For an element that sits inside a container, write the parent's `element_id` in `inside`; otherwise null.
   - Body text is at least 2.4% of the canvas's shorter side (about 26px when the shorter side is 1080) and may wrap.
11. `required_texts`: the copy a viewer reads as words (titles, labels, captions, and the values the request calls out), in the language of the user prompt; copy given in quotation marks is used verbatim. Do not list every number of an array, table, axis, index or counter: describe those in `layout` instead. At most 10 per shot. `min_read_s >= max(1.2, word_count * 0.3)` and no longer than the shot. `region` is the `element_id` the text sits in.
12. `motion_beats`: 2-5 beats in time order; `shot_time_s` is in seconds from the start of the shot. Stagger entrances and never leave more than 1 second without motion. The last 0.5 seconds of a segment's final shot hold a stable composition (except in the last segment).
13. `end_state`: 2-4 statements that can be checked directly against the picture (what is where, what connects to what, which value is shown). No feelings or adjectives.
14. `visual_blueprint` (at most 150 words) describes the picture concretely enough to draw it: the composition, how the main subject is drawn, colours, and what moves; each `action` is at most 40 words. Write every descriptive field in English.

[Output JSON structure]
{{
  "version": "1.0",
  "design_notes": "string",
  "meta_canvas": {{ "width": 1920, "height": 1080, "aspect_ratio": "16:9", "fps": 30, "task_mode": "T2V" }},
  "design_tokens": {{
    "theme_name": "string",
    "palette": {{ "bg": "#09090B", "surface": "#18181B", "border": "rgba(255, 255, 255, 0.12)", "text_primary": "#FAFAFA", "text_muted": "#A1A1AA", "accent": "#8B5CF6" }},
    "typography": {{ "font_title": "Inter", "font_body": "Inter", "title_body_scale": 2.2 }},
    "motion_personality": {{ "preset": "string", "spring_config": {{ "damping": 14, "stiffness": 130, "mass": 0.9 }} }},
    "safe_margin_ratio": 0.06
  }},
  "shared_assets": {{
    "global_stage": {{ "backdrop_style": "string", "backdrop_motion": "string", "persistent_hud": {{ "enabled": true, "type": "top_thin_progress_bar", "color_token": "accent" }} }},
    "media_assets": [],
    "reusable_components": [ {{ "component_name": "GlassAppWindow", "purpose": "string", "props_spec": "string", "visual_spec": "string" }} ],
    "audio_cues": null
  }},
  "segments": [
    {{
      "segment_id": "seg_1",
      "chapter_goal": "string",
      "uses_media": [],
      "uses_components": [],
      "transition_out": {{ "type": "continue", "duration_frames": 16 }},
      "shots": [
        {{
          "narrative_role": "hook",
          "duration_s": 5.0,
          "visual_blueprint": "string",
          "layout": [
            {{ "element_id": "headline", "what": "main title", "placement": "top left, about half the width", "inside": null }},
            {{ "element_id": "main_stage", "what": "string", "placement": "string", "inside": null, "component": "GlassAppWindow" }}
          ],
          "required_texts": [ {{ "role": "headline", "text": "string", "min_read_s": 2.5, "region": "headline" }} ],
          "motion_beats": [ {{ "shot_time_s": [0.0, 1.2], "action": "string" }} ],
          "end_state": [ "string" ]
        }}
      ]
    }}
  ]
}}

Output exactly one valid JSON object and nothing else.""".format(fonts=", ".join(f'"{name}"' for name in FONT_MAP))


def _ask_json(
    system: str, user: str, *, model: str, tag: str, check: Any, max_retries: int, label: str
) -> dict[str, Any]:
    """问模型要一个 JSON 对象并用 check(obj) -> 错误列表 校验；不合格就带着错误重问。"""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    errors: list[str] = []
    for attempt in range(1, max_retries + 1):
        try:
            obj = chat_json(messages, model=model, temperature=0.35, max_tokens=40960, tag=tag, meta={"step": label, "attempt": attempt})
        except ValueError as exc:
            errors = [str(exc)]
            print(f"[模块 1 {label}] 第 {attempt} 次回复不是合法 JSON: {exc}", flush=True)
            hint = "Your previous reply was not a valid JSON object (or it was cut off for being too long). Output the complete, valid JSON again, with tighter descriptions."
            if messages[-1]["role"] == "user" and messages[-1]["content"].startswith("Your previous reply was not a valid JSON"):
                messages[-1]["content"] = hint
            else:
                messages.append({"role": "user", "content": hint})
            continue
        errors = check(obj)
        if not errors:
            print(f"[模块 1 {label}] 第 {attempt} 次通过校验", flush=True)
            return obj
        print(f"[模块 1 {label}] 第 {attempt} 次未通过校验 ({len(errors)} 条): {errors[:3]}", flush=True)
        messages.append({"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)})
        messages.append(
            {"role": "user", "content": "The JSON failed validation. Fix every problem below and output the complete JSON again:\n" + "\n".join(f"- {e}" for e in errors)}
        )
    raise ValueError(f"Planner {label} failed validation after {max_retries} attempts: {errors}")


def plan_video_v1(
    prompt: str,
    *,
    task_mode: str = "T2V",
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    target_duration_s: int | None = None,
    media_assets: list[dict[str, Any]] | None = None,
    model: str = "MiniMax-M4",
    max_retries: int = 3,
    out_path: Path | None = None,
    max_workers: int = 6,  # 不再使用，保留参数以兼容调用方
) -> dict[str, Any]:
    """一次调用写出整份规划（全局设定 + 每个镜头的细节）。

    模型同时看到所有镜头，元素命名、位置衔接和时长分配才能全片一致；
    数值上的小错（总时长、位置框）由编译器确定性纠正，只有结构性错误才带着报错重问。
    """
    user_msg = build_planner_user_input(
        prompt, task_mode=task_mode, width=width, height=height, fps=fps,
        target_duration_s=target_duration_s, media_assets=media_assets,
    )

    def prepare(obj: dict[str, Any]) -> dict[str, Any]:
        """把模型输出整理成编译器要的形状：总时长按比例缩放到目标，镜头起止时间由 duration_s 累加。"""
        plan = json.loads(json.dumps(obj, ensure_ascii=False))
        shots = [sh for seg in plan.get("segments") or [] if isinstance(seg, dict)
                 for sh in seg.get("shots") or [] if isinstance(sh, dict)]
        durs = []
        for sh in shots:
            try:
                durs.append(max(0.5, float(sh.get("duration_s", 4.0))))
            except (TypeError, ValueError):
                durs.append(4.0)
        total = sum(durs)
        if target_duration_s and shots and abs(total - target_duration_s) > 0.05 * target_duration_s:
            scale = target_duration_s / total
            scaled = [max(2.0, round(d * scale * 2) / 2) for d in durs]
            scaled[-1] = max(2.0, round((scaled[-1] + target_duration_s - sum(scaled)) * 2) / 2)
            plan["duration_autofix"] = f"shot durations rescaled from {total:.1f}s to {sum(scaled):.1f}s"
            durs = scaled
        it = iter(durs)
        for idx, seg in enumerate(plan.get("segments") or []):
            if not isinstance(seg, dict):
                continue
            seg["segment_id"] = str(seg.get("segment_id") or f"seg_{idx + 1}")
            cursor = 0.0
            for sh in seg.get("shots") or []:
                if not isinstance(sh, dict):
                    continue
                dur = next(it)
                sh.pop("duration_s", None)
                sh["local_start_s"], sh["local_end_s"] = round(cursor, 2), round(cursor + dur, 2)
                cursor += dur
        plan["meta_canvas"] = {**(plan.get("meta_canvas") or {}), "width": width, "height": height, "fps": fps, "task_mode": task_mode}
        if media_assets:
            plan.setdefault("shared_assets", {})["media_assets"] = media_assets
        return plan

    def check(obj: dict[str, Any]) -> list[str]:
        ok, errs = normalize_and_validate_plan(prepare(obj), target_duration_s=target_duration_s, require_layout=True)
        return [] if ok else errs

    obj = _ask_json(
        PLANNER_SYSTEM_PROMPT, user_msg, model=model, tag="planner",
        check=check, max_retries=max_retries, label="plan",
    )
    plan = prepare(obj)
    ok, errors = normalize_and_validate_plan(plan, target_duration_s=target_duration_s, require_layout=True)
    if not ok:
        raise ValueError(f"Plan failed validation: {errors}")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return plan
