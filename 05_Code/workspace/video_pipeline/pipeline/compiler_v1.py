"""v1.0 模块 2：极简结构校验 + 自动规范化 + 全局主题/舞台编译器

设计原则：
- 能用规则确定性修正的细节（字体大小写、min_read_s 越界、末段转场误填、尾帧稳态补齐），
  由编译器直接静默修正，不再浪费 LLM 重试；
- 仅对真正影响架构的结构性硬错误（段长越界、总时长偏离目标、色板非法或 WCAG 对比度不足、未声明资产引用）打回重采。

编译产物：
- src/theme.ts（锁死设计令牌 + staticFile() 资产路径 + TransitionSeries 重叠帧补偿）
- src/GlobalStage.tsx（常驻动态背景层 + 顶层细进度条 HUD）
"""

import json
import math
import re
from pathlib import Path
from typing import Any

HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

# 规划里可以选的字体名 -> CSS font-family。都是项目里装了并在 renderer/template/index.ts 里加载的字体。
_SANS, _SERIF = '"Inter Variable", "Noto Sans SC Variable", sans-serif', '"Noto Serif SC Variable", serif'
FONT_MAP = {
    "Inter": _SANS,
    "DM Sans": f'"DM Sans Variable", {_SANS}',
    "Plus Jakarta Sans": f'"DM Sans Variable", {_SANS}',  # 没装这款，用最接近的 DM Sans
    "Space Grotesk": f'"Space Grotesk Variable", {_SANS}',
    "Nunito": f'"Nunito Variable", {_SANS}',
    "Fredoka": f'"Fredoka Variable", {_SANS}',
    "Archivo Black": f'"Archivo Black", {_SANS}',
    "Anton": f'"Anton", {_SANS}',
    "Bebas Neue": f'"Bebas Neue", {_SANS}',
    "Orbitron": f'"Orbitron Variable", {_SANS}',
    "Playfair Display": f'"Playfair Display Variable", {_SERIF}',
    "Fraunces": f'"Fraunces Variable", {_SERIF}',
    "DM Serif Display": f'"DM Serif Display", {_SERIF}',
    "Instrument Serif": f'"Instrument Serif", {_SERIF}',
    "Abril Fatface": f'"Abril Fatface", {_SERIF}',
    "Caveat": f'"Caveat Variable", {_SANS}',
    "JetBrains Mono": '"JetBrains Mono Variable", "Space Mono", monospace',
    "Space Mono": '"Space Mono", "JetBrains Mono Variable", monospace',
    "Press Start 2P": '"Press Start 2P", "Space Mono", monospace',
    "VT323": '"VT323", "Space Mono", monospace',
    "Noto Sans SC": '"Noto Sans SC Variable", "Inter Variable", sans-serif',
    "Noto Serif SC": '"Noto Serif SC Variable", "Playfair Display Variable", serif',
}
_FONT_BY_KEY = {re.sub(r"[^a-z0-9]", "", k.lower()): k for k in FONT_MAP}


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _relative_luminance(hex_color: str) -> float:
    r, g, b = _hex_to_rgb(hex_color)
    def chan(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
    return 0.2126 * chan(r) + 0.7152 * chan(g) + 0.0722 * chan(b)


def wcag_contrast_ratio(hex_a: str, hex_b: str) -> float:
    la = _relative_luminance(hex_a)
    lb = _relative_luminance(hex_b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _box_overlap(a: list[float], b: list[float]) -> float:
    """两个 [x, y, w, h] 的交叠面积占较小者面积的比例。"""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    smaller = min(a[2] * a[3], b[2] * b[3])
    return (w * h) / smaller if w > 0 and h > 0 and smaller > 0 else 0.0


SMALL_TEXT_ROLE_RE = re.compile(r"source|credit|attribution|footnote|footer|legal|disclaimer|axis|tick|unit", re.I)


def text_units(text: str) -> float:
    """文字宽度的粗估，单位是字号：汉字等宽字符算 1，拉丁字母和数字平均约 0.58。"""
    return sum(1.0 if ord(ch) > 0x2E7F else 0.58 for ch in str(text)) or 1.0


def _fit_one(text: str, w: float, h: float) -> int:
    """一条文字在 w×h 像素的框里能用的最大字号（允许折行）。"""
    words = text.split() if not any(ord(ch) > 0x2E7F for ch in text) else list(text)
    longest_word = max((text_units(x) for x in words), default=1.0)
    total = text_units(text)
    for size in range(96, 7, -2):
        if longest_word * size > w * 0.95:
            continue
        if total * size <= w * 0.92:
            if size <= h * 0.62:
                return size
            continue
        lines = math.ceil(total * size / (w * 0.92) * 1.15)  # 折行后行尾参差，多留 15%
        if lines * size * 1.25 <= h * 0.9:
            return size
    return 8


def fit_font_px(texts: list[str], w: float, h: float) -> int:
    """一个区域里的全部文字都放得下的最大字号。多条文字时取“上下堆叠”和“左右并排”两种摆法里较大的。"""
    texts = [t for t in texts if str(t).strip()]
    if not texts:
        return 96
    n = len(texts)
    if n == 1:
        return _fit_one(texts[0], w, h)
    stacked = min(_fit_one(t, w, h / n) for t in texts)
    side = min(_fit_one(t, w / n * 0.9, h) for t in texts)
    return max(stacked, side)


def min_text_px(role: str, width: int, height: int) -> int:
    """成片里读得清的最小字号：正文为画布短边的 2.4%（1080 短边 26px），来源/坐标轴等小字 1.7%。"""
    short = min(width, height)
    return round(short * (0.017 if SMALL_TEXT_ROLE_RE.search(role or "") else 0.024))


def _normalize_shot_layout(
    shot: dict[str, Any], name: str, shot_dur: float, *, width: int, height: int, margin: float, required: bool
) -> list[str]:
    """规范化并校验单个 shot 的 layout / end_state / motion_beats，返回硬错误列表。

    能确定性修的直接修：包围盒夹进安全边距、补上像素坐标 box_px、节拍时间夹进 shot 时长、
    指向不存在元素的 region / inside 置空。只有元素互相重叠、主体太小、缺字段才打回。
    """
    errors: list[str] = []

    # 动效节拍：时间夹进 [0, shot 时长] 并按开始时间排序
    beats = [b for b in (shot.get("motion_beats") or []) if isinstance(b, dict)]
    for beat in beats:
        span = beat.get("shot_time_s")
        if isinstance(span, list) and len(span) == 2:
            t0 = min(max(_to_float(span[0], 0.0), 0.0), shot_dur)
            t1 = min(max(_to_float(span[1], shot_dur), t0), shot_dur)
            beat["shot_time_s"] = [round(t0, 2), round(t1, 2)]
        else:
            beat["shot_time_s"] = [0.0, round(shot_dur, 2)]
    beats.sort(key=lambda b: b["shot_time_s"][0])
    shot["motion_beats"] = beats
    if not beats:
        errors.append(f"{name}.motion_beats must contain at least one beat")

    # 验收陈述
    end_state = [str(x).strip() for x in (shot.get("end_state") or []) if str(x).strip()]
    if end_state or "end_state" in shot:
        shot["end_state"] = end_state[:5]
    if required and not end_state:
        errors.append(f"{name}.end_state must list 2~4 checkable statements about the final picture")

    # 空间布局
    raw = shot.get("layout")
    if not isinstance(raw, list) or not raw:
        if required:
            errors.append(f"{name}.layout must list the main on-screen elements")
        return errors

    # 2026-12-10 起规划只用文字写位置（placement），不给数值位置框：只校验 id，排版交给写代码的模型
    if not any(isinstance(it, dict) and "box" in it for it in raw):
        items = [it for it in raw if isinstance(it, dict)]
        for idx, it in enumerate(items):
            it["element_id"] = str(it.get("element_id") or f"el_{idx + 1}")
        ids = [it["element_id"] for it in items]
        if len(set(ids)) != len(ids):
            errors.append(f"{name}.layout has duplicate element_id values")
        for it in items:
            if it.get("inside") not in ids or it.get("inside") == it["element_id"]:
                it["inside"] = None
        for rt in shot.get("required_texts") or []:
            if isinstance(rt, dict) and rt.get("region") not in ids:
                rt.pop("region", None)
        shot["layout"] = items
        shot.pop("text_fit", None)
        shot.pop("layout_autofix", None)
        return errors

    items: list[dict[str, Any]] = []
    autofix: list[str] = []
    for idx, item in enumerate(raw):
        box = item.get("box") if isinstance(item, dict) else None
        if not isinstance(box, list) or len(box) != 4:
            errors.append(f"{name}.layout[{idx}].box must be [x, y, w, h] with values in 0~1")
            continue
        x, y, w, h = (_to_float(v, -1.0) for v in box)
        # 确定性纠正两种常见的数值错误（小模型尤其常见），纠正记在 layout_autofix 里：
        # 1) 写成了 [x1, y1, x2, y2] 两个角点；2) 宽高略微伸出画布。
        if (x + w > 1.01 or y + h > 1.01) and min(x, y) >= -0.01:
            if w > x + 0.02 and h > y + 0.02 and w <= 1.01 and h <= 1.01:
                w, h = w - x, h - y
                autofix.append(f"{item.get('element_id')}: box read as two corners [x1,y1,x2,y2]")
            elif 1 - x > 0.05 and 1 - y > 0.05:
                w, h = min(w, 1 - x), min(h, 1 - y)
                autofix.append(f"{item.get('element_id')}: box clipped to the canvas")
        # 细线类元素（分隔线、连线）宽或高写得太小：加粗到画布的 2%
        if 0 < w <= 0.02 or 0 < h <= 0.02:
            w, h = max(w, 0.02), max(h, 0.02)
            autofix.append(f"{item.get('element_id')}: thin box thickened to 2% of the canvas")
        if min(x, y) < -0.01 or w <= 0.01 or h <= 0.01 or x + w > 1.01 or y + h > 1.01:
            errors.append(f"{name}.layout[{idx}].box {box} is not a valid normalized box inside the canvas")
            continue
        # 夹进安全边距（顶部进度条之下），尺寸超出时缩小
        w, h = min(w, 1 - 2 * margin), min(h, 1 - 2 * margin)
        x = min(max(x, margin), 1 - margin - w)
        y = min(max(y, margin), 1 - margin - h)
        item["element_id"] = str(item.get("element_id") or f"el_{idx + 1}")
        item["box"] = [round(x, 3), round(y, 3), round(w, 3), round(h, 3)]
        item["box_px"] = [round(x * width), round(y * height), round(w * width), round(h * height)]
        items.append(item)
    if errors:
        return errors

    ids = {it["element_id"] for it in items}
    if len(ids) != len(items):
        errors.append(f"{name}.layout has duplicate element_id values")
    for it in items:
        if it.get("inside") not in ids or it.get("inside") == it["element_id"]:
            it["inside"] = None
    for rt in shot.get("required_texts") or []:
        if isinstance(rt, dict) and rt.get("region") not in ids:
            rt.pop("region", None)
    if not 2 <= len(items) <= 8:
        errors.append(f"{name}.layout has {len(items)} elements (list 3~7 main elements)")

    def nested(a: dict[str, Any], b: dict[str, Any]) -> bool:
        seen, cur = set(), a
        while cur.get("inside") and cur["inside"] not in seen:
            seen.add(cur["inside"])
            if cur["inside"] == b["element_id"]:
                return True
            cur = next(it for it in items if it["element_id"] == cur["inside"])
        return False

    def area(it: dict[str, Any]) -> float:
        return it["box"][2] * it["box"][3]

    # 一个元素几乎整个落在另一个里面：就是包含关系，补上 inside（不打回）
    for a in sorted(items, key=area):
        if a.get("inside"):
            continue
        hosts = [b for b in items if b is not a and area(b) > area(a) * 1.05
                 and _box_overlap(a["box"], b["box"]) >= 0.9 and not nested(b, a)]
        if hosts:
            a["inside"] = min(hosts, key=area)["element_id"]
            autofix.append(f"{a['element_id']}: set inside={a['inside']} (fully contained)")

    # 部分交叠：沿交叠较浅的方向把两个框各让一半，让不开（框会小于 4%）才打回
    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            if nested(a, b) or nested(b, a) or _box_overlap(a["box"], b["box"]) <= 0.3:
                continue
            ax, ay, aw, ah = a["box"]
            bx, by, bw, bh = b["box"]
            ix = min(ax + aw, bx + bw) - max(ax, bx)
            iy = min(ay + ah, by + bh) - max(ay, by)
            gap = 0.01
            if ix / min(aw, bw) <= iy / min(ah, bh):
                first, second = (a, b) if ax <= bx else (b, a)
                cut = ix / 2 + gap / 2
                if first["box"][2] - cut >= 0.04 and second["box"][2] - cut >= 0.04:
                    first["box"][2] = round(first["box"][2] - cut, 3)
                    second["box"][0] = round(second["box"][0] + cut, 3)
                    second["box"][2] = round(second["box"][2] - cut, 3)
                    autofix.append(f"{a['element_id']} / {b['element_id']}: separated horizontally")
            else:
                first, second = (a, b) if ay <= by else (b, a)
                cut = iy / 2 + gap / 2
                if first["box"][3] - cut >= 0.04 and second["box"][3] - cut >= 0.04:
                    first["box"][3] = round(first["box"][3] - cut, 3)
                    second["box"][1] = round(second["box"][1] + cut, 3)
                    second["box"][3] = round(second["box"][3] - cut, 3)
                    autofix.append(f"{a['element_id']} / {b['element_id']}: separated vertically")
    # 兜底：还叠在一起的（大小相同地重合，或细长元素让不开），把较小/靠后的那个记为叠放在另一个之上
    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            if nested(a, b) or nested(b, a) or _box_overlap(a["box"], b["box"]) <= 0.3:
                continue
            top, host = (a, b) if area(a) < area(b) else (b, a)
            if top.get("inside") and not host.get("inside"):
                top, host = host, top
            # 两个都已有 inside 时，把较小的改挂到另一个下面（两者不互相嵌套，不会成环）
            top["inside"] = host["element_id"]
            autofix.append(f"{top['element_id']}: set inside={host['element_id']} (overlay)")
    # 文字框太小、按可读字号放不下它的文字：向四周没有别的元素的方向扩大（不打回）
    by_id = {it["element_id"]: it for it in items}
    region_texts: dict[str, list[dict[str, Any]]] = {}
    for rt in shot.get("required_texts") or []:
        if isinstance(rt, dict) and rt.get("region") in by_id and str(rt.get("text", "")).strip():
            region_texts.setdefault(rt["region"], []).append(rt)
    text_fit: dict[str, dict[str, int]] = {}
    for rid, rts in region_texts.items():
        it = by_id[rid]
        texts = list(dict.fromkeys(str(rt["text"]) for rt in rts))
        need = max(min_text_px(str(rt.get("role", "")), width, height) for rt in rts)

        def fit(box: list[float]) -> int:
            return fit_font_px(texts, box[2] * width, box[3] * height)

        def blocked(box: list[float]) -> bool:
            parent = by_id.get(it.get("inside") or "")
            if parent:
                px, py, pw, ph = parent["box"]
                if box[0] < px - 1e-6 or box[1] < py - 1e-6 or box[0] + box[2] > px + pw + 1e-6 or box[1] + box[3] > py + ph + 1e-6:
                    return True
            if box[0] < margin - 1e-6 or box[1] < margin - 1e-6 or box[0] + box[2] > 1 - margin + 1e-6 or box[1] + box[3] > 1 - margin + 1e-6:
                return True
            for other in items:
                if other is it or nested(other, it) or nested(it, other):
                    continue
                ox, oy, ow, oh = other["box"]
                gap = 0.008
                if (min(box[0] + box[2], ox + ow) - max(box[0], ox) > -gap
                        and min(box[1] + box[3], oy + oh) - max(box[1], oy) > -gap
                        and _box_overlap(it["box"], other["box"]) <= 0.0):
                    return True
            return False

        before = fit(it["box"])
        box = list(it["box"])
        step = 0.01
        if before < need:
            moved = True
            while fit(box) < need and moved:
                moved = False
                for dx, dy, dw, dh in ((0, 0, step, 0), (-step, 0, step, 0), (0, 0, 0, step), (0, -step, 0, step)):
                    cand = [box[0] + dx, box[1] + dy, box[2] + dw, box[3] + dh]
                    if not blocked(cand):
                        box, moved = cand, True
                        if fit(box) >= need:
                            break
            if fit(box) > before:
                it["box"] = [round(v, 3) for v in box]
                autofix.append(f"{rid}: box enlarged so its text fits at {fit(it['box'])}px (was {before}px, readable minimum {need}px)")
        text_fit[rid] = {"font_px": fit(it["box"]), "min_px": need}
    shot["text_fit"] = text_fit
    for it in items:
        bx, by, bw, bh = it["box"]
        it["box_px"] = [round(bx * width), round(by * height), round(bw * width), round(bh * height)]
    if autofix:
        shot["layout_autofix"] = autofix
    else:
        shot.pop("layout_autofix", None)

    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            if nested(a, b) or nested(b, a):
                continue
            ratio = _box_overlap(a["box"], b["box"])
            if ratio > 0.3:
                errors.append(
                    f"{name}.layout: '{a['element_id']}' and '{b['element_id']}' overlap {ratio:.0%}; "
                    "separate them or set `inside` if one contains the other"
                )

    x0 = min(it["box"][0] for it in items)
    y0 = min(it["box"][1] for it in items)
    x1 = max(it["box"][0] + it["box"][2] for it in items)
    y1 = max(it["box"][1] + it["box"][3] for it in items)
    if x1 - x0 < 0.6 or y1 - y0 < 0.5:
        errors.append(
            f"{name}.layout only spans {x1 - x0:.0%} of canvas width and {y1 - y0:.0%} of height; "
            "enlarge the main subject (need >= 60% width and >= 50% height overall)"
        )
    return errors


def normalize_and_validate_plan(
    plan: dict[str, Any],
    *,
    target_duration_s: float | None = None,
    duration_tolerance: float = 0.3,
    require_layout: bool = False,
) -> tuple[bool, list[str]]:
    """自底向上自动合并与规范化时间轴，并执行极简结构性硬校验。

    核心思想：不让 Planner 自己心算严格的起止秒数加法——
    由编译器按每个 shot 的自然时长自底向上重排 local_start_s/end_s、
    推导每段 duration_s/start_s/end_s，并最终合并得出 meta_canvas.total_duration_s！

    给了 target_duration_s 时，合并后的总时长偏离超过 duration_tolerance 记为硬错误。
    require_layout=True（Planner 新产出的规划）时，每个 shot 必须带合法的 layout 与 end_state；
    加载旧规划时不要求，但有就同样规范化。
    """
    errors: list[str] = []

    if not isinstance(plan, dict):
        return False, ["Plan must be a JSON object"]

    for key in ("meta_canvas", "design_tokens", "shared_assets"):
        if not isinstance(plan.get(key), dict):
            plan[key] = {}
    meta = plan["meta_canvas"]
    tokens = plan["design_tokens"]
    shared = plan["shared_assets"]
    segments = plan.get("segments")

    if not isinstance(segments, list) or len(segments) == 0:
        return False, ["segments must be a non-empty list"]
    if not all(isinstance(seg, dict) for seg in segments):
        return False, ["every item of segments must be a JSON object"]

    # 画布缺省值（编译器后面直接取用，这里补齐以免 KeyError）
    for key, default in (("width", 1920), ("height", 1080), ("fps", 30)):
        val = _to_float(meta.get(key), 0)
        meta[key] = int(val) if val > 0 else default

    # 自动规范化字体（不因字体拼写打回 Planner）
    if not isinstance(tokens.get("typography"), dict):
        tokens["typography"] = {}
    typo = tokens["typography"]
    for fk in ("font_title", "font_body"):
        if typo.get(fk) not in FONT_MAP:
            # 大小写、空格写法不同的按同一款算；真不认识的用 Inter
            typo[fk] = _FONT_BY_KEY.get(re.sub(r"[^a-z0-9]", "", str(typo.get(fk, "")).lower()), "Inter")
    typo["title_body_scale"] = min(3.2, max(1.4, _to_float(typo.get("title_body_scale"), 2.2)))

    # 动效阻尼与安全边距缺省值
    if not isinstance(tokens.get("motion_personality"), dict):
        tokens["motion_personality"] = {}
    if not isinstance(tokens["motion_personality"].get("spring_config"), dict):
        tokens["motion_personality"]["spring_config"] = {"damping": 14, "stiffness": 130, "mass": 0.9}
    tokens["safe_margin_ratio"] = min(0.12, max(0.03, _to_float(tokens.get("safe_margin_ratio"), 0.06)))

    # 结构校验 1：色板合法 + WCAG 主背景/主文字对比度 >= 4.5
    if not isinstance(tokens.get("palette"), dict):
        tokens["palette"] = {}
    palette = tokens["palette"]
    bg_hex = str(palette.get("bg", "")).strip()
    txt_hex = str(palette.get("text_primary", "")).strip()
    accent_hex = str(palette.get("accent", "")).strip()
    if not HEX_RE.match(bg_hex) or not HEX_RE.match(txt_hex):
        errors.append(f"palette.bg ({bg_hex}) and palette.text_primary ({txt_hex}) must be valid #RRGGBB")
    else:
        if wcag_contrast_ratio(bg_hex, txt_hex) < 4.5:
            errors.append(f"WCAG contrast ({bg_hex} vs {txt_hex}) < 4.5")
        if not palette.get("surface"):
            palette["surface"] = "#18181B" if _relative_luminance(bg_hex) < 0.5 else "#FFFFFF"
    # 背景光晕会在 accent 后拼接两位透明度，所以它必须是 #RRGGBB
    if not HEX_RE.match(accent_hex):
        errors.append(f"palette.accent ({accent_hex}) must be valid #RRGGBB")

    # 结构校验 2：资产引用闭合
    media_ids = {m.get("asset_id") for m in (shared.get("media_assets") or []) if isinstance(m, dict)}
    comp_names = {c.get("component_name") for c in (shared.get("reusable_components") or []) if isinstance(c, dict)}
    for cname in comp_names:
        if not isinstance(cname, str) or not re.match(r"^[A-Z][A-Za-z0-9]*$", cname):
            errors.append(f"reusable component name '{cname}' must be a PascalCase identifier")

    # 自底向上合并时间轴：shots -> segment.duration_s -> meta_canvas.total_duration_s
    seen_ids: set[str] = set()
    seg_cursor = 0.0
    for idx, seg in enumerate(segments):
        sid = str(seg.get("segment_id") or f"seg_{idx + 1}")
        if sid in seen_ids:
            sid = f"seg_{idx + 1}"
        seen_ids.add(sid)
        seg["segment_id"] = sid
        is_last = idx == len(segments) - 1

        for mid in seg.get("uses_media") or []:
            if mid not in media_ids:
                errors.append(f"{sid}.uses_media references undeclared asset '{mid}'")
        for cname in seg.get("uses_components") or []:
            if cname not in comp_names:
                errors.append(f"{sid}.uses_components references undeclared component '{cname}'")

        shots = seg.get("shots") or []
        if not isinstance(shots, list) or not shots or not all(isinstance(sh, dict) for sh in shots):
            errors.append(f"{sid}.shots must be a non-empty list of objects")
            continue
        if len(shots) > 4:
            errors.append(f"{sid} has {len(shots)} shots (max 4 per segment, 2~3 recommended)")

        shot_cursor = 0.0
        for s_idx, sh in enumerate(shots):
            # shot_id 统一成规范写法：它会被用作文件名和 LAYOUT 常量的键
            sh["shot_id"] = f"shot_{idx + 1}_{s_idx + 1}"
            l_start = _to_float(sh.get("local_start_s"), shot_cursor)
            l_end = _to_float(sh.get("local_end_s"), l_start + 4.0)
            sh_dur = round(max(1.5, l_end - l_start), 2)
            sh["local_start_s"] = round(shot_cursor, 2)
            sh["local_end_s"] = round(shot_cursor + sh_dur, 2)
            shot_cursor = round(shot_cursor + sh_dur, 2)

            for rt in sh.get("required_texts") or []:
                if isinstance(rt, dict) and _to_float(rt.get("min_read_s"), 1.2) > sh_dur:
                    rt["min_read_s"] = round(max(1.0, sh_dur - 0.2), 2)

            shot_name = str(sh.get("shot_id") or f"{sid}.shots[{s_idx}]")
            errors.extend(
                _normalize_shot_layout(
                    sh, shot_name, sh_dur,
                    width=meta["width"], height=meta["height"],
                    margin=tokens["safe_margin_ratio"], required=require_layout,
                )
            )

        seg_dur = round(shot_cursor, 2)
        if seg_dur > 20.0:
            errors.append(f"{sid} merged duration {seg_dur}s > 20s (split into two segments for clean code generation)")

        seg["start_s"] = round(seg_cursor, 2)
        seg["duration_s"] = seg_dur
        seg["end_s"] = round(seg_cursor + seg_dur, 2)
        seg_cursor = seg["end_s"]

        if is_last:
            seg["transition_out"] = {"type": "cut", "duration_frames": 0}
        else:
            shots[-1]["intra_transition_out"] = "hold_for_segment_exit"
            t_out = seg.get("transition_out") if isinstance(seg.get("transition_out"), dict) else {}
            t_frames = int(_to_float(t_out.get("duration_frames"), 0))
            # 下一段的第一个镜头沿用了本段最后一镜的元素：转场只做原地溶解（continue），不滑动——
            # 这是能从规划里确定性判断的事，不依赖模型选对转场类型
            nxt = segments[idx + 1].get("shots") if idx + 1 < len(segments) and isinstance(segments[idx + 1], dict) else None
            ids_here = {it.get("element_id") for it in shots[-1].get("layout") or [] if isinstance(it, dict)}
            ids_next = {it.get("element_id") for it in (nxt[0].get("layout") or [])} if nxt and isinstance(nxt[0], dict) else set()
            carried = bool(ids_here & ids_next - {None})
            seg["transition_out"] = {
                "type": "continue" if carried else str(t_out.get("type") or "slide_left"),
                "duration_frames": min(t_frames, 16) if carried and t_frames > 0 else (16 if carried else (t_frames if t_frames > 0 else 24)),
            }

    # 最终由各段自然合并得出全片总时长
    meta["total_duration_s"] = round(seg_cursor, 2)

    # 结构校验 3：给了目标时长时，合并后的总时长不能偏离太多
    if target_duration_s and not errors:
        lo = target_duration_s * (1 - duration_tolerance)
        hi = target_duration_s * (1 + duration_tolerance)
        if not lo <= seg_cursor <= hi:
            errors.append(
                f"merged total duration {seg_cursor:.1f}s is outside {lo:.0f}~{hi:.0f}s "
                f"(target {target_duration_s:.0f}s): add or remove segments, keep each segment 10~15s"
            )

    return len(errors) == 0, errors


def compile_v1_globals(
    plan: dict[str, Any],
    *,
    src_dir: Path,
) -> dict[str, Any]:
    """编译生成 src/theme.ts 与 src/GlobalStage.tsx，并返回含转场帧补偿的元数据。"""
    src_dir.mkdir(parents=True, exist_ok=True)

    meta = plan["meta_canvas"]
    width = int(meta["width"])
    height = int(meta["height"])
    fps = int(meta["fps"])

    tokens = plan["design_tokens"]
    palette = tokens["palette"]
    typo = tokens["typography"]
    spring_cfg = tokens["motion_personality"]["spring_config"]
    safe_ratio = float(tokens.get("safe_margin_ratio", 0.06))
    safe_x = int(round(width * safe_ratio))
    safe_y = int(round(height * safe_ratio))

    # 规划里为主要物体额外命名的颜色（如 ring: #FF7A6B）也写进 THEME.palette，各镜头才能用同一个颜色
    base_keys = {"bg", "surface", "border", "text_primary", "text_muted", "accent"}
    extra_colors = "".join(
        f"\n    {k}: {json.dumps(v)},"
        for k, v in tokens["palette"].items()
        if k not in base_keys and re.fullmatch(r"[a-z_][a-z0-9_]*", str(k)) and isinstance(v, str) and HEX_RE.match(v)
    )
    font_title_css = FONT_MAP.get(typo.get("font_title", "Inter"), FONT_MAP["Inter"])
    font_body_css = FONT_MAP.get(typo.get("font_body", "Inter"), FONT_MAP["Inter"])
    font_mono_css = FONT_MAP["JetBrains Mono"]
    scale = float(typo.get("title_body_scale", 2.2))

    # TransitionSeries 重叠帧补偿：默认统一为 24 帧（0.8s）平滑电影级转场
    segments = plan["segments"]
    compiled_segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        base_frames = int(round(float(seg["duration_s"]) * fps))
        trans_out = seg.get("transition_out") or {"type": "cut", "duration_frames": 0}
        raw_t = int(trans_out.get("duration_frames", 0))
        trans_frames = max(24, raw_t) if (idx < len(segments) - 1 and raw_t > 0) else 0
        if trans_frames:
            # 转场重叠不能吃掉相邻两段的大半内容：上限取两段中较短者的三分之一
            next_frames = int(round(float(segments[idx + 1]["duration_s"]) * fps))
            trans_frames = max(1, min(trans_frames, min(base_frames, next_frames) // 3))
        render_frames = base_frames + trans_frames
        compiled_segments.append(
            {
                "index": idx + 1,
                "segment_id": seg["segment_id"],
                "component_name": f"Segment_{idx + 1}",
                "start_s": float(seg["start_s"]),
                "end_s": float(seg["end_s"]),
                "duration_s": float(seg["duration_s"]),
                "base_frames": base_frames,
                "transition_out": {
                    "type": str(trans_out.get("type", "cut")),
                    "duration_frames": trans_frames,
                },
                "render_frames": render_frames,
            }
        )

    # 全片总帧数取各段帧数之和：<TransitionSeries> 的实际长度正是这个值，
    # 用总秒数另行取整会与之差出一两帧（片尾黑帧或被截掉）
    total_frames = sum(cs["base_frames"] for cs in compiled_segments)

    # 自动用 staticFile() 包裹媒体资产路径，避免 404
    media_entries_ts = []
    for ma in (plan.get("shared_assets", {}).get("media_assets") or []):
        sp = str(ma.get("sandbox_path", "")).lstrip("/")
        media_entries_ts.append(
            f"""  {{
    asset_id: {json.dumps(ma.get("asset_id", ""), ensure_ascii=False)},
    role: {json.dumps(ma.get("role", ""), ensure_ascii=False)},
    sandbox_path: staticFile({json.dumps(sp, ensure_ascii=False)}),
    width: {int(ma.get("width", 320))},
    height: {int(ma.get("height", 96))},
    lock_aspect_ratio: {'true' if ma.get("lock_aspect_ratio", True) else 'false'},
  }}"""
        )
    media_assets_ts = "[\n" + ",\n".join(media_entries_ts) + "\n]"

    theme_ts = f'''// AUTO-GENERATED BY MODULE 2 (Global Theme Compiler). DO NOT EDIT BY HAND.
import {{ staticFile }} from 'remotion';

export const CANVAS = {{
  width: {width},
  height: {height},
  fps: {fps},
  totalDurationInFrames: {total_frames},
  safeMarginRatio: {safe_ratio},
  safeMarginX: {safe_x},
  safeMarginY: {safe_y},
}} as const;

// THEME is not `as const`: colours stay typed as string, so passing one colour where another is expected is not a literal-type error
export const THEME = {{
  name: {json.dumps(tokens.get("theme_name", "modern_dark"), ensure_ascii=False)},
  palette: {{
    bg: {json.dumps(palette["bg"])},
    surface: {json.dumps(palette["surface"])},
    border: {json.dumps(palette.get("border", "rgba(255, 255, 255, 0.12)"))},
    text_primary: {json.dumps(palette["text_primary"])},
    text_muted: {json.dumps(palette.get("text_muted", "#A1A1AA"))},
    accent: {json.dumps(palette["accent"])},{extra_colors}
  }},
  colors: {{
    bg: {json.dumps(palette["bg"])},
    surface: {json.dumps(palette["surface"])},
    border: {json.dumps(palette.get("border", "rgba(255, 255, 255, 0.12)"))},
    text: {json.dumps(palette["text_primary"])},
    textMuted: {json.dumps(palette.get("text_muted", "#A1A1AA"))},
    accent: {json.dumps(palette["accent"])},
  }},
  fonts: {{
    title: {json.dumps(font_title_css)},
    body: {json.dumps(font_body_css)},
    mono: {json.dumps(font_mono_css)},
  }},
  typeScale: {{
    hero: {int(round(38 * scale))},
    title: {int(round(30 * scale))},
    subtitle: 36,
    body: 26,
    caption: 20,
    titleBodyScale: {scale},
  }},
  spring: {{
    damping: {float(spring_cfg.get("damping", 14))},
    stiffness: {float(spring_cfg.get("stiffness", 130))},
    mass: {float(spring_cfg.get("mass", 0.9))},
  }},
  safeMargin: {{
    x: {safe_x},
    y: {safe_y},
    ratio: {safe_ratio},
  }},
}};

export const MEDIA_ASSETS = {media_assets_ts} as const;

export const SEGMENTS_META = {json.dumps(compiled_segments, ensure_ascii=False, indent=2)} as const;
'''
    (src_dir / "theme.ts").write_text(theme_ts, encoding="utf-8")

    # 各 shot 的元素位置框编译成常量，镜头代码直接引用，不用自己算坐标
    layout_const: dict[str, dict[str, dict[str, int]]] = {}
    for seg in segments:
        for s_idx, shot in enumerate(seg["shots"]):
            shot_id = str(shot.get("shot_id") or f"{seg['segment_id']}_shot_{s_idx + 1}")
            layout_const[shot_id] = {
                item["element_id"]: dict(zip(("x", "y", "w", "h"), item["box_px"]))
                for item in shot.get("layout") or []
                if item.get("box_px")
            }
    (src_dir / "layout.ts").write_text(
        "// AUTO-GENERATED BY MODULE 2 from each shot's `layout`. Pixel boxes on the full canvas.\n"
        f"export const LAYOUT = {json.dumps(layout_const, ensure_ascii=False, indent=2)} as const;\n",
        encoding="utf-8",
    )

    stage_cfg = (plan.get("shared_assets") or {}).get("global_stage") or {}
    hud_cfg = stage_cfg.get("persistent_hud") or {"enabled": True}
    hud_enabled = bool(hud_cfg.get("enabled", True))

    # 网格线与暗角按背景明度取色，浅色主题下不再叠一层发灰的白线和重黑边
    is_dark = _relative_luminance(palette["bg"]) < 0.5
    grid_rgba = "rgba(255,255,255,0.032)" if is_dark else "rgba(0,0,0,0.045)"
    vignette_rgba = "rgba(0,0,0,0.48)" if is_dark else "rgba(0,0,0,0.10)"
    hud_track_rgba = "rgba(255,255,255,0.06)" if is_dark else "rgba(0,0,0,0.06)"

    global_stage_tsx = f'''// AUTO-GENERATED BY MODULE 2 (Global Stage & Persistent HUD).
import React from 'react';
import {{ AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig }} from 'remotion';
import {{ THEME }} from './theme';

export const GlobalStage: React.FC = () => {{
  const frame = useCurrentFrame();
  const {{ durationInFrames }} = useVideoConfig();
  const progress = Math.min(1, Math.max(0, frame / Math.max(1, durationInFrames)));

  const glowX = interpolate(progress, [0, 1], [38, 64], {{
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  }});
  const glowY = interpolate(Math.sin(progress * Math.PI * 2), [-1, 1], [14, 24], {{
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  }});
  const secondaryX = interpolate(progress, [0, 1], [82, 22], {{
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  }});

  return (
    <AbsoluteFill style={{{{ backgroundColor: THEME.palette.bg, overflow: 'hidden' }}}}>
      <div
        style={{{{
          position: 'absolute',
          inset: 0,
          backgroundImage: `linear-gradient(to right, {grid_rgba} 1px, transparent 1px), linear-gradient(to bottom, {grid_rgba} 1px, transparent 1px)`,
          backgroundSize: '72px 72px',
          maskImage: 'radial-gradient(ellipse 80% 75% at 50% 45%, black 40%, transparent 100%)',
          WebkitMaskImage: 'radial-gradient(ellipse 80% 75% at 50% 45%, black 40%, transparent 100%)',
        }}}}
      />
      <div
        style={{{{
          position: 'absolute',
          inset: 0,
          background: `radial-gradient(ellipse 60% 48% at ${{glowX}}% ${{glowY}}%, ${{THEME.palette.accent}}38 0%, ${{THEME.palette.accent}}10 42%, transparent 72%)`,
        }}}}
      />
      <div
        style={{{{
          position: 'absolute',
          inset: 0,
          background: `radial-gradient(ellipse 46% 36% at ${{secondaryX}}% 92%, ${{THEME.palette.accent}}22 0%, transparent 70%)`,
        }}}}
      />
      <div
        style={{{{
          position: 'absolute',
          inset: 0,
          background: 'radial-gradient(circle at 50% 50%, transparent 55%, {vignette_rgba} 100%)',
        }}}}
      />
    </AbsoluteFill>
  );
}};

export const GlobalHud: React.FC = () => {{
  const frame = useCurrentFrame();
  const {{ durationInFrames }} = useVideoConfig();
  const enabled = {'true' if hud_enabled else 'false'};
  if (!enabled) return null;

  const pct = Math.min(100, Math.max(0, (frame / Math.max(1, durationInFrames - 1)) * 100));

  return (
    <AbsoluteFill style={{{{ pointerEvents: 'none' }}}}>
      <div
        style={{{{
          position: 'absolute',
          top: 0,
          left: 0,
          right: 0,
          height: 4,
          backgroundColor: '{hud_track_rgba}',
        }}}}
      >
        <div
          style={{{{
            height: '100%',
            width: `${{pct}}%`,
            background: `linear-gradient(90deg, ${{THEME.palette.accent}}99, ${{THEME.palette.accent}})`,
            boxShadow: `0 0 14px ${{THEME.palette.accent}}AA`,
          }}}}
        />
      </div>
    </AbsoluteFill>
  );
}};
'''
    (src_dir / "GlobalStage.tsx").write_text(global_stage_tsx, encoding="utf-8")

    return {
        "canvas": {"width": width, "height": height, "fps": fps, "totalDurationInFrames": total_frames},
        "segments_meta": compiled_segments,
    }
