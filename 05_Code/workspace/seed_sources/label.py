"""First-pass labels for existing material, read from the code alone (nothing is rendered, no model is called).

    python3 seed_sources/label.py            # writes labels_v1.jsonl and coverage_v1.md next to this file

Labels follow seed_sources/taxonomy.md (v4):
  motion      section 3: easing, entrance, choreography, continuous, transition, frame stepping
  style       section 1.2: signals only (typeface class, ground, hues, texture, layout, outline) and a
              score for the default look of section 1.4. A style family needs rendered frames and is not assigned here.
  video_type  section 2.1: mapped from the existing `role` of units.jsonl, where the role decides it
  shots       section 4.1: scene containers that tile the timeline (TransitionSeries / Series)

Three bodies of code are labelled: the tier-1 units of units.jsonl, the gold seeds, and the style samples
(harness_runs/style_samples_v0), which serve as a sanity check of the style signals.
"""
from __future__ import annotations

import colorsys
import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFS = ROOT / "work" / "refs"

# ---------------------------------------------------------------- style signals
FONT_CLASS = [
    ("pixel", r"press\s*start|vt323|pixel|silkscreen|8bit"),
    ("handwriting", r"caveat|patrick|kalam|indie|shadows into|permanent marker|gochi|cursive|comic|long cang|ma shan|handlee|reenie|rock salt"),
    ("mono", r"mono|courier|fira code|consolas|menlo|source code|ibm plex mono"),
    ("serif", r"playfair|fraunces|instrument serif|dm serif|abril|merriweather|lora|georgia|garamond|times|bodoni|didot|cormorant|libre baskerville|crimson|noto serif|source serif|(?<!sans-)\bserif\b|newsreader|spectral"),
    ("display", r"anton|bebas|archivo black|oswald|impact|league gothic|big shoulders|alfa slab|bungee|righteous|orbitron|monoton|rubik mono|huangyou|kuaile"),
]
TW_HUE = {"red": 0, "orange": 25, "amber": 40, "yellow": 50, "lime": 80, "green": 140, "emerald": 155, "teal": 170, "cyan": 190,
          "sky": 200, "blue": 220, "indigo": 240, "violet": 258, "purple": 270, "fuchsia": 295, "pink": 330, "rose": 350}
TW_NEUTRAL = ("slate", "gray", "zinc", "neutral", "stone")


def _rgb(hexs: str) -> tuple[float, float, float] | None:
    h = hexs.lstrip("#")
    if len(h) in (3, 4):
        h = "".join(c * 2 for c in h[:3])
    if len(h) not in (6, 8):
        return None
    try:
        return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        return None


def _colors(code: str) -> list[tuple[float, float, float]]:
    out = [c for c in (_rgb(m) for m in re.findall(r"#[0-9a-fA-F]{3,8}\b", code)) if c]
    for m in re.findall(r"rgba?\(\s*(\d{1,3})[\s,]+(\d{1,3})[\s,]+(\d{1,3})", code):
        out.append(tuple(min(255, int(v)) / 255 for v in m))
    for m in re.findall(r"hsla?\(\s*([\d.]+)(?:deg)?[\s,]+([\d.]+)%[\s,]+([\d.]+)%", code):
        out.append(colorsys.hls_to_rgb(float(m[0]) % 360 / 360, float(m[2]) / 100, float(m[1]) / 100))
    return out


def _lum(c) -> float:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


_COLOR = r"#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\)|hsla?\([^)]*\)|\bblack\b|\bwhite\b"


def _one(value: str) -> float | None:
    v = value.strip().lower()
    if v == "black":
        return 0.0
    if v == "white":
        return 1.0
    c = _colors(value)
    return _lum(c[0]) if c else None


def _tw_ground(snippet: str) -> float | None:
    stops = []                                          # Tailwind gradient: from-* / via-* / to-*
    for g in re.finditer(r"(?<![\w-])(?:from|via|to)-(?:\[(#[0-9a-fA-F]{3,8})\]|(black|white)|(\w+)-(\d{2,3}))(?![\w])", snippet):
        v = _one(g.group(1)) if g.group(1) else (0.0 if g.group(2) == "black" else 1.0) if g.group(2) else max(0.0, 1 - int(g.group(4)) / 950)
        if v is not None:
            stops.append(v)
    if stops and re.search(r"(?<![\w-])bg-(?:gradient|linear|radial|conic)", snippet):
        return sum(stops) / len(stops)
    m = re.search(r"(?<![\w-])bg-(black|white|\[(#[0-9a-fA-F]{3,8})\]|(\w+)-(\d{2,3}))(?![\w/])", snippet)
    if not m:
        return None
    if m.group(1) in ("black", "white"):
        return 0.0 if m.group(1) == "black" else 1.0
    if m.group(2):
        return _one(m.group(2))
    return max(0.0, 1 - int(m.group(4)) / 950) if m.group(3) in TW_NEUTRAL or m.group(3) in TW_HUE else None


def _ground(code: str) -> float | None:
    """Luminance of the scene's ground: the background of the outermost AbsoluteFill, with constants resolved."""
    at = code.find("<AbsoluteFill")
    root = code[at:at + 500] if at >= 0 else ""
    root = root[:root.find(">\n") + 1] if ">\n" in root else root
    m = re.search(r"background(?:Color|Image)?\s*:\s*(['\"`])(.*?)\1", root, re.S)
    if m:                                               # a literal: one colour, or a gradient (mean of its stops)
        stops = [_lum(c) for c in _colors(m.group(2))] or ([_one(m.group(2))] if _one(m.group(2)) is not None else [])
        if stops:
            return sum(stops) / len(stops)
    m = re.search(r"background(?:Color|Image)?\s*:\s*(?:`[^`]*\$\{)?\s*([A-Za-z_][\w.]*)", root)
    if m:
        name = m.group(1).split(".")[-1]
        d = re.search(rf"\b{re.escape(name)}\s*[:=]\s*['\"`]\s*({_COLOR})", code)
        if d:
            return _one(d.group(1))
    v = _tw_ground(root)
    if v is not None:
        return v
    # no usable root: a constant whose name says it is the ground
    d = re.search(rf"\b(?:bg|BG|Bg|background|BACKGROUND|paper|PAPER|ground|GROUND|canvas|base|BASE)\w*\s*[:=]\s*['\"`]\s*({_COLOR})", code)
    if d:
        return _one(d.group(1))
    m = re.search(rf"background(?:Color)?\s*[:=]\s*[{{]?\s*['\"`]?\s*({_COLOR})", code)
    if m:
        return _one(m.group(1))
    return _tw_ground(code)


def style_signals(code: str) -> dict:
    low = code.lower()
    fonts = " ".join(re.findall(r"google-fonts/(\w+)", code) + re.findall(r"fontfamily\s*[:=]\s*[{]?\s*['\"`]([^'\"`]+)", low)
                     + re.findall(r"(?<![\w-])font-(serif|mono|sans)\b", low) + re.findall(r"@fontsource[\w-]*/([\w-]+)", low)
                     + re.findall(r"(?<![\w-])font-(playfair|fraunces|instrument|dmserif|abril|anton|bebas|archivo|caveat|spacemono|pixel|vt323|orbitron|notoserif|kuaile|huangyou|xiaowei|mashan|longcang)\b", low)).lower()
    fonts = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", fonts)
    classes = [name for name, pat in FONT_CLASS if re.search(pat, fonts)
               or (name == "serif" and re.search(r"font-(playfair|fraunces|instrument|dmserif|abril|notoserif|xiaowei)\b", low))
               or (name == "handwriting" and re.search(r"font-(caveat|mashan|longcang)\b", low))]
    typeface = classes or ["sans"]

    cols = _colors(code)
    tw = re.findall(r"(?<![\w-])(?:bg|from|via|to|text|border|fill|stroke)-(\w+)-(\d{2,3})\b", low)
    hues: set[int] = set()
    for c in cols:
        h, l, s = colorsys.rgb_to_hls(*c)
        if s > 0.35 and 0.12 < l < 0.92:
            hues.add(int(h * 12) % 12)
    for name, _ in tw:
        if name in TW_HUE:
            hues.add(int(TW_HUE[name] / 30) % 12)
    ground = _ground(code)
    if ground is None and cols:
        ground = _lum(cols[0])
    dark = None if ground is None else ground < 0.22
    cool = any(7 <= h <= 9 for h in hues) or bool(re.search(r"(?<![\w-])(?:bg|from|via|to|text|border)-(indigo|violet|purple|blue)-", low))

    texture = [name for name, pat in [
        ("gradient", r"linear-gradient|radial-gradient|conic-gradient|bg-gradient|bg-linear|bg-radial|<lineargradient|<radialgradient"),
        ("glow", r"blur\(\s*\d{2,}|blur-(?:2xl|3xl|xl)|boxshadow[^,;\n]*0\s+0\s+\d{2,}px|drop-shadow|shadow-\[0_0_"),
        ("glass", r"backdrop|rgba\(\s*255\s*,\s*255\s*,\s*255\s*,\s*0?\.[01]\d*\)|bg-white/(?:5|10|\[0\.0)|border-white/(?:10|20)"),
        ("grain", r"feturbulence|grain|noise"),
        ("halftone", r"halftone|<pattern"),
        ("hard_shadow", r"boxshadow[^;\n]{0,40}['\"`]\s*-?\d+px\s+-?\d+px\s+0(?:px)?\s|shadow-\[\d+px_\d+px_0"),
        ("blend", r"mixblendmode|mix-blend"),
    ] if re.search(pat, low)]
    centred = bool(re.search(r"justifycontent\s*:\s*['\"]center['\"]", low) and re.search(r"alignitems\s*:\s*['\"]center['\"]", low)
                   or re.search(r"items-center[^'\"`]*justify-center|justify-center[^'\"`]*items-center", low))
    outline = bool(re.search(r"border(?:width)?\s*[:=][^,;\n]*(?:[3-9]|\d\d)px[^,;\n]*(?:#000|black|#111)|border-(?:4|8|\[\d+px\])[^'\"`]*border-black|strokewidth\s*[:=]\s*[{]?\s*(?:[4-9]|\d\d)\b", low))

    # default look of taxonomy 1.4: dark ground, blue-purple, glow or glass or gradient, centred, default sans
    points = [dark is True, cool, "glow" in texture or "glass" in texture, "gradient" in texture, centred, typeface == ["sans"]]
    return {"typeface": typeface, "ground": None if dark is None else ("dark" if dark else "light"), "hues": len(hues), "cool_hue": cool,
            "texture": texture, "centred": centred, "thick_outline": outline, "default_points": sum(points),
            "default_look": bool(dark and cool and ("glow" in texture or "glass" in texture or "gradient" in texture))}


# ---------------------------------------------------------------- motion (taxonomy section 3)
def _spring_zetas(code: str) -> list[float]:
    """Damping ratio of every spring() call: zeta = damping / (2 * sqrt(stiffness * mass)); Remotion defaults 10 / 100 / 1."""
    zetas = []
    for m in re.finditer(r"\bspring\s*\(", code):
        body = code[m.end():m.end() + 400]
        cut = body.find("})")
        body = body[:cut + 2] if cut >= 0 else body
        num = lambda key, default: float(x.group(1)) if (x := re.search(rf"\b{key}\s*:\s*(-?[\d.]+)", body)) else default
        if re.search(r"overshootClamping\s*:\s*true", body):
            zetas.append(9.9)
            continue
        if "config" not in body and re.search(r"config\s*[,}]", body) is None and "damping" not in body:
            zetas.append(0.5)
            continue
        if re.search(r"config\s*:\s*[A-Za-z_]", body) and "damping" not in body:
            continue                                    # config comes from a variable: unknown
        zetas.append(num("damping", 10.0) / (2 * math.sqrt(max(1e-6, num("stiffness", 100.0) * num("mass", 1.0)))))
    return zetas


def motion_labels(code: str) -> dict:
    easing: set[str] = set()
    for z in _spring_zetas(code):
        easing.add("ease-out" if z >= 0.9 else "overshoot" if z >= 0.5 else "elastic / bounce")
    for m in re.finditer(r"Easing\.(\w+)\s*\(\s*(?:Easing\.(\w+))?", code):
        outer, inner = m.group(1), m.group(2)
        kind = inner or outer
        if kind in ("elastic", "bounce"):
            easing.add("elastic / bounce")
        elif kind == "back":
            easing.add("overshoot" if outer in ("out", "inOut") else "ease-in-out")
        elif kind == "linear":
            easing.add("linear")
        elif outer == "out":
            easing.add("ease-out")
        elif outer in ("in", "inOut", "bezier", "ease") or inner:
            easing.add("ease-in-out")
    for m in re.finditer(r"Easing\.(linear|ease|quad|cubic|sin|circle|exp|poly)\b(?!\s*\()", code):
        easing.add("linear" if m.group(1) == "linear" else "ease-in-out")
    interp = len(re.findall(r"\binterpolate\s*\(", code))
    eased = len(re.findall(r"easing\s*:", code))
    if interp > eased:
        easing.add("linear")
    if re.search(r"Math\.(?:floor|round)\(\s*(?:frame|f|t)\s*/\s*\d+\s*\)\s*\*\s*\d+|posterize|steps\(", code):
        easing.add("step")

    entrance = [name for name, pat in [
        ("fade", r"opacity"),
        ("slide", r"translate[XY3d]?\(|\btranslate-|\b(?:x|y)\s*:\s*interpolate|\b(?:left|top|bottom|right)\s*:\s*(?!['\"\d])"),
        ("scale", r"scale[XY]?\(|\bscale\s*:"),
        ("rotate", r"rotate[XYZ]?\("),
        ("wipe", r"clipPath|clip-path|strokeDashoffset|maskImage|evolvePath|\bmask\b"),
    ] if re.search(pat, code)] or ["appear"]

    split = bool(re.search(r"\.split\(\s*['\"`]['\"`]?\s*\)|\.split\(\s*['\"`] ['\"`]\s*\)|split\(''\)|Array\.from\(\s*\w*text", code))
    indexed = bool(re.search(r"\b(?:i|idx|index)\s*\*\s*\w+|\*\s*(?:i|idx|index)\b|delay\s*[:=]\s*[^,;\n]*\b(?:i|idx|index)\b", code))
    seq_from = sorted({int(v) for v in re.findall(r"<Sequence[^>]*\bfrom=\{(\d+)\}", code)})
    if split and indexed:
        choreography = "stagger by word / by character"
    elif indexed:
        choreography = "stagger"
    elif len(seq_from) >= 2 or len(re.findall(r"\bdelay\b", code)) >= 2:
        choreography = "sequence"
    else:
        choreography = "all at once"

    if re.search(r"@remotion/noise|\bnoise[23]D\b|wiggle", code):
        continuous = "wiggle"
    elif re.search(r"Math\.(?:sin|cos)\(", code):
        continuous = "oscillation"
    elif re.search(r"<Loop\b|\b(?:frame|f|t)\s*%\s*\w+", code):
        continuous = "loop"
    else:
        continuous = "none"

    shots, transitions = 1, []
    if "TransitionSeries" in code:
        shots = max(1, len(re.findall(r"<TransitionSeries\.Sequence\b", code)))
        transitions = sorted(set(re.findall(r"presentation=\{\s*(\w+)\s*\(", code))) or ["hard cut"]
    elif re.search(r"<Series\b", code):
        shots = max(1, len(re.findall(r"<Series\.Sequence\b", code)))
        transitions = ["hard cut"] if shots > 1 else []
    stepping = "on ones"
    m = re.search(r"Math\.(?:floor|round)\(\s*(?:frame|f|t)\s*/\s*(\d+)\s*\)\s*\*\s*\1", code)
    if m:
        stepping = "on twos" if m.group(1) == "2" else "on threes or more" if int(m.group(1)) >= 3 else "on ones"
    return {"easing": sorted(easing) or ["none"], "entrance": entrance, "choreography": choreography, "continuous": continuous,
            "shots": shots, "transition": transitions or ["none"], "frame_stepping": stepping}


# ---------------------------------------------------------------- video type from role
ROLE_TYPE = {"promo_scene": "1/3 宣传或讲解（角色标签不区分）", "ui_mock": "2 产品与界面演示", "chart_data": "4 数据叙事", "text": "5 动态文字",
             "logo_brand": "6 片头、标题与 logo 演绎", "caption": "7 屏幕元素与包装", "illustration": "10 故事与角色",
             "background": "11 视觉艺术与背景循环", "shape_fx": "11 视觉艺术与背景循环"}


def label(code: str) -> dict:
    return {"style": style_signals(code), "motion": motion_labels(code)}


def main() -> None:
    rows = []
    units = [json.loads(l) for l in (HERE / "units.jsonl").read_text().splitlines()]
    for u in units:
        if u.get("tier") != 1 or u.get("dup_of"):
            continue
        f = REFS / u["source"] / u["path"]
        if not f.exists():
            continue
        rows.append({"set": "tier1", "id": u["uid"], "role": u["role"], "scope": u["scope"], "video_type": ROLE_TYPE.get(u["role"]), **label(f.read_text(errors="ignore"))})
    for d in sorted((ROOT / "seeds").glob("seed_*")):
        meta = json.loads((d / "meta.json").read_text())
        rows.append({"set": "seed", "id": d.name, "source": (meta.get("source") or {}).get("type"), **label((d / "Scene.tsx").read_text())})
    for d in sorted((ROOT / "harness_runs" / "style_samples_v0").glob("[0-9]*_*")):
        if (d / "Scene.tsx").exists():
            rows.append({"set": "sample", "id": d.name, **label((d / "Scene.tsx").read_text())})
    (HERE / "labels_v1.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    def table(title: str, sets: list[str], key, order=None) -> str:
        cols = {s: Counter() for s in sets}
        for r in rows:
            if r["set"] in cols:
                for v in (key(r) if isinstance(key(r), list) else [key(r)]):
                    cols[r["set"]][str(v)] += 1
        totals = {s: sum(1 for r in rows if r["set"] == s) for s in sets}
        names = order or [k for k, _ in Counter({k: sum(c[k] for c in cols.values()) for c in cols.values() for k in c}).most_common()]
        head = f"### {title}\n\n| 取值 | " + " | ".join(f"{s}（{totals[s]}）" for s in sets) + " |\n|---|" + "---|" * len(sets) + "\n"
        body = "".join(f"| {n} | " + " | ".join(f"{cols[s][n]}（{100 * cols[s][n] / max(1, totals[s]):.0f}%）" for s in sets) + " |\n" for n in names)
        return head + body + "\n"

    two = ["tier1", "seed"]
    md = ["# 现有素材的首轮标签（labels_v1）\n\n",
          "由 `seed_sources/label.py` 只读代码得出：没有渲染，也没有调用模型。风格部分只是信号，不是风格族；风格族要看渲染出来的画面才能定。\n",
          "`tier1` 是 `units.jsonl` 的第 1 档单元，`seed` 是现有的 203 个种子。同一个单元可以有多个取值，所以多值的表各列相加会超过 100%。\n\n",
          "## 风格信号\n\n",
          table("默认样子（深色底、蓝紫色、带光晕或玻璃或渐变）", two, lambda r: "是" if r["style"]["default_look"] else "否", ["是", "否"]),
          table("底色", two, lambda r: {"dark": "深色", "light": "浅色", None: "判断不了"}[r["style"]["ground"]], ["深色", "浅色", "判断不了"]),
          table("字体类别", two, lambda r: r["style"]["typeface"]),
          table("质感", two, lambda r: r["style"]["texture"] or ["纯平"]),
          table("居中布局", two, lambda r: "是" if r["style"]["centred"] else "否", ["是", "否"]),
          "## 运动（分类表第 3 节）\n\n",
          table("缓动", two, lambda r: r["motion"]["easing"]),
          table("入场方式", two, lambda r: r["motion"]["entrance"]),
          table("编排", two, lambda r: r["motion"]["choreography"]),
          table("持续运动", two, lambda r: r["motion"]["continuous"]),
          table("帧步进", two, lambda r: r["motion"]["frame_stepping"]),
          "## 分镜（分类表第 4 节）\n\n",
          table("镜头数", two, lambda r: "1" if r["motion"]["shots"] == 1 else "2–4" if r["motion"]["shots"] <= 4 else "5–8" if r["motion"]["shots"] <= 8 else "9 以上", ["1", "2–4", "5–8", "9 以上"]),
          table("镜头转场", two, lambda r: r["motion"]["transition"]),
          "## 视频类型（由 units.jsonl 的 role 推出，只有 tier1）\n\n",
          table("视频类型", ["tier1"], lambda r: r.get("video_type") or "role 定不了类型"),
          "## 用 12 个风格样片检验风格信号\n\n| 样片 | 默认样子 | 得分（满分 6） | 底色 | 字体类别 | 质感 |\n|---|---|---|---|---|---|\n",
          "".join(f"| {r['id']} | {'是' if r['style']['default_look'] else '否'} | {r['style']['default_points']} | {r['style']['ground']} | {'、'.join(r['style']['typeface'])} | {'、'.join(r['style']['texture']) or '纯平'} |\n"
                  for r in rows if r["set"] == "sample")]
    (HERE / "coverage_v1.md").write_text("".join(md))
    print(Counter(r["set"] for r in rows))


if __name__ == "__main__":
    main()
