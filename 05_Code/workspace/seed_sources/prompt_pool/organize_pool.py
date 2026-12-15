"""Organise the prompt pool (pool.jsonl + v2c_tasks.jsonl) into multi-dimensional views under by_category/.

    python3 -I seed_sources/prompt_pool/organize_pool.py

pool.jsonl (T2V/I2V) and v2c_tasks.jsonl (V2C) stay the single sources of truth; by_category/ is a derived view rebuilt
from scratch on every run. Outputs:
  by_category/INDEX.md                   distribution tables across all 10 classification dimensions + gap list
  by_category/index.tsv                  one row per task (all T2V/I2V + V2C) with every classification tag
  by_category/benchmark_style/*.jsonl    7 buckets aligned to the 6 benchmark test-set styles/paradigms + general
  by_category/video_type/NN_*.jsonl      11 video types (taxonomy 2.1)
  by_category/style_family/NN_*.jsonl    20 visual style families (taxonomy 1.3)
  by_category/detail_autonomy/*.jsonl    5 prompt-detail / creative-autonomy tiers
  by_category/modality/*.jsonl           3 input modalities (T2V / I2V / V2C)
  by_category/duration_bucket/*.jsonl    6 duration buckets (3-8s through 121-300s)
  by_category/aspect_ratio/*.jsonl       3 aspect ratios (16:9 / 9:16 / 1:1)
  by_category/language/*.jsonl           2 languages (en / zh)
  by_category/style_cue/*.jsonl          5 style-cue types (none / mood / named_style / reference / tokens)
  by_category/long_storyboard/<bucket>/typeNN_*.jsonl   long tasks (31-300s) by duration and video type
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "by_category"

TYPES = {1: "品牌营销", 2: "产品与界面演示", 3: "概念讲解", 4: "数据叙事", 5: "动态文字", 6: "片头标题与logo演绎",
         7: "屏幕元素与包装", 8: "活动与节日", 9: "赛事与游戏图形", 10: "故事与角色", 11: "视觉艺术与背景循环"}
TYPE_QUOTA = {1: 12, 2: 12, 3: 13, 4: 12, 5: 9, 6: 10, 7: 7, 8: 9, 9: 5, 10: 4, 11: 7}          # taxonomy section 10
TYPE_LONG_OK = {1, 2, 3, 4, 5, 8, 9, 10}                      # SPEC 3.4: types 6, 7 and 11 are not planned as long tasks
FAMILIES = ["Swiss", "Editorial", "Minimal", "Big type", "Brutalism", "Flat illustration", "Hand-drawn",
            "Collage / paper cut-out", "Risograph / halftone", "Memphis", "Y2K / acid", "Vaporwave / synthwave",
            "Glassmorphism / dark tech", "Diffuse gradient", "Line art / blueprint", "Bauhaus / Constructivism",
            "Art Deco", "Pixel art", "Guochao", "New Chinese / ink wash"]
FAMILIES_ZH = ["瑞士风格", "杂志编辑排版", "极简", "大字排版", "粗野主义", "扁平插画", "手绘", "拼贴/剪纸", "Riso/半调", "孟菲斯",
               "千禧/酸性", "蒸汽波/合成波", "玻璃拟态/深色科技", "弥散风", "线描/蓝图", "包豪斯/构成主义", "装饰艺术", "像素艺术",
               "国潮", "新中式/水墨"]
TONES = {"T1": "高级感", "T2": "专业稳重", "T3": "科技感", "T4": "有冲击力", "T5": "年轻潮酷", "T6": "活泼欢快", "T7": "温馨治愈",
         "T8": "清新简约", "T9": "复古怀旧", "T10": "国风"}
DETAIL_QUOTA = {"one_line": 25, "short_brief": 35, "structured_brief": 25, "full_spec": 15}       # taxonomy 5.1
CUE_QUOTA = {"none": 30, "mood": 25, "named_style": 15, "reference": 10, "tokens": 20}            # taxonomy 5.2
DUR_BUCKETS = ["3-8s", "8-15s", "15-30s", "31-60s", "61-120s", "121-300s"]
SHOT_BUCKETS = ["1", "2-4", "5-8", "9+"]                                                         # taxonomy 4.1
STREAMS = {"S1": "真实请求", "S2": "真实视频", "S3": "素材包", "S4": "文档与数据"}

BENCH_STYLES = [
    ("01_code2video_compass", "Code2Video-Compass 风格（多镜精细规范 / 跨场景状态延续 / I2V）"),
    ("02_mmmc_autonomous_edu", "MMMC 风格（极简主题 / 自主规划教学讲解）"),
    ("03_manimbench_math_geo", "ManimBench-v1 风格（数学/几何/坐标系/多子图精确规格）"),
    ("04_heygen_commercial_motion", "HeyGen Code2Video / AA 风格（商业产品发布 / SaaS 动效编排）"),
    ("05_mover_spatiotemporal", "MoVer 风格（2D 几何图元 / 时空运动关系验证）"),
    ("06_animation2code_v2c", "Animation2Code 风格（参考视频 / 关键帧 → 代码重建）"),
    ("07_general_creative", "通用综合风格（叙事、故事、活动、数据、视觉艺术等）"),
]

AUTONOMY_TIERS = [
    ("01_one_line_high_autonomy", "一句话极简（最高自主创作度）"),
    ("02_short_brief_med_high", "短简报（中高自主创作度）"),
    ("03_structured_brief_med_low", "结构化简报（中低自主创作度）"),
    ("04_full_spec_low_autonomy", "完整分镜规格（强约束执行）"),
    ("05_v2c_reconstruction", "参考视频/关键帧重建（观察复现）"),
]

MODALITIES = [
    ("01_t2v_text_only", "T2V（纯文本）"),
    ("02_i2v_with_assets", "I2V（图文/素材配对）"),
    ("03_v2c_video_or_keyframes", "V2C（参考视频/关键帧重建）"),
]

ASPECT_FILES = {"16:9": "16x9_landscape", "9:16": "9x16_portrait", "1:1": "1x1_square"}

RE_MATH_GEO = re.compile(
    r"\b(quadrant|arc|angle|radius|slope|tangent|parabola|sine|cosine|coordinate|x-axis|y-axis|"
    r"matrix|matrices|eigenvector|eigenvalue|vector|subplot|grid of \d|polygon|triangle|bisector|"
    r"perpendicular|integral|derivative|riemann|pythagor|voronoi|fractal|koch|pascal|lissajous|"
    r"cycloid|bezier|conic|ellipse|hyperbola|gaussian|polygon|euler|thales|theorem|geometry|geometric)\b|"
    r"(坐标系|象限|圆弧|切线|黎曼和|矩阵|向量|正交|行列式|圆周角|欧拉线|勾股|多子图|网格|抛物线|正弦|余弦|分形|平面图|着色)",
    re.I,
)
RE_MOVER_SHAPE = re.compile(
    r"\b(square|circle|triangle|rectangle|hexagon|pentagon|octagon|diamond|ring|capsule|chevron|"
    r"semicircle|crescent|trapezoid|oval|star|dot|arrow)\b|"
    r"(正方形|圆形|三角形|六边形|五边形|菱形|圆环|胶囊|半圆|箭头|星形|圆点)",
    re.I,
)
RE_MOVER_TEMP = re.compile(
    r"\b(while|simultaneously|at the same time|concurrently|overlap|only after|before the|as soon as)\b|"
    r"(同时|并发|同步|重叠|之后再|完成后|期间)",
    re.I,
)
RE_MOVER_SPATIAL = re.compile(
    r"\b(to the left of|to the right of|directly above|directly below|beside|next to|inside|concentric|"
    r"tangent|equidistant|orbiting|aligned)\b|"
    r"(左侧|右侧|正上方|正下方|相切|同心|等距|居中|对齐|环绕|内部)",
    re.I,
)


def classify_benchmark_style(t, prompt_text, timed_cnt):
    mode = t.get("mode", "T2V")
    m = t.get("meta") or {}
    paradigm = m.get("paradigm") or ""
    if mode == "V2C" or paradigm == "animation2code_v2c_reconstruction":
        return "06_animation2code_v2c"
    if paradigm == "mmmc_autonomous_topic":
        return "02_mmmc_autonomous_edu"
    if paradigm == "manim_geometric_spec":
        return "03_manimbench_math_geo"
    if paradigm == "heygen_product_choreography":
        return "04_heygen_commercial_motion"
    if paradigm == "mover_spatiotemporal_relations":
        return "05_mover_spatiotemporal"
    if paradigm == "compass_stateful_spec":
        return "01_code2video_compass"

    vtype = m.get("video_type")
    detail = m.get("detail")
    dur = float(m.get("duration_s") or 0)
    shots = int(m.get("shots") or 1)
    lang = m.get("language") or "en"
    wcount = len(prompt_text.split()) if lang != "zh" else len(re.findall(r"[一-鿿]", prompt_text))

    # 1. Code2Video-Compass: I2V asset-grounded tasks or multi-shot full_spec with rich timed choreography
    if mode == "I2V":
        return "01_code2video_compass"
    # 2. ManimBench: math/geometry/coordinate/diagram specs
    if vtype == 3 and RE_MATH_GEO.search(prompt_text) and detail in ("structured_brief", "full_spec", "short_brief"):
        return "03_manimbench_math_geo"
    # 3. MoVer: short geometric primitive animations with temporal + spatial relations
    if dur <= 15 and vtype in (3, 11, 7) and RE_MOVER_SHAPE.search(prompt_text) and RE_MOVER_TEMP.search(prompt_text) and RE_MOVER_SPATIAL.search(prompt_text):
        return "05_mover_spatiotemporal"
    # 4. HeyGen Code2Video / AA: short commercial/product/logo reveals (<=18s) with structured/full spec
    if dur <= 18 and vtype in (1, 2, 6) and (detail in ("structured_brief", "full_spec") or timed_cnt >= 2):
        return "04_heygen_commercial_motion"
    # 5. MMMC: ultra-concise autonomous educational topic prompts (type 3, one_line or concise short_brief)
    if vtype == 3 and (detail == "one_line" or (detail == "short_brief" and ((lang != "zh" and wcount <= 35) or (lang == "zh" and wcount <= 60)))):
        return "02_mmmc_autonomous_edu"
    # 6. Compass T2V: multi-shot (3+) full_spec across any domain
    if detail == "full_spec" and shots >= 3:
        return "01_code2video_compass"
    return "07_general_creative"


def classify_autonomy(t):
    if t.get("mode") == "V2C":
        return "05_v2c_reconstruction"
    d = (t.get("meta") or {}).get("detail")
    return {
        "one_line": "01_one_line_high_autonomy",
        "short_brief": "02_short_brief_med_high",
        "structured_brief": "03_structured_brief_med_low",
        "full_spec": "04_full_spec_low_autonomy",
    }.get(d, "02_short_brief_med_high")


def classify_modality(t):
    mode = t.get("mode", "T2V")
    if mode == "V2C":
        return "03_v2c_video_or_keyframes"
    if mode == "I2V":
        return "02_i2v_with_assets"
    return "01_t2v_text_only"


def dur_bucket(d):
    return DUR_BUCKETS[0] if d < 8 else next(b for u, b in zip((15, 30, 60, 120, 300), DUR_BUCKETS[1:]) if d <= u)


def shot_bucket(n):
    return "1" if n <= 1 else "2-4" if n <= 4 else "5-8" if n <= 8 else "9+"


TIMED = re.compile(r"\b\d{1,3}(?:[:.]\d{1,2})?\s*(?:s|sec|seconds|秒)?\s*(?:–|—|-|~|to|至|到)\s*\d{1,3}(?:[:.]\d{1,2})?\s*(?:s\b|sec\b|seconds\b|秒)")


def timed_segments(prompt):
    """Number of explicit time ranges ("0–8 s", "19-31 s") in a prompt: a per-shot timing written into the request."""
    return len(TIMED.findall(prompt))


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "–"


def table(head, rows):
    out = ["| " + " | ".join(str(h) for h in head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def main():
    pool = [json.loads(l) for l in (HERE / "pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v2c_path = HERE / "v2c_tasks.jsonl"
    v2c_tasks = [json.loads(l) for l in v2c_path.read_text(encoding="utf-8").splitlines() if l.strip()] if v2c_path.exists() else []
    n = len(pool)
    n_v2c = len(v2c_tasks)
    n_all = n + n_v2c
    sol_old = {}                     # verdicts of the audit of old tasks under the gpt-6.2-sol standard, where it ran
    for p in (HERE / "audit" / "sol_old").glob("review_g*.json"):
        try:
            sol_old.update({k: v.get("verdict") for k, v in json.loads(p.read_text(encoding="utf-8")).items() if isinstance(v, dict)})
        except Exception:
            pass

    def build_row(t, is_v2c=False):
        m = t["meta"]
        d = float(m["duration_s"])
        prompt = t["prompt"] if isinstance(t["prompt"], str) else json.dumps(t["prompt"], ensure_ascii=False)
        timed = timed_segments(prompt)
        bench = classify_benchmark_style(t, prompt, timed)
        autonomy = classify_autonomy(t)
        modality = classify_modality(t)
        aspect = m.get("aspect") or ("16:9" if t.get("canvas", {}).get("width", 1920) >= t.get("canvas", {}).get("height", 1080) else "9:16")
        lang = m.get("language") or "en"
        return {
            "task": t, "id": t["task_id"], "is_v2c": is_v2c, "mode": t.get("mode", "T2V"),
            "type": m.get("video_type") or 3, "fam": m.get("target_style_family") or 0,
            "long": m.get("long") is True or d > 30, "dur": d, "bucket": dur_bucket(d),
            "shots": m.get("shots") or 1, "sb": shot_bucket(m.get("shots") or 1),
            "stream": m.get("stream") or ("V2C" if is_v2c else "S1"),
            "detail": m.get("detail") or ("v2c_reconstruction" if is_v2c else "short_brief"),
            "cue": m.get("style_cue") or ("v2c_reference" if is_v2c else "none"),
            "aspect": aspect, "lang": lang, "timed": timed,
            "bench": bench, "autonomy": autonomy, "modality": modality,
            "paradigm": m.get("paradigm") or "",
        }

    rows = [build_row(t, is_v2c=False) for t in pool]
    v2c_rows = [build_row(t, is_v2c=True) for t in v2c_tasks]
    all_rows = rows + v2c_rows

    key = lambda r: (r["is_v2c"], r["long"], r["dur"], r["fam"], r["type"], r["id"])

    def dump(path, group):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r["task"], ensure_ascii=False) + "\n" for r in sorted(group, key=key)), encoding="utf-8")

    # Rebuild all derived view directories cleanly
    all_view_dirs = (
        "video_type", "style_family", "long_storyboard",
        "benchmark_style", "detail_autonomy", "modality",
        "duration_bucket", "aspect_ratio", "language", "style_cue",
    )
    for sub in all_view_dirs:
        for f in (OUT / sub).rglob("*.jsonl") if (OUT / sub).exists() else []:
            f.unlink()

    # 1. video_type (all tasks including V2C)
    for t, name in TYPES.items():
        dump(OUT / "video_type" / f"{t:02d}_{name}.jsonl", [r for r in all_rows if r["type"] == t])
    # 2. style_family (T2V/I2V tasks with assigned style family 1..20)
    for i, name in enumerate(FAMILIES, 1):
        dump(OUT / "style_family" / f"{i:02d}_{slug(name)}.jsonl", [r for r in rows if r["fam"] == i])
    # 3. benchmark_style (all tasks: 6 benchmark styles + general creative)
    for bkey, _ in BENCH_STYLES:
        dump(OUT / "benchmark_style" / f"{bkey}.jsonl", [r for r in all_rows if r["bench"] == bkey])
    # 4. detail_autonomy (all tasks: 5 autonomy tiers)
    for akey, _ in AUTONOMY_TIERS:
        dump(OUT / "detail_autonomy" / f"{akey}.jsonl", [r for r in all_rows if r["autonomy"] == akey])
    # 5. modality (all tasks: T2V / I2V / V2C)
    for mkey, _ in MODALITIES:
        dump(OUT / "modality" / f"{mkey}.jsonl", [r for r in all_rows if r["modality"] == mkey])
    # 6. duration_bucket (all tasks: 6 duration tiers)
    for idx_b, b in enumerate(DUR_BUCKETS, 1):
        dump(OUT / "duration_bucket" / f"{idx_b:02d}_{b}.jsonl", [r for r in all_rows if r["bucket"] == b])
    # 7. aspect_ratio (all tasks: 16:9 / 9:16 / 1:1)
    for asp, fname in ASPECT_FILES.items():
        dump(OUT / "aspect_ratio" / f"{fname}.jsonl", [r for r in all_rows if r["aspect"] == asp])
    # 8. language (all tasks: en / zh)
    for lg in ("en", "zh"):
        dump(OUT / "language" / f"{lg}.jsonl", [r for r in all_rows if r["lang"] == lg])
    # 9. style_cue (T2V/I2V tasks: 5 style-cue types)
    for cue in CUE_QUOTA:
        dump(OUT / "style_cue" / f"{cue}.jsonl", [r for r in rows if r["cue"] == cue])
    # 10. long_storyboard (long T2V/I2V tasks 31-300s by duration bucket x video type)
    longs = [r for r in rows if r["long"]]
    for b in DUR_BUCKETS[3:]:
        for t, name in TYPES.items():
            g = [r for r in longs if r["bucket"] == b and r["type"] == t]
            if g:
                dump(OUT / "long_storyboard" / b / f"type{t:02d}_{name}.jsonl", g)

    with (OUT / "index.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["task_id", "mode", "benchmark_style", "autonomy_tier", "paradigm", "stream",
                    "video_type", "video_type_name", "subtype", "style_family", "style_family_name",
                    "style_variant", "style_cue", "detail", "long", "duration_s", "duration_bucket", "shots", "shots_bucket",
                    "shot_plan", "aspect", "language", "tone", "subject", "domain", "coverage", "licence_class", "iteration",
                    "sol_audit_of_old_task", "prompt_words", "timed_segments_in_prompt"])
        for r in sorted(all_rows, key=lambda r: (r["bench"], r["type"], r["fam"], r["long"], r["dur"], r["id"])):
            m = r["task"]["meta"]
            cov = [c if isinstance(c, str) else (c.get("category") or "") for c in (m.get("coverage") or [])]
            prompt = r["task"]["prompt"] if isinstance(r["task"]["prompt"], str) else json.dumps(r["task"]["prompt"], ensure_ascii=False)
            words = len(re.findall(r"[A-Za-z0-9'’-]+|[一-鿿]", prompt))
            fam_name = FAMILIES[r["fam"] - 1] if 1 <= r["fam"] <= len(FAMILIES) else ""
            w.writerow([r["id"], r["mode"], r["bench"], r["autonomy"], r["paradigm"], r["stream"],
                        r["type"], TYPES.get(r["type"], ""), m.get("subtype") or "", r["fam"] or "", fam_name,
                        m.get("style_variant") or "", r["cue"], r["detail"], int(r["long"]), r["dur"], r["bucket"], r["shots"], r["sb"],
                        " > ".join(m.get("shot_plan") or []), r["aspect"], r["lang"], ",".join(m.get("tone") or []),
                        m.get("subject") or "", m.get("domain") or "", "; ".join(cov), m.get("licence_class") or "",
                        m.get("iteration") or ("v148_v2c" if r["is_v2c"] else ""),
                        sol_old.get(r["id"], ""), words, r["timed"]])

    # ---------- INDEX.md ----------
    md = ["# 任务池多维分类总览\n",
          f"由 `organize_pool.py` 从 `pool.jsonl`（{n} 条 T2V/I2V）与 `v2c_tasks.jsonl`（{n_v2c} 条 V2C）生成，**合计 {n_all} 条任务**。"
          "`pool.jsonl` 与 `v2c_tasks.jsonl` 是唯一数据源，本目录是派生分类视图，重新运行脚本即可一键同步。\n",
          "## 分类视图目录（共 10 种分类方式）\n",
          "- `benchmark_style/`：按六大 Benchmark 测试集风格/出题范式分的 7 个文件（覆盖全部任务）\n"
          "- `detail_autonomy/`：按提示词详细度 / 模型自主创作自由度分的 5 个文件\n"
          "- `modality/`：按输入模态（T2V / I2V / V2C）分的 3 个文件\n"
          "- `video_type/`：按视频类型（taxonomy 2.1）分的 11 个文件\n"
          "- `style_family/`：按视觉风格族（taxonomy 1.3）分的 20 个文件\n"
          "- `style_cue/`：按风格提示给法（none / mood / named_style / reference / tokens）分的 5 个文件\n"
          "- `duration_bucket/`：按时长档（3-8s 至 121-300s）分的 6 个文件\n"
          "- `aspect_ratio/`：按画幅比例（16:9 / 9:16 / 1:1）分的 3 个文件\n"
          "- `language/`：按语言（en / zh）分的 2 个文件\n"
          "- `long_storyboard/`：长任务（31–300 秒）按时长档 × 视频类型分的分镜目录\n"
          "- `index.tsv`：全量总索引表（每条任务一行，含全部 10 维分类标签）\n"]

    cb_style = Counter(r["bench"] for r in all_rows)
    md.append("## 0. 六大 Benchmark 风格/范式分类（全量 23,451 条）\n")
    md.append(table(["分类文件", "对应基准风格与能力维度", "条数", "占比"],
                    [[f"`benchmark_style/{k}.jsonl`", desc, cb_style[k], pct(cb_style[k], n_all)] for k, desc in BENCH_STYLES]))

    ca = Counter(r["autonomy"] for r in all_rows)
    md.append("### 0.1 按自主创作自由度（detail_autonomy/）\n")
    md.append(table(["分类文件", "自由度说明", "条数", "占比"],
                    [[f"`detail_autonomy/{k}.jsonl`", desc, ca[k], pct(ca[k], n_all)] for k, desc in AUTONOMY_TIERS]))

    cm = Counter(r["modality"] for r in all_rows)
    md.append("### 0.2 按输入模态（modality/）\n")
    md.append(table(["分类文件", "模态", "条数", "占比"],
                    [[f"`modality/{k}.jsonl`", desc, cm[k], pct(cm[k], n_all)] for k, desc in MODALITIES]))

    casp = Counter(r["aspect"] for r in all_rows)
    clang = Counter(r["lang"] for r in all_rows)
    md.append("### 0.3 按画幅与语言（aspect_ratio/ & language/）\n")
    md.append("- 画幅：" + "、".join(f"{k} `{casp[k]}`（{pct(casp[k], n_all)}）" for k in ASPECT_FILES) + "\n")
    md.append("- 语言：" + "、".join(f"{k} `{clang[k]}`（{pct(clang[k], n_all)}）" for k in ("en", "zh")) + "\n")
    ct = Counter(r["type"] for r in rows)
    lt = Counter(r["type"] for r in longs)
    fams_of_type = defaultdict(set)
    types_of_fam = defaultdict(set)
    for r in rows:
        fams_of_type[r["type"]].add(r["fam"])
        types_of_fam[r["fam"]].add(r["type"])
    md.append("## 1. 视频类型（taxonomy 2.1，配额见第 10 节）\n")
    md.append(table(["#", "类型", "条数", "占比", "配额", "按配额应有", "差额", "其中长任务", "出现的风格族数（要求 ≥6）"],
                    [[t, TYPES[t], ct[t], pct(ct[t], n), f"{TYPE_QUOTA[t]}%", round(n * TYPE_QUOTA[t] / 100),
                      f"{ct[t] - round(n * TYPE_QUOTA[t] / 100):+d}", lt[t] if t in TYPE_LONG_OK else f"{lt[t]}（该类型不排长任务）",
                      len(fams_of_type[t])] for t in TYPES]))
    cf = Counter(r["fam"] for r in rows)
    lf = Counter(r["fam"] for r in longs)
    md.append("## 2. 风格族（taxonomy 1.3）\n")
    md.append("第 13 族有上限（默认的“深色科技风”），第 19、20 族是中文语境的风格，规划时权重较低。\n")
    md.append(table(["#", "风格族", "中文", "条数", "占比", "其中长任务", "出现的视频类型数（要求 ≥4）"],
                    [[i, FAMILIES[i - 1], FAMILIES_ZH[i - 1], cf[i], pct(cf[i], n), lf[i], len(types_of_fam[i])] for i in range(1, 21)]))
    md.append("## 3. 视频类型 × 风格族\n")
    x = Counter((r["type"], r["fam"]) for r in rows)
    md.append(table(["类型＼风格族"] + list(range(1, 21)), [[f"{t} {TYPES[t]}"] + [x[(t, i)] or "·" for i in range(1, 21)] for t in TYPES]))
    md.append("## 4. 时长档 × 视频类型\n")
    x = Counter((r["type"], r["bucket"]) for r in rows)
    cb = Counter(r["bucket"] for r in rows)
    md.append(table(["类型＼时长"] + DUR_BUCKETS, [[f"{t} {TYPES[t]}"] + [x[(t, b)] or "·" for b in DUR_BUCKETS] for t in TYPES]
                    + [["**合计**"] + [f"{cb[b]}（{pct(cb[b], n)}）" for b in DUR_BUCKETS]]))
    md.append("## 5. 分镜（taxonomy 第 4 节）\n")
    md.append(f"长任务共 {len(longs)} 条（{pct(len(longs), n)}）。镜头数分档按 taxonomy 4.1：1、2–4、5–8、9 以上。\n")
    x = Counter((r["bucket"], r["sb"]) for r in rows)
    md.append("### 5.1 时长档 × 镜头数档（全部任务）\n")
    md.append(table(["时长＼镜头数"] + SHOT_BUCKETS, [[b] + [x[(b, s)] or "·" for s in SHOT_BUCKETS] for b in DUR_BUCKETS]))
    x = Counter((r["type"], r["sb"]) for r in longs)
    md.append("### 5.2 长任务：视频类型 × 镜头数档\n")
    md.append(table(["类型＼镜头数"] + SHOT_BUCKETS + ["合计", "镜头数中位数"],
                    [[f"{t} {TYPES[t]}"] + [x[(t, s)] or "·" for s in SHOT_BUCKETS] + [lt[t],
                      (sorted(r["shots"] for r in longs if r["type"] == t)[lt[t] // 2] if lt[t] else "–")] for t in TYPES]))
    x = Counter((r["stream"], r["bucket"]) for r in longs)
    md.append("### 5.3 长任务：来源 × 时长档\n")
    md.append(table(["来源＼时长"] + DUR_BUCKETS[3:] + ["合计"],
                    [[f"{s} {STREAMS[s]}"] + [x[(s, b)] or "·" for b in DUR_BUCKETS[3:]] + [sum(x[(s, b)] for b in DUR_BUCKETS[3:])] for s in STREAMS]))
    with_plan = [r for r in rows if r["task"]["meta"].get("shot_plan")]
    roles = Counter(role for r in with_plan for role in r["task"]["meta"]["shot_plan"])
    md.append("### 5.4 镜头作用标签（meta.shot_plan，词表见 taxonomy 4.2）\n")
    md.append(f"带逐镜头作用标签的任务 {len(with_plan)} 条，其中长任务 {sum(r['long'] for r in with_plan)} 条"
              f"（占长任务的 {pct(sum(r['long'] for r in with_plan), len(longs))}）。出现的作用词："
              + "、".join(f"{k} {v}" for k, v in roles.most_common(20)) + "。\n")
    md.append("### 5.5 长任务：提示词里写明逐段时间码的情况\n")
    md.append("“带时间码”指提示词里至少有 3 个时间区间（如 “0–8 s”），即请求本身给出了分镜的时间安排；其余长任务只按顺序描述各段。\n")
    md.append(table(["详细程度", "长任务", "带时间码（≥3 段）", "占比", "时间码段数中位数"],
                    [[d, sum(1 for r in longs if r["detail"] == d), sum(1 for r in longs if r["detail"] == d and r["timed"] >= 3),
                      pct(sum(1 for r in longs if r["detail"] == d and r["timed"] >= 3), sum(1 for r in longs if r["detail"] == d)),
                      (lambda v: v[len(v) // 2] if v else "–")(sorted(r["timed"] for r in longs if r["detail"] == d and r["timed"] >= 3))]
                     for d in DETAIL_QUOTA]))
    md.append("## 6. 请求的写法（taxonomy 第 5 节）\n")
    cd, cc = Counter(r["detail"] for r in rows), Counter(r["cue"] for r in rows)
    md.append(table(["详细程度", "条数", "占比", "配额"], [[k, cd[k], pct(cd[k], n), f"{q}%"] for k, q in DETAIL_QUOTA.items()]))
    md.append(table(["风格怎么给", "条数", "占比", "配额"], [[k, cc[k], pct(cc[k], n), f"{q}%"] for k, q in CUE_QUOTA.items()]))
    x = Counter((r["detail"], r["cue"]) for r in rows)
    md.append(table(["详细程度＼风格给法"] + list(CUE_QUOTA), [[d] + [x[(d, c)] or "·" for c in CUE_QUOTA] for d in DETAIL_QUOTA]))
    md.append("## 7. 其他标签\n")
    tone = Counter(k for r in rows for k in (r["task"]["meta"].get("tone") or []))
    md.append("调性（taxonomy 第 6 节，一条任务可有多个）：" + "、".join(f"{k} {TONES.get(k, '')} {tone[k]}" for k in TONES) + "。\n")
    for label, field, top in (("题材", "subject", 30), ("知识领域（类型 3、4）", "domain", 12), ("画幅", "aspect", 5), ("语言", "language", 5),
                              ("许可类别", "licence_class", 6)):
        c = Counter(r["task"]["meta"].get(field) or "（未标）" for r in rows)
        md.append(f"{label}：" + "、".join(f"{k} {v}" for k, v in c.most_common(top)) + "。\n")
    cs = Counter(r["stream"] for r in rows)
    md.append("来源：" + "、".join(f"{s} {STREAMS[s]} {cs[s]}（{pct(cs[s], n)}）" for s in STREAMS) + "。\n")
    x = Counter((r["stream"], r["type"]) for r in rows)
    md.append(table(["来源＼类型"] + [f"{t}" for t in TYPES], [[f"{s} {STREAMS[s]}"] + [x[(s, t)] or "·" for t in TYPES] for s in STREAMS]))
    ncov = sum(1 for r in rows if r["task"]["meta"].get("coverage"))
    md.append(f"带 benchmark 覆盖类别（meta.coverage）的任务 {ncov} 条；逐类别的覆盖进度见 `audit/bench_coverage/`。\n")
    if sol_old:
        v = Counter(sol_old.get(r["id"]) for r in rows if r["id"] in sol_old)
        md.append(f"旧任务（v1–v107）按 gpt-6.2-sol 标准补审的结果（只审了一部分，`index.tsv` 的 sol_audit_of_old_task 列）："
                  + "、".join(f"{k} {c}" for k, c in v.most_common()) + "。\n")

    # ---------- gaps ----------
    md.append("## 8. 缺口（自动列出）\n")
    gaps = []
    under = [(t, ct[t] - round(n * TYPE_QUOTA[t] / 100)) for t in TYPES if ct[t] < 0.8 * n * TYPE_QUOTA[t] / 100]
    over = [(t, ct[t] - round(n * TYPE_QUOTA[t] / 100)) for t in TYPES if ct[t] > 1.2 * n * TYPE_QUOTA[t] / 100]
    if under:
        gaps.append("**视频类型低于配额 20% 以上**：" + "、".join(f"{t} {TYPES[t]}（{d:+d}）" for t, d in sorted(under, key=lambda z: z[1])) + "。")
    if over:
        gaps.append("**视频类型高于配额 20% 以上**：" + "、".join(f"{t} {TYPES[t]}（{d:+d}）" for t, d in sorted(over, key=lambda z: -z[1])) + "。")
    thin_long = [t for t in sorted(TYPE_LONG_OK) if lt[t] < 100]
    if thin_long:
        gaps.append("**长任务不足 100 条的类型**：" + "、".join(f"{t} {TYPES[t]}（{lt[t]}）" for t in thin_long) + "。")
    lshare = Counter(r["stream"] for r in longs)
    gaps.append("**长任务的来源**：" + "、".join(f"{s} {lshare[s]}（{pct(lshare[s], len(longs))}）" for s in STREAMS) + "。")
    thin_fam = [i for i in range(1, 21) if cf[i] < 0.02 * n]
    if thin_fam:
        gaps.append("**不足 2% 的风格族**：" + "、".join(f"{i} {FAMILIES[i - 1]}（{cf[i]}）" for i in thin_fam) + "。")
    bad_t = [t for t in TYPES if len(fams_of_type[t]) < 6]
    bad_f = [i for i in range(1, 21) if len(types_of_fam[i]) < 4]
    gaps.append("**覆盖约束**（每个风格族 ≥4 个视频类型、每个视频类型 ≥6 个风格族）："
                + ("全部满足。" if not bad_t and not bad_f else "不满足的类型 " + str(bad_t) + "，不满足的风格族 " + str(bad_f) + "。"))
    xtf = Counter((r["type"], r["fam"]) for r in rows)
    empty = [(t, i) for t in TYPES for i in range(1, 19) if xtf[(t, i)] < 5]
    gaps.append(f"**类型 × 风格族（前 18 族）不足 5 条的格子**：{len(empty)} 个"
                + ("：" + "、".join(f"{t}×{i}" for t, i in empty[:40]) + ("……" if len(empty) > 40 else "") if empty else "") + "。")
    xl = Counter((r["type"], r["fam"]) for r in longs)
    empty_l = [(t, i) for t in sorted(TYPE_LONG_OK) for i in range(1, 19) if xl[(t, i)] == 0]
    gaps.append(f"**长任务里类型 × 风格族（前 18 族）为 0 的格子**：{len(empty_l)} 个。")
    gaps.append(f"**镜头作用标签**：长任务中只有 {pct(sum(r['long'] for r in with_plan), len(longs))} 带 meta.shot_plan；"
                "taxonomy 4.1 的“整体结构模式”和“镜头间的延续方式”两个标签任务上还没有标。")
    for k, q in DETAIL_QUOTA.items():
        if abs(100 * cd[k] / n - q) > 5:
            gaps.append(f"**详细程度 {k}**：{pct(cd[k], n)}，配额 {q}%。")
    for k, q in CUE_QUOTA.items():
        if abs(100 * cc[k] / n - q) > 5:
            gaps.append(f"**风格给法 {k}**：{pct(cc[k], n)}，配额 {q}%。")
    md.append("\n".join(f"- {g}" for g in gaps) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "INDEX.md").write_text("\n".join(md), encoding="utf-8")
    print(f"{n} tasks -> {OUT}")
    for g in gaps:
        print(" ", re.sub(r"\*\*", "", g)[:260])


if __name__ == "__main__":
    main()
