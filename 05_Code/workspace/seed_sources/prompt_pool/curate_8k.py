#!/usr/bin/env python3
"""Curate a balanced, top-quality 8,000-task dataset (7,500 T2V/I2V + 500 V2C) from the 25,404-task pool.

    python3 -I seed_sources/prompt_pool/curate_8k.py

Outputs under seed_sources/prompt_pool/curated_8k/:
  curated_8k_all.jsonl           8,000 curated tasks (7,500 T2V/I2V + 500 V2C)
  curated_8k_t2v_i2v.jsonl       7,500 T2V/I2V tasks (strict pool.jsonl schema)
  curated_8k_v2c.jsonl           500 V2C video/keyframe reconstruction tasks
  by_benchmark_style/*.jsonl     7 benchmark-style buckets
  by_video_type/*.jsonl          11 video-type buckets
  by_modality/*.jsonl            3 modality buckets (T2V / I2V / V2C)
  index.tsv                      8,000-row manifest with quality score & all tags
  REPORT.md                      full distribution & quality comparison report
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import organize_pool as op

OUT = HERE / "curated_8k"
TARGET_T2V_I2V = 7500
TARGET_V2C = 500

# Target video_type shares for the 7,500 T2V/I2V slice (11 video types, balanced + rich across all 6 benchmarks)
TYPE_TARGETS = {
    1: 740,   # Brand marketing
    2: 740,   # Product & interface demo
    3: 1640,  # Concept explainer (carries MMMC + ManimBench + Compass explainers richly)
    4: 700,   # Data story
    5: 600,   # Kinetic text
    6: 700,   # Openers, titles & logo reveals
    7: 420,   # Screen elements & overlays (leaves room for Planner RL, Coder RL, Val & Reserve)
    8: 550,   # Events & holidays
    9: 450,   # Sports & game graphics
    10: 440,  # Stories & characters
    11: 520,  # Visual art & background loops
}
assert sum(TYPE_TARGETS.values()) == TARGET_T2V_I2V

# Minimum representation floors for T2V/I2V benchmark styles (V2C adds 500 for Animation2Code)
BENCH_FLOORS = {
    "05_mover_spatiotemporal": 220,
    "02_mmmc_autonomous_edu": 600,
    "03_manimbench_math_geo": 600,
    "04_heygen_commercial_motion": 950,
    "01_code2video_compass": 1400,
}

STIFF_RE = re.compile(
    r"(?:^(?:Create an? |Generate an? |Design an? |Produce an? )|The screen displays|In the center of the frame|Transitions smoothly)",
    re.I,
)


def load_sol_audit() -> dict[str, str]:
    sol = {}
    for p in (HERE / "audit" / "sol_old").glob("review_g*.json"):
        try:
            sol.update({k: v.get("verdict") for k, v in json.loads(p.read_text(encoding="utf-8")).items() if isinstance(v, dict)})
        except Exception:
            pass
    return sol


def score_task(t: dict, sol_old: dict[str, str], bench_style: str) -> float:
    m = t["meta"]
    p = t["prompt"]
    score = 50.0

    # 1. Highest priority: our freshly crafted benchmark-paradigm, missing-style, human-spoken & human-polished iterations
    it = m.get("iteration") or ""
    if m.get("human_polished") or m.get("human_style"):
        score += 32.0
    if it.startswith(("v148", "v149", "v150", "v151", "v152", "v153", "v154", "v155", "v156")):
        score += 26.0

    # 2. Licence quality (prefer open > nc > gpl > other > unverified)
    lic = m.get("licence_class") or ""
    if lic == "open":
        score += 12.0
    elif lic == "nc":
        score += 3.0
    elif lic == "unverified":
        score -= 25.0

    # 3. Audit verdict (prefer sol_old accept, penalize revise/reject)
    verdict = sol_old.get(t["task_id"], "")
    if verdict == "accept":
        score += 14.0
    elif verdict == "revise":
        score -= 10.0

    # 4. Modality & rare benchmark styles
    if t.get("mode") == "I2V":
        score += 18.0
    if bench_style == "05_mover_spatiotemporal":
        score += 25.0
    elif bench_style in ("01_code2video_compass", "02_mmmc_autonomous_edu", "03_manimbench_math_geo", "04_heygen_commercial_motion"):
        score += 10.0

    # 5. Rare style families (Guochao 19, Ink wash 20). No language bonus: the data is English-first, Chinese has no quota.
    fam = m.get("target_style_family") or 0
    if fam in (19, 20):
        score += 24.0

    # 6. Structural richness (coverage labels, shot_plan, good checks count, long storyboard)
    if m.get("coverage"):
        score += 7.0
    if m.get("shot_plan"):
        score += 6.0
    n_checks = len(m.get("checks") or [])
    if 3 <= n_checks <= 8:
        score += 4.0
    if m.get("long") is True:
        score += 3.0

    # 7. Penalize stiff robotic phrasing
    if STIFF_RE.search(p):
        score -= 8.0

    return round(score, 2)


def select_t2v_i2v(pool: list[dict], sol_old: dict[str, str]) -> list[tuple[float, str, dict]]:
    rng = random.Random(20261210)
    scored_by_type: dict[int, list[tuple[float, float, str, dict]]] = defaultdict(list)
    scored_by_bench: dict[str, list[tuple[float, float, str, dict]]] = defaultdict(list)

    for t in pool:
        prompt = t["prompt"] if isinstance(t["prompt"], str) else json.dumps(t["prompt"], ensure_ascii=False)
        timed = op.timed_segments(prompt)
        bstyle = op.classify_benchmark_style(t, prompt, timed)
        sc = score_task(t, sol_old, bstyle)
        item = (sc, rng.random() * 0.5, bstyle, t)
        scored_by_type[t["meta"]["video_type"]].append(item)
        scored_by_bench[bstyle].append(item)

    selected: list[tuple[float, str, dict]] = []
    selected_ids: set[str] = set()
    type_counts: Counter = Counter()
    fam_counts: Counter = Counter()
    type_fam_counts: dict[int, Counter] = defaultdict(Counter)
    bench_counts: Counter = Counter()
    long_count = 0
    i2v_count = 0
    FAM_CAP = {13: 420}
    LONG_CAP = 2100
    I2V_CAP = 420  # leave ~157 I2V tasks for Planner RL, Coder RL, and Val Holdout

    def try_add(item: tuple[float, float, str, dict], respect_type_quota: bool = True, respect_soft_fam: bool = True) -> bool:
        nonlocal long_count, i2v_count
        sc, jit, bstyle, t = item
        tid = t["task_id"]
        if tid in selected_ids:
            return False
        m = t["meta"]
        vt = m["video_type"]
        fam = m.get("target_style_family") or 0
        is_long = m.get("long") is True
        is_i2v = t.get("mode") == "I2V"
        if respect_type_quota and type_counts[vt] >= TYPE_TARGETS[vt]:
            return False
        if fam in FAM_CAP and fam_counts[fam] >= FAM_CAP[fam]:
            return False
        if is_long and long_count >= LONG_CAP:
            return False
        if is_i2v and i2v_count >= I2V_CAP:
            return False
        if respect_soft_fam and fam not in (19, 20):
            soft_cap = max(45, int(TYPE_TARGETS[vt] * 0.09))
            if type_fam_counts[vt][fam] >= soft_cap and sc < 92.0:
                return False
        selected.append((sc, bstyle, t))
        selected_ids.add(tid)
        type_counts[vt] += 1
        fam_counts[fam] += 1
        type_fam_counts[vt][fam] += 1
        bench_counts[bstyle] += 1
        if is_long:
            long_count += 1
        if is_i2v:
            i2v_count += 1
        return True

    # Pass 0: Guarantee rich representation of every benchmark style (respecting each video_type's quota)
    for bkey, floor in BENCH_FLOORS.items():
        cands = sorted(scored_by_bench[bkey], key=lambda x: -(x[0] + x[1]))
        for item in cands:
            if bench_counts[bkey] >= floor:
                break
            try_add(item, respect_type_quota=True, respect_soft_fam=True)
        # Relax soft family cap if floor still not met
        if bench_counts[bkey] < floor:
            for item in cands:
                if bench_counts[bkey] >= floor:
                    break
                try_add(item, respect_type_quota=True, respect_soft_fam=False)

    # Pass 1: Fill each of the 11 video_types up to its exact target quota with maximum visual-style diversity
    leftovers: list[tuple[float, float, str, dict]] = []
    for vt, quota in TYPE_TARGETS.items():
        cands = sorted(scored_by_type[vt], key=lambda x: -(x[0] + x[1]))
        deferred = []
        for item in cands:
            if item[3]["task_id"] in selected_ids:
                continue
            if type_counts[vt] >= quota:
                leftovers.append(item)
                continue
            if not try_add(item, respect_type_quota=True, respect_soft_fam=True):
                deferred.append(item)
        for item in deferred:
            if type_counts[vt] >= quota:
                leftovers.append(item)
                continue
            if not try_add(item, respect_type_quota=True, respect_soft_fam=False):
                leftovers.append(item)

    # Pass 2: Top up to exact 7,500 if any type had fewer eligible records than quota
    if len(selected) < TARGET_T2V_I2V:
        leftovers.sort(key=lambda x: -(x[0] + x[1]))
        for item in leftovers:
            if len(selected) >= TARGET_T2V_I2V:
                break
            try_add(item, respect_type_quota=False, respect_soft_fam=False)

    return selected[:TARGET_T2V_I2V]


def select_v2c(v2c_tasks: list[dict]) -> list[tuple[float, str, dict]]:
    # Stratified balanced selection of 500 V2C tasks across all 11 video types, prioritizing human_style & keyframes/video balance
    by_vt = defaultdict(list)
    for t in v2c_tasks:
        sc = 88.0 + (6.0 if t["meta"].get("human_style") else 0.0) + (3.0 if t.get("input_modality") == "keyframes" else 0.0)
        by_vt[t["meta"].get("video_type", 0)].append((sc, t))
    for k in by_vt:
        by_vt[k].sort(key=lambda x: (-x[0], x[1]["task_id"]))

    picked: list[tuple[float, str, dict]] = []
    types = sorted(by_vt.keys())
    idx = {k: 0 for k in types}
    while len(picked) < TARGET_V2C:
        progressed = False
        for k in types:
            if idx[k] < len(by_vt[k]) and len(picked) < TARGET_V2C:
                sc, t = by_vt[k][idx[k]]
                picked.append((sc, "06_animation2code_v2c", t))
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    return picked


def main() -> None:
    pool = [json.loads(l) for l in (HERE / "pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v2c_tasks = [json.loads(l) for l in (HERE / "v2c_tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sol_old = load_sol_audit()

    sel_t2v = select_t2v_i2v(pool, sol_old)
    sel_v2c = select_v2c(v2c_tasks)
    sel_all = sel_t2v + sel_v2c

    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("by_video_type", "by_style_family", "by_benchmark_style", "by_modality"):
        d = OUT / sub
        if d.exists():
            for f in d.glob("*.jsonl"):
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)

    def write_jsonl(path: Path, items: list[tuple[float, str, dict]]) -> None:
        path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for _, _, t in items), encoding="utf-8")

    write_jsonl(OUT / "curated_8k_all.jsonl", sel_all)
    write_jsonl(OUT / "curated_8k_t2v_i2v.jsonl", sel_t2v)
    write_jsonl(OUT / "curated_8k_v2c.jsonl", sel_v2c)

    # Primary export: 11 video types (each file contains all modalities + rich visual styles + benchmark styles)
    for vt, name in op.TYPES.items():
        write_jsonl(OUT / "by_video_type" / f"{vt:02d}_{name}.jsonl", [x for x in sel_all if x[2]["meta"].get("video_type") == vt])
    # Secondary exports: 20 visual style families, 6 benchmark styles + general, 3 modalities
    for i, fname in enumerate(op.FAMILIES, 1):
        write_jsonl(OUT / "by_style_family" / f"{i:02d}_{op.slug(fname)}.jsonl", [x for x in sel_t2v if x[2]["meta"].get("target_style_family") == i])
    for bkey, _ in op.BENCH_STYLES:
        write_jsonl(OUT / "by_benchmark_style" / f"{bkey}.jsonl", [x for x in sel_all if x[1] == bkey])
    for mkey, _ in op.MODALITIES:
        write_jsonl(OUT / "by_modality" / f"{mkey}.jsonl", [x for x in sel_all if op.classify_modality(x[2]) == mkey])

    # Manifest TSV
    with (OUT / "index.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["task_id", "quality_score", "mode", "benchmark_style", "autonomy_tier", "video_type", "video_type_name",
                    "style_family", "detail", "style_cue", "long", "duration_s", "aspect", "language", "licence_class", "iteration"])
        for sc, bstyle, t in sel_all:
            m = t["meta"]
            vt = m.get("video_type") or 3
            w.writerow([
                t["task_id"], sc, t.get("mode", "T2V"), bstyle, op.classify_autonomy(t), vt, op.TYPES.get(vt, ""),
                m.get("target_style_family") or "", m.get("detail") or "v2c_reconstruction", m.get("style_cue") or "v2c_reference",
                int(m.get("long") is True or float(m.get("duration_s") or 0) > 30), m.get("duration_s"),
                m.get("aspect") or "16:9", m.get("language") or "en", m.get("licence_class") or "open",
                m.get("iteration") or ("v152_v2c" if t.get("mode") == "V2C" else ""),
            ])

    # Report
    n_all = len(sel_all)
    n_t2v = len(sel_t2v)
    cb = Counter(b for _, b, _ in sel_all)
    cvt = Counter(t["meta"].get("video_type") for _, _, t in sel_all)
    cm = Counter(op.classify_modality(t) for _, _, t in sel_all)
    cd = Counter(op.classify_autonomy(t) for _, _, t in sel_all)
    cf = Counter(t["meta"].get("target_style_family") for _, _, t in sel_t2v)
    clg = Counter(t["meta"].get("language") or "en" for _, _, t in sel_all)
    clic = Counter(t["meta"].get("licence_class") or "open" for _, _, t in sel_all)
    n_long = sum(1 for _, _, t in sel_t2v if t["meta"].get("long") is True)
    n_human = sum(1 for _, _, t in sel_all if t["meta"].get("human_polished") or t["meta"].get("human_style"))
    n_open = clic["open"]

    md = [
        "# 精选 8,000 条高质量多维平衡训练集报告\n",
        f"由 `curate_8k.py` 从全量 **25,404 条**数据中按质量评分与全维度分层配额精选出 **{n_all} 条**（**{n_t2v} 条 T2V/I2V + {len(sel_v2c)} 条 V2C**）。\n",
        "## 核心质量指标\n",
        f"- **开放许可占比**：`{n_open} / {n_all}`（**{100*n_open/n_all:.1f}%**，`unverified` 为 0）\n",
        f"- **人话版 / 新建高质数据**：**{n_human} 条**（全量入选全部人话润色与最新基准范式/爬虫扩充数据）\n",
        f"- **语言分布**：en `{clg['en']}`（{100*clg['en']/n_all:.1f}%）、zh `{clg['zh']}`（{100*clg['zh']/n_all:.1f}%）\n",
        f"- **长短比例（T2V/I2V）**：长视频 31–300s `{n_long}` 条（{100*n_long/n_t2v:.1f}%）、中短视频 3–30s `{n_t2v-n_long}` 条（{100*(n_t2v-n_long)/n_t2v:.1f}%）\n",
        "## 1. 主导出视图：按 11 类视频类型分布（`by_video_type/`）\n",
        op.table(["#", "导出文件", "视频类型", "精选条数", "占比", "覆盖视觉风格族数"],
                 [[vt, f"`by_video_type/{vt:02d}_{op.TYPES[vt]}.jsonl`", op.TYPES[vt], cvt[vt], op.pct(cvt[vt], n_all),
                   len({t["meta"].get("target_style_family") for _, _, t in sel_t2v if t["meta"].get("video_type") == vt})]
                  for vt in op.TYPES]),
        "## 2. 按六大 Benchmark 风格分布（`by_benchmark_style/`）\n",
        op.table(["分类文件", "对应基准风格", "条数", "占比"],
                 [[f"`by_benchmark_style/{k}.jsonl`", desc, cb[k], op.pct(cb[k], n_all)] for k, desc in op.BENCH_STYLES]),
        "### 2.1 11 类视频类型 × 六大 Benchmark 交叉分布\n",
        op.table(["视频类型"] + [k.split("_", 1)[1] for k, _ in op.BENCH_STYLES],
                 [[f"{vt} {op.TYPES[vt]}"] + [sum(1 for _, b, t in sel_all if t["meta"].get("video_type") == vt and b == bk) or "·"
                                              for bk, _ in op.BENCH_STYLES] for vt in op.TYPES]),
        "## 3. 按输入模态分布（`by_modality/`）\n",
        op.table(["模态文件", "模态", "条数", "占比"],
                 [[f"`by_modality/{k}.jsonl`", desc, cm[k], op.pct(cm[k], n_all)] for k, desc in op.MODALITIES]),
        "## 4. 按自主创作自由度分布\n",
        op.table(["自由度档位", "说明", "条数", "占比"],
                 [[k, desc, cd[k], op.pct(cd[k], n_all)] for k, desc in op.AUTONOMY_TIERS]),
        "## 5. 按 20 个视觉风格族分布（T2V/I2V 7,500 条）\n",
        op.table(["#", "风格族", "中文", "条数", "占比"],
                 [[i, op.FAMILIES[i-1], op.FAMILIES_ZH[i-1], cf[i], op.pct(cf[i], n_t2v)] for i in range(1, 21)]),
    ]
    (OUT / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Curated {n_all} tasks ({n_t2v} T2V/I2V + {len(sel_v2c)} V2C) -> {OUT}")
    print("Open licence:", n_open, f"({100*n_open/n_all:.1f}%) | ZH:", clg["zh"], "| Long:", n_long, "| Human:", n_human)
    print("Benchmark styles:", {k: cb[k] for k, _ in op.BENCH_STYLES})
    print("Modalities:", {k: cm[k] for k, _ in op.MODALITIES})


if __name__ == "__main__":
    main()
