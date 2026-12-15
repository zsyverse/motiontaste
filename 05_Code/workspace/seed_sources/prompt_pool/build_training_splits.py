#!/usr/bin/env python3
"""Split the full task set (pool.jsonl + v2c_tasks.jsonl) into disjoint subsets under data/dataset/.

    python3 -I seed_sources/prompt_pool/build_training_splits.py

  dataset/
    benchmark/         held-out test set: benchmark_400_*.jsonl, benchmark_lite_100.jsonl, BENCHMARK.md,
                       and heldout_related.jsonl (tasks sharing a source with benchmark / val; not trained on)
    val/               500 stratified validation tasks (val_holdout_500_*.jsonl)
    train/
      sft_8k/            8,000 curated tasks (7,500 T2V/I2V + 500 V2C)
      planner_rl_2k/     2,000 T2V/I2V tasks for Planner RL (high autonomy, long, multi-shot)
      coder_rl_2k/       2,000 verifiable <=30s tasks for Coder RL
      reserve_pool/      everything else, sorted by quality score
    README.md, SPLIT_REPORT.md, split_index.tsv

Every task lands in exactly one subset; no source group straddles benchmark / val and a trainable subset.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import curate_8k as c8
import organize_pool as op

OUT = HERE.parent.parent / "dataset"   # data/dataset/
TRAIN = OUT / "train"                   # everything a model may be trained on
VAL = OUT / "val"                       # validation set: checkpoint selection and tuning, never trained on
BENCH = OUT / "benchmark"               # held-out test set; never read by training or pipeline tuning


def write_jsonl(path: Path, items: list[tuple[float, str, dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for _, _, t in items), encoding="utf-8")


def export_by_video_type(base: Path, items: list[tuple[float, str, dict]]) -> None:
    vt_dir = base / "by_video_type"
    if vt_dir.exists():
        for f in vt_dir.glob("*.jsonl"):
            f.unlink()
    vt_dir.mkdir(parents=True, exist_ok=True)
    for vt, name in op.TYPES.items():
        grp = [x for x in items if x[2]["meta"].get("video_type") == vt]
        write_jsonl(vt_dir / f"{vt:02d}_{name}.jsonl", grp)


def export_by_style_and_bench(base: Path, items_all: list[tuple[float, str, dict]], items_t2v: list[tuple[float, str, dict]]) -> None:
    for sub in ("by_style_family", "by_benchmark_style", "by_modality"):
        d = base / sub
        if d.exists():
            for f in d.glob("*.jsonl"):
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)
    for i, fname in enumerate(op.FAMILIES, 1):
        write_jsonl(base / "by_style_family" / f"{i:02d}_{op.slug(fname)}.jsonl",
                    [x for x in items_t2v if x[2]["meta"].get("target_style_family") == i])
    for bkey, _ in op.BENCH_STYLES:
        write_jsonl(base / "by_benchmark_style" / f"{bkey}.jsonl", [x for x in items_all if x[1] == bkey])
    for mkey, _ in op.MODALITIES:
        write_jsonl(base / "by_modality" / f"{mkey}.jsonl", [x for x in items_all if op.classify_modality(x[2]) == mkey])


def planner_rl_score(t: dict, base_score: float, bstyle: str) -> float:
    """Reward tasks where Planner (Rewriter + Controller) decision-making is the primary challenge."""
    m = t["meta"]
    sc = base_score
    # Planner shines on under-specified / autonomous prompts & multi-segment long planning
    detail = m.get("detail")
    if detail == "one_line":
        sc += 22.0
    elif detail == "short_brief":
        sc += 16.0
    elif detail == "structured_brief":
        sc += 6.0
    elif detail == "full_spec":
        sc -= 6.0  # full_spec already did most of the planning; better for Coder RL!

    if m.get("long") is True:
        sc += 20.0  # multi-segment dynamic splitting (31-300s) is core Planner RL!
    shots = int(m.get("shots") or 1)
    if shots >= 3:
        sc += 10.0
    if m.get("shot_plan"):
        sc += 8.0
    if bstyle == "02_mmmc_autonomous_edu":
        sc += 18.0
    if m.get("style_cue") in ("none", "mood"):
        sc += 6.0  # Planner must pick palette, typography, and WCAG-safe theme!
    return round(sc, 2)


def coder_rl_score(t: dict, base_score: float, bstyle: str) -> float:
    """Reward <=30s tasks where Segment Coder execution, Lint/tsc, layout, motion, and visual checks are verifiable."""
    m = t["meta"]
    dur = float(m.get("duration_s") or 0)
    if m.get("long") is True or dur > 30.0:
        return -999.0  # Coder RL strictly trains on <=30s single-segment code generation!
    sc = base_score
    detail = m.get("detail")
    if detail == "full_spec":
        sc += 22.0
    elif detail == "structured_brief":
        sc += 16.0
    elif detail == "short_brief":
        sc += 4.0
    else:
        sc -= 8.0

    if m.get("style_cue") == "tokens":
        sc += 14.0  # concrete hex/WCAG/font tokens are deterministically verifiable!
    n_checks = len(m.get("checks") or [])
    sc += min(12.0, n_checks * 2.5)
    if bstyle in ("03_manimbench_math_geo", "04_heygen_commercial_motion", "05_mover_spatiotemporal", "01_code2video_compass"):
        sc += 15.0
    if t.get("mode") == "I2V":
        sc += 10.0  # asset aspect-lock & non-cropping reward!
    return round(sc, 2)


def stratified_pick(
    candidates: list[tuple[float, str, dict]],
    target_n: int,
    type_weights: dict[int, float],
    score_fn,
    seed: int,
    i2v_cap: int | None = None,
) -> list[tuple[float, str, dict]]:
    rng = random.Random(seed)
    by_vt: dict[int, list[tuple[float, float, str, dict]]] = defaultdict(list)
    for base_sc, bstyle, t in candidates:
        s = score_fn(t, base_sc, bstyle)
        if s <= -500:
            continue
        by_vt[t["meta"]["video_type"]].append((s, rng.random() * 0.4, bstyle, t))
    for vt in by_vt:
        by_vt[vt].sort(key=lambda x: -(x[0] + x[1]))

    total_w = sum(type_weights.values())
    quotas = {vt: max(1, round(target_n * w / total_w)) for vt, w in type_weights.items()}
    quotas[3] += target_n - sum(quotas.values())

    picked: list[tuple[float, str, dict]] = []
    picked_ids: set[str] = set()
    leftovers: list[tuple[float, float, str, dict]] = []
    i2v_n = 0

    for vt, q in quotas.items():
        cands = by_vt[vt]
        taken = 0
        for s, jit, bstyle, t in cands:
            is_i2v = t.get("mode") == "I2V"
            if taken < q and not (i2v_cap is not None and is_i2v and i2v_n >= i2v_cap):
                picked.append((s, bstyle, t))
                picked_ids.add(t["task_id"])
                taken += 1
                if is_i2v:
                    i2v_n += 1
            else:
                leftovers.append((s, jit, bstyle, t))

    if len(picked) < target_n:
        leftovers.sort(key=lambda x: -(x[0] + x[1]))
        for s, jit, bstyle, t in leftovers:
            if len(picked) >= target_n:
                break
            if t["task_id"] in picked_ids:
                continue
            is_i2v = t.get("mode") == "I2V"
            if i2v_cap is not None and is_i2v and i2v_n >= i2v_cap:
                continue
            picked.append((s, bstyle, t))
            picked_ids.add(t["task_id"])
            if is_i2v:
                i2v_n += 1

    return picked[:target_n]


def task_groups(pool: list[dict], v2c_tasks: list[dict]) -> dict[str, str]:
    """Map task_id -> group id. Tasks sharing a source_id, or a V2C task and the text task / reference video it was
    built from, land in one group; a group must never straddle the training side and a held-out split."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pool_ids = {t["task_id"] for t in pool}
    for t in pool:
        for s in t["meta"].get("source_ids") or []:
            parent[find("t:" + t["task_id"])] = find("s:" + str(s))
    for t in v2c_tasks:
        m = t["meta"]
        links = ["c:" + str(m["cand_id"])] if m.get("cand_id") else []
        if t.get("reference_video"):
            links.append("v:" + t["reference_video"])
        if m.get("linked_pool_task_id") in pool_ids:
            links.append("t:" + m["linked_pool_task_id"])
        for k in links:
            parent[find("t:" + t["task_id"])] = find(k)
    return {t["task_id"]: find("t:" + t["task_id"]) for t in pool + v2c_tasks}


def pipeline_dev_task_ids() -> set[str]:
    """Tasks already used to tune video_pipeline (every batch manifest); they may not enter a held-out split."""
    ids: set[str] = set()
    vp = HERE.parent.parent / "video_pipeline"
    for mf in vp.glob("batch_*/manifest.jsonl"):
        ids.update(json.loads(l)["task_id"] for l in mf.read_text(encoding="utf-8").splitlines() if l.strip())
    # batches started by other scripts have no manifest; their per-task folders are named after the task
    ids.update(d.name for d in vp.glob("batch_*/*") if d.is_dir())
    return ids


def balanced_pick(cands: list[dict], n: int, keys: list, rng: random.Random, used_groups: set[str], group_of: dict[str, str]) -> list[dict]:
    """Random pick that keeps the given attributes as even as the candidates allow; one task per source group.
    Every prefix of the result is balanced too, which is what the lite subset relies on."""
    salt = rng.random()
    cands = sorted(cands, key=lambda t: hashlib.md5(f"{salt}:{t['task_id']}".encode()).hexdigest())
    counts = [Counter() for _ in keys]
    out: list[dict] = []
    while len(out) < n:
        cands = [t for t in cands if group_of[t["task_id"]] not in used_groups]
        if not cands:
            break
        best = min(cands, key=lambda t: tuple(c[k(t)] for c, k in zip(counts, keys)))
        out.append(best)
        used_groups.add(group_of[best["task_id"]])
        for c, k in zip(counts, keys):
            c[k(best)] += 1
    return out


# Benchmark layout: (subset, per-type count, lite per-type count). Long tasks exist for 8 of the 11 video types.
BENCH_SHORT_PER_TYPE, BENCH_LONG_PER_TYPE, BENCH_I2V, BENCH_V2C = 20, 14, 28, 40
LITE_SHORT_PER_TYPE, LITE_LONG_PER_TYPE, LITE_I2V, LITE_V2C = 5, 3, 9, 12


def duration_bucket(t: dict) -> str:
    d = float(t["meta"].get("duration_s") or 0)
    for hi, name in ((8, "3-8s"), (15, "8-15s"), (30, "15-30s"), (60, "31-60s"), (120, "61-120s")):
        if d <= hi:
            return name
    return "121-300s"


def pick_benchmark(pool: list[dict], v2c_tasks: list[dict], sol_old: dict[str, str], group_of: dict[str, str],
                   group_size: Counter, dev_ids: set[str]) -> list[tuple[str, bool, dict]]:
    """Held-out test set. Returns (subset, in_lite, task) rows.

    Eligible: open licence (so the set can be released), from a source group of at most 3 tasks, never used to tune
    the pipeline; text tasks also need >= 3 checks, no outstanding 'revise' verdict and no stiff template phrasing.
    Picked at random within strata rather than by quality score, so the set reflects the pool, not its top slice."""
    rng = random.Random(202612104)
    used_groups: set[str] = set()

    def ok(t: dict) -> bool:
        m = t["meta"]
        return (m.get("licence_class") == "open" and group_size[group_of[t["task_id"]]] <= 3
                and t["task_id"] not in dev_ids)

    text = [t for t in pool if ok(t) and len(t["meta"].get("checks") or []) >= 3
            and sol_old.get(t["task_id"]) != "revise" and not c8.STIFF_RE.search(t["prompt"])]
    fam = lambda t: t["meta"].get("target_style_family")
    detail = lambda t: t["meta"].get("detail")
    vtype = lambda t: t["meta"].get("video_type")
    aspect = lambda t: t["meta"].get("aspect")
    rows: list[tuple[str, bool, dict]] = []
    for vt in op.TYPES:
        c = [t for t in text if vtype(t) == vt and t.get("mode") == "T2V" and not t["meta"].get("long")]
        got = balanced_pick(c, BENCH_SHORT_PER_TYPE, [fam, detail, duration_bucket, aspect], rng, used_groups, group_of)
        rows += [("short", i < LITE_SHORT_PER_TYPE, t) for i, t in enumerate(got)]
    for vt in op.TYPES:
        c = [t for t in text if vtype(t) == vt and t.get("mode") == "T2V" and t["meta"].get("long")]
        got = balanced_pick(c, BENCH_LONG_PER_TYPE, [duration_bucket, fam, detail, aspect], rng, used_groups, group_of)
        rows += [("long", i < LITE_LONG_PER_TYPE, t) for i, t in enumerate(got)]
    got = balanced_pick([t for t in text if t.get("mode") == "I2V"], BENCH_I2V, [vtype, fam, detail], rng, used_groups, group_of)
    rows += [("i2v", i < LITE_I2V, t) for i, t in enumerate(got)]
    got = balanced_pick([t for t in v2c_tasks if ok(t)], BENCH_V2C, [lambda t: t.get("input_modality"), vtype], rng, used_groups, group_of)
    rows += [("v2c", i < LITE_V2C, t) for i, t in enumerate(got)]
    return rows


REVIEW_DIMS = ("realistic", "checkable", "feasible", "style", "facts", "diverse")
PREMIUM_TOTAL = 10000


def load_rubric_reviews() -> dict[str, dict]:
    """Latest rubric review (six 1-3 scores + verdict) of every task, from all review files under iterations/ and audit/."""
    latest: dict[str, tuple[float, dict]] = {}
    files = list((HERE / "iterations").rglob("*.json")) + list((HERE / "audit").rglob("*.json"))
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        mt = f.stat().st_mtime
        for tid, v in d.items():
            if isinstance(v, dict) and "realistic" in v and (tid not in latest or latest[tid][0] < mt):
                latest[tid] = (mt, v)
    return {tid: v for tid, (_, v) in latest.items()}


def pick_premium(candidates: list[dict], group_of: dict[str, str]) -> list[tuple[str, dict]]:
    """PREMIUM_TOTAL best-reviewed tasks out of sft_8k + reserve_pool, as even across the 11 video types as the
    reviews allow (a view on those subsets, not a new split). Returns (tier, task) rows.

    Tier A: latest review accepted the task with full marks on every scored dimension.
    Tier B: latest review accepted it, no dimension below 2.
    Both need 3-8 checks, no stiff template phrasing, and an open or non-commercial licence. Unreviewed tasks never
    qualify. Every type gets the same cap (the lowest cap that reaches the total); inside a type tier A goes before
    tier B, and each step evens out style family, detail level, duration bucket and aspect. One task per source
    group. Open and non-commercial licences are treated alike: the project's use is non-commercial (user, 2026-12-11)."""
    reviews = load_rubric_reviews()

    def tier(t: dict) -> str | None:
        r = reviews.get(t["task_id"])
        m = t["meta"]
        if (r is None or r.get("verdict") != "accept" or not 3 <= len(m.get("checks") or []) <= 8
                or c8.STIFF_RE.search(t["prompt"]) or m.get("licence_class") not in ("open", "nc")):
            return None
        scores = [r.get(k) for k in REVIEW_DIMS if r.get(k) is not None]
        return "A" if all(x == 3 for x in scores) else "B" if all(x >= 2 for x in scores) else None

    tiers = {t["task_id"]: tier(t) for t in candidates}
    by_type = {vt: [t for t in candidates if t["meta"].get("video_type") == vt and tiers[t["task_id"]]] for vt in op.TYPES}
    # lowest per-type cap whose total reaches PREMIUM_TOTAL (types with fewer qualified tasks give all they have)
    cap = next((c for c in range(1, max(map(len, by_type.values())) + 1)
                if sum(min(c, len(v)) for v in by_type.values()) >= PREMIUM_TOTAL), 10 ** 9)

    rng = random.Random(202612111)
    used_groups: set[str] = set()
    keys = [lambda t: t["meta"].get("target_style_family"), lambda t: t["meta"].get("detail"), duration_bucket,
            lambda t: t["meta"].get("aspect")]
    picked: dict[int, list[dict]] = {}
    for vt, c in by_type.items():
        got: list[dict] = []
        for a in ("A", "B"):
            got += balanced_pick([t for t in c if tiers[t["task_id"]] == a], cap - len(got), keys, rng, used_groups, group_of)
        picked[vt] = got
    # one task per source group can leave the total a little short; top up from the types that still have tasks
    short = PREMIUM_TOTAL - sum(map(len, picked.values()))
    for vt in sorted(by_type, key=lambda v: len(picked[v])):
        if short <= 0:
            break
        ids = {t["task_id"] for t in picked[vt]}
        for a in ("A", "B"):
            sub = [t for t in by_type[vt] if t["task_id"] not in ids and tiers[t["task_id"]] == a]
            more = balanced_pick(sub, short, keys, rng, used_groups, group_of)
            picked[vt] += more
            short -= len(more)
    return [(tiers[t["task_id"]], t) for vt in op.TYPES for t in picked[vt]]


def benchmark_card(rows: list[tuple[str, bool, dict]], n_related: int, n_dev: int) -> str:
    def dist(sub_rows: list[tuple[str, bool, dict]], key) -> str:
        c = Counter(key(t) for _, _, t in sub_rows)
        return "、".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: str(kv[0])))

    subsets = [("short", "短片 T2V（3–30 秒）"), ("long", "长片 T2V（31–300 秒）"), ("i2v", "带图片素材 I2V"), ("v2c", "参考视频 / 关键帧重建 V2C")]
    by = {s: [r for r in rows if r[0] == s] for s, _ in subsets}
    text_rows = [r for r in rows if r[0] != "v2c"]
    n_checks = sum(len(t["meta"].get("checks") or []) for _, _, t in rows)
    fams = Counter(t["meta"].get("target_style_family") for _, _, t in text_rows)
    reviews = load_rubric_reviews()
    text_tasks = [t for _, _, t in text_rows]
    not_acc = sorted(t["task_id"] for t in text_tasks if (reviews.get(t["task_id"]) or {}).get("verdict") != "accept")
    n_acc = len(text_tasks) - len(not_acc)
    (BENCH / "not_accepted.txt").write_text("".join(x + "\n" for x in not_acc), encoding="utf-8")
    md = [
        "# 留出测试集（benchmark_400）\n",
        f"由 `build_training_splits.py` 生成，共 **{len(rows)} 条**任务、{n_checks} 条核对项（`meta.checks`）；"
        f"其中 `benchmark_lite_100.jsonl` 是 {sum(1 for r in rows if r[1])} 条的小子集，各层按同样比例取，用于训练中途的快速对比。"
        "名称是目录名，论文里叫什么待定。\n",
        "## 组成\n",
        op.table(["子集", "文件", "条数", "lite", "时长分布", "画幅", "详细程度"],
                 [[name, f"`benchmark_400_{s}.jsonl`", len(by[s]), sum(1 for r in by[s] if r[1]),
                   dist(by[s], duration_bucket), dist(by[s], lambda t: t["meta"].get("aspect") or "—"),
                   dist(by[s], lambda t: t["meta"].get("detail") or "—")] for s, name in subsets]),
        f"- 短片：11 类视频类型各 {BENCH_SHORT_PER_TYPE} 条。长片：池里有长任务的 8 类各 {BENCH_LONG_PER_TYPE} 条"
        "（片头、屏幕元素、背景循环三类没有长任务）。\n"
        f"- 20 个风格族全部出现，最少的一族 {min(fams.values())} 条、最多 {max(fams.values())} 条（T2V / I2V 共 {len(text_rows)} 条）。\n"
        f"- 语言：{dist(rows, lambda t: t['meta'].get('language') or 'en')}。没有设语言配额，是池内比例的自然结果。\n"
        "- 逐条属性见 `benchmark_index.tsv`。\n",
        "## 怎么选的\n",
        "- **入选条件**：开放许可（可以随论文公开）；文本任务至少 3 条核对项、没有未处理的“需修改”审稿结论、不是模板化的生硬写法。\n"
        "- **层内随机**：在“视频类型 × 时长档”的每一层里随机取，同时让风格族、详细程度、画幅尽量均匀。"
        "没有按质量分取头部，所以难度分布接近任务池本身，而不是其中最好写的一批。\n"
        f"- **与训练隔离**：每条任务与共用来源的任务（同一 `source_ids`，或 V2C 任务与其对应的文本任务 / 参考视频）视为一组，"
        f"整组不进任何训练子集；同组里没被选中的任务放在 `heldout_related.jsonl`（连同验证集的同组任务共 {n_related} 条）。"
        f"调 video_pipeline 时用过的 {n_dev} 条任务不入选。benchmark 与 `val_holdout_500` 也互不同源。\n"
        "- **与外部评测集不重合**：2026-12-11 用 `check_tasks.py` 对全部文本任务重查（含与外部评测集提示词的重合检查），硬失败 0 条。\n"
        f"- **逐条审稿**：{n_acc} / {len(text_tasks)} 条文本任务的最新审稿结论是通过（提示词可行、核对项与提示词逐条对应）；"
        "没通过的任务在 2026-12-11 按审稿意见原地修改并复审，任务编号不变（见 `seed_sources/prompt_pool/pool_revisions.jsonl`）。"
        + ("" if n_acc == len(text_tasks) else f"仍未通过的 {len(text_tasks) - n_acc} 条列在 `not_accepted.txt`，报告分数时要注明是否包含它们。") + "\n",
        "## 参考了哪些评测集\n",
        op.table(["评测集", "规模", "借鉴的做法", "本集的对应"], [
            ["Code2Video-Compass", "2,104 条，无标准答案视频，规则 + 评委打分", "多类型、多模态输入；逐条核对项", "T2V / I2V / V2C 三种输入；每条任务自带核对项"],
            ["VibeVideoBench", "239 条，目标时长中位数约 2 分钟", "长视频单独成层", f"长片 {len(by['long'])} 条，31–60 / 61–120 / 121–300 秒三档均衡"],
            ["MotionGraphicsBench", "100 条，每条带验证程序", "小而可逐条验证", "核对项逐条判成立 / 不成立；lite 子集 100 条"],
            ["HeyGen Code2Video", "3.6–7.5 秒无声单片段，成对比较", "短片 + 成对胜率", "短片含 3–8 秒档；成对比较作为品味指标"],
            ["Animation2Code", "1,069 条，带真值代码的网页动画", "参考视频 → 代码重建", f"V2C {len(by['v2c'])} 条，视频输入与关键帧输入各半"],
        ]),
        "与它们的区别：任务按“视频类型 × 风格族”分层，而且有同分布的训练集，可以直接衡量训练带来的提升；"
        "外部评测集仍作为第二组评测（见论文主实验设置），不由本集替代。\n",
        "## 怎么评\n",
        "评测标准见 [`eval/EVALUATION.md`](../../eval/EVALUATION.md)（协议 1.1），评测程序是 `eval/run_eval.py`。主表四项：成片率、核对项成立比例（主指标）、"
        "任务通过率、质量分（1–5）；V2C 报与参考视频的相似度；两个系统之间另报成对胜率。所有指标以全部任务为分母，成片失败记零分。\n"
        "\n当前 video_pipeline 的批量脚本只跑不带素材的 T2V 任务，I2V 和 V2C 两个子集要等流水线支持后才能评。\n",
    ]
    return "\n".join(md)


def main() -> None:
    pool = [json.loads(l) for l in (HERE / "pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v2c_tasks = [json.loads(l) for l in (HERE / "v2c_tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sol_old = c8.load_sol_audit()

    # Pre-score every T2V/I2V task once
    all_t2v_scored: list[tuple[float, str, dict]] = []
    for t in pool:
        prompt = t["prompt"] if isinstance(t["prompt"], str) else json.dumps(t["prompt"], ensure_ascii=False)
        timed = op.timed_segments(prompt)
        bstyle = op.classify_benchmark_style(t, prompt, timed)
        sc = c8.score_task(t, sol_old, bstyle)
        all_t2v_scored.append((sc, bstyle, t))

    all_v2c_scored = [(88.0 + (6.0 if t["meta"].get("human_style") else 0.0), "06_animation2code_v2c", t) for t in v2c_tasks]
    item_of = {x[2]["task_id"]: x for x in all_t2v_scored + all_v2c_scored}
    group_of = task_groups(pool, v2c_tasks)
    group_size = Counter(group_of.values())
    members: dict[str, list[str]] = defaultdict(list)
    for tid, g in group_of.items():
        members[g].append(tid)
    dev_ids = pipeline_dev_task_ids()

    # 0. Benchmark (held-out test set), picked first. Its source-group mates are kept out of every training split.
    bench_rows = pick_benchmark(pool, v2c_tasks, sol_old, group_of, group_size, dev_ids)
    benchmark = [item_of[t["task_id"]] for _, _, t in bench_rows]
    bench_ids = {t["task_id"] for _, _, t in bench_rows}
    related_ids = {tid for b in bench_ids for tid in members[group_of[b]]} - bench_ids
    held = bench_ids | related_ids

    # 1. SFT 8k (exact curated 8,000 = 7,500 T2V/I2V + 500 V2C)
    sft_t2v = c8.select_t2v_i2v([t for t in pool if t["task_id"] not in held], sol_old)
    sft_v2c = c8.select_v2c([t for t in v2c_tasks if t["task_id"] not in held])
    sft_all = sft_t2v + sft_v2c
    used_ids = {t["task_id"] for _, _, t in sft_all} | held
    sft_groups = {group_of[t["task_id"]] for _, _, t in sft_all}

    rem_t2v = [x for x in all_t2v_scored if x[2]["task_id"] not in used_ids]
    rem_v2c = [x for x in all_v2c_scored if x[2]["task_id"] not in used_ids]

    def val_ok(x: tuple[float, str, dict]) -> bool:
        tid = x[2]["task_id"]
        return group_of[tid] not in sft_groups and group_size[group_of[tid]] <= 3 and tid not in dev_ids

    def val_score(t: dict, sc: float, bstyle: str) -> float:
        # random within each video type (the jitter in stratified_pick decides), so val mirrors the pool the way the
        # benchmark does; only tasks with an unverified licence or an outstanding 'revise' verdict are left out
        return -999.0 if t["meta"].get("licence_class") == "unverified" or sol_old.get(t["task_id"]) == "revise" else 0.0

    # 2. Val Holdout 500 (450 T2V/I2V + 50 V2C, stratified across all 11 video types, cap I2V at 35)
    val_weights = {1: 42, 2: 42, 3: 80, 4: 45, 5: 35, 6: 40, 7: 30, 8: 35, 9: 28, 10: 38, 11: 35}
    val_t2v = stratified_pick([x for x in rem_t2v if val_ok(x)], 450, val_weights, val_score, seed=202612101, i2v_cap=35)
    rng_v = random.Random(202612101)
    rem_v2c_shuf = [x for x in rem_v2c if val_ok(x)]
    rng_v.shuffle(rem_v2c_shuf)
    val_v2c = rem_v2c_shuf[:50]
    val_all = val_t2v + val_v2c
    val_ids = {t["task_id"] for _, _, t in val_all}
    related_ids |= {tid for v in val_ids for tid in members[group_of[v]]} - val_ids
    heldout_related = [item_of[tid] for tid in sorted(related_ids)]
    used_ids.update(val_ids | related_ids)

    rem_t2v = [x for x in rem_t2v if x[2]["task_id"] not in used_ids]
    rem_v2c = [x for x in rem_v2c if x[2]["task_id"] not in used_ids]

    # 3. Planner RL 2,000 (T2V/I2V: autonomous high-freedom + multi-segment long planning, cap I2V at 50)
    planner_weights = {1: 160, 2: 160, 3: 520, 4: 220, 5: 130, 6: 140, 7: 70, 8: 120, 9: 90, 10: 260, 11: 130}
    planner_rl = stratified_pick(rem_t2v, 2000, planner_weights, planner_rl_score, seed=202612102, i2v_cap=50)
    used_ids.update(t["task_id"] for _, _, t in planner_rl)
    rem_t2v = [x for x in rem_t2v if x[2]["task_id"] not in used_ids]

    # 4. Coder RL 2,000 (1,800 verifiable <=30s T2V/I2V + 200 V2C reconstruction, gets remaining ~72 I2V!)
    coder_weights = {1: 140, 2: 140, 3: 460, 4: 220, 5: 130, 6: 160, 7: 70, 8: 100, 9: 70, 10: 190, 11: 120}
    coder_v2c = rem_v2c[:200]  # fewer than 200 are left once benchmark and val hold out theirs; text tasks fill up to 2,000
    coder_t2v = stratified_pick(rem_t2v, 2000 - len(coder_v2c), coder_weights, coder_rl_score, seed=202612103, i2v_cap=75)
    coder_rl = coder_t2v + coder_v2c
    used_ids.update(t["task_id"] for _, _, t in coder_rl)

    # 5. Reserve Pool (ALL remaining tasks preserved intact, sorted by quality score descending!)
    reserve_t2v = sorted([x for x in rem_t2v if x[2]["task_id"] not in used_ids], key=lambda x: (-x[0], x[2]["task_id"]))
    reserve_v2c = [x for x in rem_v2c if x[2]["task_id"] not in used_ids]
    reserve_all = reserve_t2v + reserve_v2c

    # Strict disjointness & completeness assertions
    splits = {
        "benchmark_400": benchmark,
        "heldout_related": heldout_related,
        "sft_8k": sft_all,
        "planner_rl_2k": planner_rl,
        "coder_rl_2k": coder_rl,
        "val_holdout_500": val_all,
        "reserve_pool": reserve_all,
    }
    seen_check: set[str] = set()
    for name, grp in splits.items():
        ids = {t["task_id"] for _, _, t in grp}
        assert len(ids) == len(grp), f"Duplicate IDs inside {name}"
        overlap = seen_check & ids
        assert not overlap, f"Overlap between {name} and earlier splits: {len(overlap)}"
        seen_check |= ids
    total_expected = len(pool) + len(v2c_tasks)
    assert len(seen_check) == total_expected, f"Missing tasks: {len(seen_check)} != {total_expected}"
    # Source isolation: no group holds both a held-out task (benchmark / val) and a task that can be trained on
    split_of = {t["task_id"]: name for name, grp in splits.items() for _, _, t in grp}
    train_side = {"sft_8k", "planner_rl_2k", "coder_rl_2k", "reserve_pool"}
    for g, tids in members.items():
        names = {split_of[tid] for tid in tids}
        assert not (names & {"benchmark_400", "val_holdout_500"} and names & train_side), f"group {g} straddles {names}"
        assert not {"benchmark_400", "val_holdout_500"} <= names, f"group {g} is in both benchmark and val"
    assert not (dev_ids & (bench_ids | val_ids))
    # Frozen assignment (2026-12-11, generation of training data has started): a rerun may refresh contents, never move a task.
    frozen_path = HERE / "split_frozen_20261211.tsv"
    if frozen_path.exists():
        frozen = dict(l.split("\t") for l in frozen_path.read_text(encoding="utf-8").splitlines()[1:] if l.strip())
        moved = [tid for tid, name in split_of.items() if frozen.get(tid) != name]
        assert not moved and len(frozen) == len(split_of), f"{len(moved)} tasks would change split (e.g. {moved[:3]}); the split is frozen, see {frozen_path.name}"

    # Accepted in-place revisions (work/pipeline/collect_revisions.py): same task ids, better prompt / checks. Applied only
    # now, after every split decision, so the splits stay exactly as they were computed from pool.jsonl.
    rev_path = HERE / "pool_revisions.jsonl"
    n_revised = 0
    if rev_path.exists():
        revs = {}
        for l in rev_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l); revs[r["task_id"]] = r
        for t in pool:
            if t["task_id"] in revs:
                r = revs[t["task_id"]]; t.clear(); t.update(r); n_revised += 1
    print(f"in-place revisions applied: {n_revised}")

    # V2C canvas with the reference video's aspect ratio (work/pipeline/make_v2c_canvas.py): v2c_tasks.jsonl says
    # 1920x1080 for every task, which is wrong for portrait / square / 4:3 references. Same task ids, same splits.
    cv_path = HERE / "v2c_canvas.tsv"
    n_canvas = 0
    if cv_path.exists():
        sizes = {p[0]: (int(p[1]), int(p[2])) for p in (l.split("\t") for l in cv_path.read_text(encoding="utf-8").splitlines()[1:] if l.strip())}
        for t in v2c_tasks:
            if t["task_id"] in sizes and (t["canvas"]["width"], t["canvas"]["height"]) != sizes[t["task_id"]]:
                t["canvas"]["width"], t["canvas"]["height"] = sizes[t["task_id"]]; n_canvas += 1
    print(f"V2C canvases set from the reference aspect ratio: {n_canvas}")

    # Export all 5 splits cleanly
    OUT.mkdir(parents=True, exist_ok=True)

    # Benchmark 400 (+ lite 100) and the tasks held out because they share a source with benchmark / val
    d_b = BENCH
    write_jsonl(d_b / "benchmark_400_all.jsonl", benchmark)
    for sub in ("short", "long", "i2v", "v2c"):
        write_jsonl(d_b / f"benchmark_400_{sub}.jsonl", [item_of[t["task_id"]] for s, _, t in bench_rows if s == sub])
    write_jsonl(d_b / "benchmark_lite_100.jsonl", [item_of[t["task_id"]] for _, lite, t in bench_rows if lite])
    with (d_b / "benchmark_index.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["task_id", "subset", "lite", "mode", "video_type", "video_type_name", "style_family", "detail",
                    "style_cue", "duration_s", "aspect", "language", "n_checks"])
        for sub, lite, t in bench_rows:
            m = t["meta"]
            c = t["canvas"]
            w.writerow([t["task_id"], sub, int(lite), t["mode"], m.get("video_type"), op.TYPES.get(m.get("video_type"), ""),
                        m.get("target_style_family") or "", m.get("detail") or "", m.get("style_cue") or "",
                        round(c["durationInFrames"] / c["fps"], 1), m.get("aspect") or f'{c["width"]}x{c["height"]}',
                        m.get("language") or "en", len(m.get("checks") or [])])
    (d_b / "BENCHMARK.md").write_text(benchmark_card(bench_rows, len(heldout_related), len(dev_ids)), encoding="utf-8")
    write_jsonl(BENCH / "heldout_related.jsonl", heldout_related)

    # SFT 8k
    d_sft = TRAIN / "sft_8k"
    write_jsonl(d_sft / "sft_8k_all.jsonl", sft_all)
    write_jsonl(d_sft / "sft_8k_t2v_i2v.jsonl", sft_t2v)
    write_jsonl(d_sft / "sft_8k_v2c.jsonl", sft_v2c)
    export_by_video_type(d_sft, sft_all)
    export_by_style_and_bench(d_sft, sft_all, sft_t2v)

    # Planner RL 2k
    d_prl = TRAIN / "planner_rl_2k"
    write_jsonl(d_prl / "planner_rl_2k.jsonl", planner_rl)
    export_by_video_type(d_prl, planner_rl)

    # Coder RL 2k
    d_crl = TRAIN / "coder_rl_2k"
    write_jsonl(d_crl / "coder_rl_2k_all.jsonl", coder_rl)
    write_jsonl(d_crl / "coder_rl_2k_t2v_i2v.jsonl", coder_t2v)
    write_jsonl(d_crl / "coder_rl_2k_v2c.jsonl", coder_v2c)
    export_by_video_type(d_crl, coder_rl)

    # Val Holdout 500
    d_val = VAL
    write_jsonl(d_val / "val_holdout_500_all.jsonl", val_all)
    write_jsonl(d_val / "val_holdout_500_t2v_i2v.jsonl", val_t2v)
    write_jsonl(d_val / "val_holdout_500_v2c.jsonl", val_v2c)
    export_by_video_type(d_val, val_all)

    # Reserve Pool
    d_res = TRAIN / "reserve_pool"
    write_jsonl(d_res / "reserve_pool_all.jsonl", reserve_all)
    write_jsonl(d_res / "reserve_pool_t2v_i2v.jsonl", reserve_t2v)
    write_jsonl(d_res / "reserve_pool_v2c.jsonl", reserve_v2c)
    export_by_video_type(d_res, reserve_all)

    # Premium: the best-reviewed, type-balanced tasks inside sft_8k + reserve_pool, to generate training data from first
    premium_rows = pick_premium([t for _, _, t in sft_t2v + reserve_t2v], group_of)
    premium = [t for _, t in premium_rows]
    ptier = {t["task_id"]: a for a, t in premium_rows}
    d_p = TRAIN / "premium"
    if d_p.exists():
        for f in d_p.glob("*"):
            f.unlink()
    write_jsonl(d_p / f"premium_{len(premium)}.jsonl", [item_of[t["task_id"]] for t in premium])
    with (d_p / "premium_index.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["task_id", "tier", "from_split", "mode", "video_type", "video_type_name", "style_family", "detail", "style_cue",
                    "duration_s", "aspect", "language", "licence_class", "n_checks"])
        for t in premium:
            m = t["meta"]
            w.writerow([t["task_id"], ptier[t["task_id"]], split_of[t["task_id"]], t["mode"], m.get("video_type"), op.TYPES.get(m.get("video_type"), ""),
                        m.get("target_style_family") or "", m.get("detail") or "", m.get("style_cue") or "",
                        m.get("duration_s"), m.get("aspect") or "", m.get("language") or "en", m.get("licence_class"),
                        len(m.get("checks") or [])])

    def pdist(key) -> str:
        c = Counter(key(t) for t in premium)
        return "、".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: str(kv[0])))

    pfam = Counter(t["meta"].get("target_style_family") for t in premium)
    n_now = sum(1 for t in premium if t["mode"] == "T2V" and float(t["meta"].get("duration_s") or 0) <= 75)
    (d_p / "PREMIUM.md").write_text(
        f"# 精选任务（premium_{len(premium)}）\n\n"
        f"由 `build_training_splits.py` 生成，共 **{len(premium)} 条**，全部来自 `sft_8k` 和 `reserve_pool`"
        "（是这两个子集里的一个选集，不是新的划分；不含 RL、验证集和测试集的任务）。用来最先生成训练数据。\n\n"
        "## 入选条件\n\n"
        "- **A 档**：最近一次逐条审稿的结论是通过，且真实性、可核对、可实现、风格、事实、多样性各项都是满分（3 分制）。\n"
        "- **B 档**：最近一次审稿的结论是通过，各项不低于 2 分。\n"
        "- 两档都要求核对项 3–8 条、不是模板化的生硬写法、许可为开放或非商用（本项目是非商用用途，两种许可同等对待）。没有审稿记录的任务不入选。\n\n"
        "## 均衡方式\n\n"
        f"目标 {PREMIUM_TOTAL} 条。11 类视频类型用同一个上限（能凑够总数的最低上限），合格任务不够上限的类型有多少取多少；"
        "类型内先取 A 档再取 B 档，每一步都让风格族、详细程度、时长档、画幅尽量均匀；共用来源的任务只取一条。"
        "只想要 A 档时按 `premium_index.tsv` 的 `tier` 列筛。\n\n"
        + op.table(["视频类型", "条数", "A 档", "B 档", "其中长片", "非商用许可", "风格族数"],
                   [[f"{vt} {op.TYPES[vt]}"] + (lambda g: [len(g), sum(1 for t in g if ptier[t["task_id"]] == "A"), sum(1 for t in g if ptier[t["task_id"]] == "B"), sum(1 for t in g if t["meta"].get("long")),
                     sum(1 for t in g if t["meta"].get("licence_class") == "nc"),
                     len({t["meta"].get("target_style_family") for t in g})])([t for t in premium if t["meta"].get("video_type") == vt])
                    for vt in op.TYPES])
        + f"\n- 时长：{pdist(duration_bucket)}\n- 详细程度：{pdist(lambda t: t['meta'].get('detail'))}\n"
        f"- 画幅：{pdist(lambda t: t['meta'].get('aspect'))}\n- 输入：{pdist(lambda t: t['mode'])}\n"
        f"- 语言：{pdist(lambda t: t['meta'].get('language') or 'en')}（没有设语言配额）\n"
        f"- 来自：{pdist(lambda t: split_of[t['task_id']])}\n"
        f"- 风格族：20 族中出现 {len(pfam)} 族，最少 {min(pfam.values())} 条、最多 {max(pfam.values())} 条\n"
        f"- 当前批量脚本能直接跑的（不带素材的 T2V、不超过 75 秒）：{n_now} 条\n\n"
        "“优质”指任务写得好（审稿通过且分高），不代表生成出来的视频一定好；成片仍要过入选判定。逐条属性见 `premium_index.tsv`。\n",
        encoding="utf-8")

    # Master split_index.tsv (25,404 rows)
    with (OUT / "split_index.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["task_id", "split", "score", "mode", "benchmark_style", "video_type", "video_type_name",
                    "style_family", "detail", "style_cue", "long", "duration_s", "language", "licence_class"])
        for sname, grp in splits.items():
            for sc, bstyle, t in grp:
                m = t["meta"]
                vt = m.get("video_type") or 3
                w.writerow([
                    t["task_id"], sname, sc, t.get("mode", "T2V"), bstyle, vt, op.TYPES.get(vt, ""),
                    m.get("target_style_family") or "", m.get("detail") or "v2c_reconstruction",
                    m.get("style_cue") or "v2c_reference",
                    int(m.get("long") is True or float(m.get("duration_s") or 0) > 30),
                    m.get("duration_s"), m.get("language") or "en", m.get("licence_class") or "open",
                ])

    # Write SPLIT_REPORT.md
    def stats_row(label: str, grp: list[tuple[float, str, dict]]) -> list:
        n = len(grp)
        n_t2v = sum(1 for _, _, t in grp if t.get("mode", "T2V") == "T2V")
        n_i2v = sum(1 for _, _, t in grp if t.get("mode") == "I2V")
        n_v2c = sum(1 for _, _, t in grp if t.get("mode") == "V2C")
        n_long = sum(1 for _, _, t in grp if t["meta"].get("long") is True)
        n_open = sum(1 for _, _, t in grp if (t["meta"].get("licence_class") or "open") == "open")
        n_zh = sum(1 for _, _, t in grp if t["meta"].get("language") == "zh")
        return [label, n, f"{n_t2v} / {n_i2v} / {n_v2c}", f"{n_long} ({op.pct(n_long, n)})",
                f"{n_open} ({op.pct(n_open, n)})", f"{n_zh} ({op.pct(n_zh, n)})"]

    md = [
        "# 全量数据无重叠切分报告（Benchmark + SFT + Planner RL + Coder RL + Val + Reserve）\n",
        f"由 `build_training_splits.py` 生成。全量 **{total_expected} 条**任务切分为 {len(splits)} 个子集，两两无交集，不丢弃任何一条。"
        "共用来源的任务（同一 `source_ids`，或 V2C 任务与它对应的文本任务 / 参考视频）不会一边在 `benchmark_400` / `val_holdout_500`、一边在可训练的子集里；"
        f"调流水线用过的 {len(dev_ids)} 条任务不进这两个留出集。\n",
        "## 1. 子集总览\n",
        op.table(["子集目录", "条数", "T2V / I2V / V2C", "长视频 (31–300s)", "开放许可", "中文"],
                 [stats_row(f"`{k}/`", v) for k, v in splits.items()]
                 + [stats_row("**全量合计**", [x for v in splits.values() for x in v])]),
        "## 2. 各子集定位与筛选原则\n",
        "- **`benchmark/`（400 条）**：留出测试集，只用于最终评测，说明见 `benchmark/BENCHMARK.md`。\n"
        f"- **`benchmark/heldout_related.jsonl`（{len(heldout_related)} 条）**：与 benchmark 或验证集任务共用来源的任务，不能用于训练，也不计入评测。\n"
        "- **`train/sft_8k/`（8,000 条：7,500 T2V/I2V + 500 V2C）**：核心精挑细选训练集。按 11 类视频类型主导出，每类覆盖 19–20 个视觉风格族，6 大 Benchmark 风格占比 60.1%，优先囊括全部高质人话版与审核通过样本。\n"
        "- **`train/planner_rl_2k/`（2,000 条 T2V/I2V）**：专为 **Planner（Rewriter + Controller）RL** 设计。高权重筛选高自主度（`one_line` / `short_brief` / `MMMC`）、多镜头及 31–300s 长视频规划任务（重点考验时长闭合、动态切段、WCAG 配色与分镜结构规划）。\n"
        f"- **`train/coder_rl_2k/`（2,000 条：{len(coder_t2v)} ≤30s T2V/I2V + {len(coder_v2c)} V2C）**：专为 **Segment Coder RL** 设计。严格限定 ≤30s 单段可验证代码生成（零超长任务），高权重筛选 `full_spec`、`structured_brief`、带 `tokens` 精确配色/字体、几何/动效/状态可程序化核验 `checks` 与 V2C 复现任务。\n"
        "- **`val/`（500 条：450 T2V/I2V + 50 V2C）**：分层留出验证集，与 SFT、Planner RL、Coder RL 均 100% 无重叠，用于统一评测各阶段训练收益。\n"
        f"- **`train/reserve_pool/`（{len(reserve_all)} 条）**：全量保留的备选扩容池，已按质量分从高到低排序并同步按 11 类视频类型拆分；后续若某类效果不足，直接从头部按类增补即可，零重复风险。\n",
        "## 3. 各子集 × 11 类视频类型分布\n",
        op.table(["视频类型"] + list(splits) + ["合计"],
                 [[f"{vt} {op.TYPES[vt]}"]
                  + [sum(1 for _, _, t in splits[s] if t["meta"].get("video_type") == vt) for s in splits]
                  + [sum(1 for s in splits for _, _, t in splits[s] if t["meta"].get("video_type") == vt)]
                  for vt in op.TYPES]),
        "## 4. Planner RL vs Coder RL 特征对比（验证切分针对性）\n",
        op.table(["指标", "planner_rl_2k (2,000)", "coder_rl_2k (2,000)"], [
            ["长视频 31–300s",
             f"{sum(1 for _,_,t in planner_rl if t['meta'].get('long') is True)} ({op.pct(sum(1 for _,_,t in planner_rl if t['meta'].get('long') is True), 2000)})",
             f"{sum(1 for _,_,t in coder_rl if t['meta'].get('long') is True)} (0.0%，严格 ≤30s)"],
            ["高自主度（one_line + short_brief）",
             f"{sum(1 for _,_,t in planner_rl if t['meta'].get('detail') in ('one_line','short_brief'))} ({op.pct(sum(1 for _,_,t in planner_rl if t['meta'].get('detail') in ('one_line','short_brief')), 2000)})",
             f"{sum(1 for _,_,t in coder_rl if t['meta'].get('detail') in ('one_line','short_brief'))} ({op.pct(sum(1 for _,_,t in coder_rl if t['meta'].get('detail') in ('one_line','short_brief')), 2000)})"],
            ["强规范/可核验（structured + full_spec + V2C）",
             f"{sum(1 for _,_,t in planner_rl if t['meta'].get('detail') in ('structured_brief','full_spec') or t.get('mode')=='V2C')} ({op.pct(sum(1 for _,_,t in planner_rl if t['meta'].get('detail') in ('structured_brief','full_spec') or t.get('mode')=='V2C'), 2000)})",
             f"{sum(1 for _,_,t in coder_rl if t['meta'].get('detail') in ('structured_brief','full_spec') or t.get('mode')=='V2C')} ({op.pct(sum(1 for _,_,t in coder_rl if t['meta'].get('detail') in ('structured_brief','full_spec') or t.get('mode')=='V2C'), 2000)})"],
            ["带精确配色/字体 tokens",
             f"{sum(1 for _,_,t in planner_rl if t['meta'].get('style_cue') == 'tokens')}",
             f"{sum(1 for _,_,t in coder_rl if t['meta'].get('style_cue') == 'tokens')}"],
            ["开放许可占比",
             f"{op.pct(sum(1 for _,_,t in planner_rl if (t['meta'].get('licence_class') or 'open')=='open'), 2000)}",
             f"{op.pct(sum(1 for _,_,t in coder_rl if (t['meta'].get('licence_class') or 'open')=='open'), 2000)}"],
        ]),
    ]
    (OUT / "SPLIT_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    n = {k: len(v) for k, v in splits.items()}
    (OUT / "README.md").write_text(f"""# 数据集

由 `seed_sources/prompt_pool/build_training_splits.py` 从任务池（`pool.jsonl` + `v2c_tasks.jsonl`，共 {total_expected} 条）生成，不要手改；要改就改脚本后重跑。
这里的每一行都是**任务**（提示词 + 画布 + 核对项），不是训练样本；训练样本要用 video_pipeline 跑这些任务后导出。

| 目录 | 内容 | 条数 | 用途 |
|---|---|---|---|
| `train/sft_8k/` | SFT 任务 | {n['sft_8k']} | 批量生成训练样本的任务来源 |
| `train/planner_rl_2k/` | Planner RL 任务 | {n['planner_rl_2k']} | 偏高自主度、长视频 |
| `train/coder_rl_2k/` | Coder RL 任务 | {n['coder_rl_2k']} | 全部不超过 30 秒 |
| `val/` | 验证集 `val_holdout_500_*.jsonl` | {n['val_holdout_500']} | 训练中选检查点、调参；不进训练 |
| `train/reserve_pool/` | 备用任务 | {n['reserve_pool']} | 按质量分排序，某类不够时从头部补 |
| `train/premium/` | 精选任务：审稿通过且分高、11 类尽量均衡，选自 `sft_8k` 和 `reserve_pool` | {len(premium)} | 最先用来生成训练数据，说明见 `train/premium/PREMIUM.md` |
| `benchmark/` | 留出测试集 `benchmark_400_*.jsonl`、小子集 `benchmark_lite_100.jsonl` | {n['benchmark_400']} | 只用于最终评测，说明见 `benchmark/BENCHMARK.md` |
| `benchmark/heldout_related.jsonl` | 与测试集或验证集共用来源的任务 | {n['heldout_related']} | 不训练、不评测 |

## 规矩

- `benchmark/` 和 `val/` 里的任务不能用于训练、试跑或调流水线。`pipeline.batch_run` 抽样时会按 `split_index.tsv` 跳过它们；手工挑任务试跑时从 `train/` 下的文件里挑。
- 各子集两两无重叠；共用来源的任务不会一边在测试集或验证集、一边在可训练的子集里（脚本里有断言）。
- 批量生成开始后不要再重跑划分脚本，否则任务会换子集。
- 任务里的路径：图片素材 `assets/...` 相对于 `seed_sources/prompt_pool/`，V2C 的 `reference_video` 相对于 `data/`。

逐条任务在哪个子集见 `split_index.tsv`，各子集的分布见 `SPLIT_REPORT.md`。
""", encoding="utf-8")
    print(f"All {len(splits)} strictly disjoint splits built under {OUT} (total={total_expected}, overlap=0)")
    for k, v in splits.items():
        print(f"  {k:16s}: {len(v):5d}")


if __name__ == "__main__":
    main()
