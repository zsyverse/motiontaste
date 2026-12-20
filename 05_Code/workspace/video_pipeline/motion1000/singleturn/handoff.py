"""Seal an already verified training bundle with a standalone reader and an optional ZIP."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from posttraining.files import require

from ..view1k.pack import read, rows, sha
from .reader import within_budget

HERE = Path(__file__).resolve().parent
RUNTIME = [HERE / n for n in ("reader.py", "check_release.py")] + [
    HERE.parent / "view1k" / n for n in ("encode_full.py", "qwen_check.py")
]


def emit(path, value):
    raw = value if isinstance(value, bytes) else value.encode()
    if path.exists():
        require(
            path.resolve() == path and raw == path.read_bytes(),
            "Use a fresh bundle for changes to " + str(path),
        )
        return
    with path.open("xb") as f:
        f.write(raw)


def quantiles(values):
    x = sorted(values)
    require(len(x) > 0, "Empty series")
    return {
        "n": len(x),
        "total": sum(x),
        "mean": round(sum(x) / len(x), 2),
        "min": x[0],
        **{"p" + str(p): x[(len(x) * p - 1) // 100] for p in (50, 90, 95, 99)},
        "max": x[-1],
    }


def distributions(root):
    stats = defaultdict(lambda: defaultdict(list))
    sources = defaultdict(Counter)
    phases = Counter()
    by_mode = Counter()
    caps = (512, 1024, 2048, 4096, 8192)
    compact = defaultdict(Counter)
    pairs = defaultdict(Counter)
    aligned = {
        r["task"]
        for r in rows(root / "subjects.jsonl")
        if r["same_plan"] is True and r["split"] == "train"
    }
    for stream in ("single", "agent"):
        for part, meta in read(root / stream / "verified.json").items():
            data = root / stream / (part + ".jsonl")
            require(sha(data) == meta["sha256"], "Changed data")
            for row, check in zip(rows(data), meta["checks"], strict=True):
                require(row["task"] == check["task"], "Out of order")
                key = stream + "/" + part
                keys = [key]
                if stream == "single":
                    mode = row["mode"]
                    keys.append(key + "/" + mode)
                    if part == "train":
                        sources[mode]["regenerated" if row.get("teacher") else "trajectory"] += 1
                        by_mode[mode] += 1
                for k in keys:
                    group = stats[k]
                    for n in caps:
                        if within_budget(check, max_cot=n):
                            compact[k][str(n)] += 1
                            if (
                                k in ("single/train/scene", "single/train/plan")
                                and row["source"] in aligned
                            ):
                                pairs[str(n)][row["source"]] += 1
                    for f in ("length", "targets", "cot", "vision_tokens", "supervised"):
                        group[f].append(check[f])
                    for a, b, c in check["spans"]:
                        group["supervised_turn_cot"].append(b - a)
                        group["supervised_turn_tokens"].append(c - a)
                if stream == "agent" and part == "train":
                    for t in row["turns"]:
                        if not t["ignore"]:
                            phases[t["stage"]] += 1
    return {
        "single_train_source": sources,
        "single_train": by_mode,
        "rows_by_max_cot": compact,
        "paired_train_by_max_cot": {
            n: sum(count == 2 for count in accum.values()) for n, accum in pairs.items()
        },
        "agent_train_supervised_stages": phases,
        "streams": {k: {f: quantiles(x) for f, x in fields.items()} for k, fields in stats.items()},
    }


def guide(s, proof, stats, interim):
    a = s["agent"]["train"]
    b = s["single"]["train"]
    repair = s["agent"]["repair"]
    t = s["split"]["train"]
    val = s["split"]["validation"]
    types = b["modes"]
    licence = t["licence_class"]
    data = stats["streams"]
    table = []
    for key in (
        "single/train/plan",
        "single/train/scene",
        "single/train/direct",
        "single/train",
        "agent/train",
        "agent/repair",
        "single/validation",
        "agent/validation",
    ):
        x = data[key]
        co = x["supervised_turn_cot"]
        table.append(
            f"| {key} | {x['length']['n']:,} | {x['length']['max']:,} | {x['targets']['total']:,} | {co['total']:,} | {co['p50']:,} / {co['p95']:,} |"
        )
    subtitle = (
        "阶段快照。扩充版发布后请只选其中一版，合并会重复训练。"
        if interim
        else "完整交付版。已包含早期快照中的同源数据，请勿与阶段快照叠加。"
    )
    require(
        proof["checks"]["agent/train"]["rows"] == a["rows"] == t["subjects"], "Mismatched train size"
    )
    return f"""# MotionTaste · Qwen3.5-9B 训练数据

{subtitle}

**{a["rows"]:,} 条完整训练轨迹，{b["rows"]:,} 条单轮训练样本，另留 {val["subjects"]} 条完整验证轨迹。**
教师为 DeepSeek，目标模型为 Qwen3.5-9B。每个参与损失计算的回答都保留教师返回的推理段和工具调用。全量数据用同一版 Qwen 处理器逐行核过，最长训练轨迹 {proof["checks"]["agent/train"]["peak"]:,} 个 token，上下文上限 49,152，没有截断。

## 先选训练任务

- `single/train.jsonl` 覆盖 {b["videos"]:,} 个视频需求。`plan` 共 {types["plan"]:,} 条，读需求写 `video_plan.json`。`scene` 共 {types["scene"]:,} 条，读需求和给定计划写两个 TSX 文件。`direct` 共 {types["direct"]:,} 条，一次写齐计划和两个 TSX 文件。单轮只含一次完整的 `write`，没有后续工具反馈。三种模式可分别取样。
- `agent/train.jsonl` 每条对应一段完整视频，保留上下文、工具反馈和观察图。训练集有 {a["turns"]:,} 个助手回合，其中 {a["supervised"]:,} 个参与损失。失败、缺推理等回合作为上下文保留，具体见 `turns[].ignore`。图像按 `images` 的出现顺序从 `agent/images` 读取。
- `agent/repair.jsonl` 从上面 {repair["rows"]:,} 条训练轨迹提取前缀，只有观察到错误后成功修复的 {repair["supervised"]:,} 个教师动作计入损失。它与主训练集重叠，勿直接拼接计数。针对学生自身错误的训练仍需收集学生失败样本。
- `single/validation.jsonl` 固定 {s["single"]["validation"]["rows"]} 道单轮题，来自 {s["single"]["validation"]["videos"]} 个视频需求，只覆盖计划和给定计划写代码。`agent/validation.jsonl` 固定原始编号 501–550。按视频和来源隔离，验证集保持英文，不能据此推断中文泛化。单轮、完整轨迹、纠错三者共享训练题源，不能把行数相加当作视频数量。
- `subjects.jsonl` 可按 `task` 追溯编号、来源、语种、画布、文件摘要和各单轮答案。单轮有一部分直接来自原始教师回答，其余由 DeepSeek 单独补写。`same_plan=true` 的 {t["matched_plans"]:,} 对使用完全一致的计划。另有 {t["independent_plans"]:,} 对计划不同，不能串联。`null` 表示缺一侧。训练集中 {t["missing_plan"]:,} 条没有独立计划样本，{t["missing_scene"]:,} 条没有独立场景样本。
- 训练来源标记为 open 的有 {licence.get("open", 0):,} 条，nc 有 {licence.get("nc", 0):,} 条，gpl 有 {licence.get("gpl", 0):,} 条。这些是来源分类。按用途核对原始许可，可选 `--licence open`。默认包含全部类别。

## 标签和长度

以下是 Qwen 的 token 数。推理计入监督总数。最后一列按参与损失的助手回合统计。`single/train` 已包含上面的三种模式。

| 分组 | 行数 | 最长输入含答案 | 监督总量 | 其中推理 | 每回合推理 P50 / P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(table)}

如果想优先训练短推理，可加 `--max-cot 2048`。这会保留 {stats["rows_by_max_cot"]["single/train"]["2048"]:,} 条单轮样本，或 {stats["rows_by_max_cot"]["agent/train"]["2048"]:,} 条完整训练轨迹。对轨迹中的每个受监督回合分别检查，有一轮超限就跳过整条，保留下来的推理和代码都是原文。阈值可调，默认不筛。训练时可按显存另设 `--max-context`。评测请保留固定验证集。

`--paired` 只在单轮中选计划完全一致的两阶段样本。和 `--max-cot 2048` 同用时，两边都符合预算的有 {stats["paired_train_by_max_cot"]["2048"]:,} 对。加 `--mode scene` 可以只取每对中的代码侧。

## 本地读取

在本目录运行。只看数量和筛选结果只需 Python 3.10+。要转张量或核验处理器，请设置本地模型目录。核验环境使用 torch 2.11、torchvision 0.26、transformers 5.22.2、tokenizers 0.23.3 和 Pillow 12.1.1。模型权重不随数据分发。

```sh
# macOS，Linux 可用 sha256sum -c SHA256SUMS
shasum -a 256 -c SHA256SUMS > /dev/null
python3 -B runtime/reader.py . single --mode scene
python3 -B runtime/reader.py . single --paired --max-cot 2048
python3 -B runtime/reader.py . agent --split repair --licence open
export QWEN_BASE=/data/models/Qwen3.5-9B
python3 -B runtime/reader.py . agent --tensor
python3 -B runtime/check_release.py .
```

`--tensor` 实际构造首、中、尾三条的张量。若推理阶段限制每次输出 12,288 个 token，可选 `--max-response 12288` 过滤超长样本。单轮训练里有 {b["over_12288"]} 条超过这个输出预算，均符合训练上下文限制。

```python
# 从本目录运行，先设置 QWEN_BASE
import sys
sys.path.insert(0, "runtime")
from reader import MotionSFT

data = MotionSFT(".", "single", modes={{"scene"}})
# 后续可选 MotionSFT(".", "agent") 或 MotionSFT(".", "agent", "repair")
batch = data[0]
print(len(data), batch["input_ids"].shape, int((batch["labels"] != -100).sum()))
```

每次返回 batch size 为 1 的完整输入。配合 PyTorch DataLoader 时用 `batch_size=None`。`text` 已含 Qwen 聊天模板，不能再套模板。`verified.json` 和分目录回执记录输入摘要、实际长度和监督区间。每个 `[a,b,c]` 在 `[a,b)` 监督推理，在 `[b,c)` 监督余下的回答和结束标记，其他位置的标签为 -100。由因果语言模型内部移位。

## 质量和范围

完整训练轨迹对应的成片合计 {t["frames"]:,} 帧。训练包仅附训练输入、标签索引和观察图，不含全部 MP4。渲染、解码和标签校验能检查技术完整性，文字可读性、动画语义与美观度仅抽检。单独生成的计划只做计划层检查。未通过筛选的候选不参与训练。

`summary.json` 记录切分、批次和筛除统计。`excluded.jsonl` 列出已入候选快照但装包时被排除的任务。`statistics.json` 提供分位数和来源分布。`SHA256SUMS` 覆盖训练包内容（校验表自身除外）。训练样本含生成代码，读取器不执行其中的代码。如需渲染，请使用项目提供的隔离环境。
"""


def seal(root, interim=False, archive=None):
    proof = read(root / "verified.json")
    summary = read(root / "summary.json")
    require(proof["summary"] == sha(root / "summary.json"), "Summary changed since verification")
    names = {"summary.json", "verified.json"}
    for k, v in {**summary["files"], **proof["files"]}.items():
        require(sha(root / k) == v and (root / k).resolve().is_relative_to(root), "Changed " + k)
        names.add(k)
    for k, v in proof["checks"].items():
        names.add(k + ".jsonl")
        require(sha(root / (k + ".jsonl")) == v["sha256"], "Changed " + k)
    meta = read(root / "agent/manifest.json")
    names.add("agent/original_checks.json")
    require(sha(root / "agent/original_checks.json") == meta["original_checks"], "Old labels changed")
    for name, v in meta["images"].items():
        require(Path(name).name == name and sha(root / "agent/images" / name) == v, "Changed image")
        names.add("agent/images/" + name)
    stats = distributions(root)
    (root / "runtime").mkdir(exist_ok=True)
    for p in RUNTIME:
        emit(root / "runtime" / p.name, p.read_bytes())
        names.add("runtime/" + p.name)
    require(sha(root / "runtime/encode_full.py") == proof["encode_full"], "Encoder mismatch")
    emit(root / "statistics.json", json.dumps(stats, sort_keys=True, indent=2) + "\n")
    emit(root / "README.md", guide(summary, proof, stats, interim))
    names.update({"README.md", "statistics.json"})
    for name in names:
        require((root / name).resolve() == root / name, "Unexpected linked file")
    paths = sorted(names)
    emit(root / "SHA256SUMS", "".join(f"{sha(root / k)}  {k}\n" for k in paths))
    print(len(paths), "verified entries", sha(root / "SHA256SUMS"), flush=True)
    if archive is None:
        return
    require(not archive.exists(), "Choose a fresh ZIP path")
    tmp = archive.with_suffix(".partial")
    with ZipFile(tmp, "x", compresslevel=5) as z:
        for k in ["SHA256SUMS", *paths]:
            z.write(
                root / k,
                "release/" + k,
                compress_type=ZIP_STORED if k.endswith(".jpg") else ZIP_DEFLATED,
            )
    with ZipFile(tmp) as z:
        require(
            len(z.namelist()) == len(paths) + 1 and z.testzip() is None, "Archive verification failed"
        )
    tmp.rename(archive)
    h = hashlib.sha256()
    with archive.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    emit(archive.with_suffix(".zip.sha256"), f"{h.hexdigest()}  {archive.name}\n")
    print(archive, archive.stat().st_size, h.hexdigest(), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--interim", action="store_true")
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    seal(args.root.resolve(), args.interim, args.zip)
