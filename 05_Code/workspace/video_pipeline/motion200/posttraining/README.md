# 逐步复核指南

[打开复核页](index.html) · [数据审计](../../../docs/DATA_AUDIT.md) · [四阶段全量训练方案](../../../docs/POST_TRAINING.md) · [离线代码](../../posttraining)

## 先看哪些数据

1. **片段实现。** 选“片段警告”，检查 55 步。先看需求，再按步骤看当时的预览，最后对照成片。46 步的摘要提到必显文字过短。逐项查字是否完整、停留时间是否自然、主体有无遮挡。
2. **修改了验收条件的动作。** 选“调低阅读时长”，看同一镜头、同一文字的修改前后秒数。共 6 个训练动作，其中 2 个落在常规候选。检查是否同时改善了代码，是否通过删内容、挪镜头或降低要求换取过检。
3. **通过验收的边界案例。** 选“文字时长”，检查抽帧估计低于计划值的 63 条成片。展开视频下方说明可看具体文字和秒数。另有 5 条最终待复核视频没有进入训练和验证包。
4. **失败与修复。** 从“文字重叠”“连续两次类型错误”等案例，比较当前失败、随后动作和最终状态。确认修复真正看到诊断，保留需求并解决原问题。
5. **长思考与独立首步。** 长思考只分桶，不裁剪。检查是否反复草拟同一段代码。单轮首步要确认没有依赖第一轮之前的重试或隐藏的文件。

可标记“可用”“有问题”“再看一次”，重复点击可撤销。意见保存在当前浏览器，按原训练文件摘要区分。“导出复核意见”下载独立的 JSON 文件，包含训练摘要和 `题号@执行步号`。建议离开前导出。标注不会自动改变筛选索引或原始监督。

## 从 812 条历史训练行到候选

按表中顺序分类。题目先分训练、验证、未入选三组，再排除原打包已跳过的步骤。下表只统计历史训练文件中的 812 行，六组互斥。同一题可能跨多个处理组。

| 组 | 行数 | 判定与处置 |
|---|---:|---|
| `source` | 7 | 与批内留出共用来源标签，隔离训练侧整题 |
| `asset` | 5 | 与全局留出共用图片内容，隔离训练侧整题 |
| `context` | 78 | 当步明确失败或拒收。保留为后续输入，不作当前目标 |
| `review` | 84 | 需看画面的警告。先判断是否应恢复为正例 |
| `long` | 83 | 前述筛选后当步推理正文超过 10,000 Token，单独检查 |
| `core` | 555 | 其余阶段通过、预览通过或有效提交。仍需人工确认 |

`core` 是自动候选。包含 211 个局部通过但缺文件的决策、214 个预览通过和 130 个提交。若保留长思考，上限为 638 行。原有 560 行统计尚未隔离共用测试素材的 5 行。历史 812 行的 SHA-256 和内容未改变。

## 文件怎么用

| 文件 | 用途 |
|---|---|
| [summary.json](summary.json) · [inspection.json](inspection.json) | 汇总和完整逐步元数据，含最终文字抽帧与计划修改记录 |
| [mask.json](mask.json) · [train_mask.csv](train_mask.csv) | 原始文件指纹、从 1 开始的行号、题目、步骤、动作、词元量和处置理由 |
| [review_queue.csv](review_queue.csv) · [segment_review.csv](segment_review.csv) | 179 条复核及隔离记录，后者是其中 55 条片段警告 |
| [catalog.json](catalog.json) · [evaluation_reservations.csv](evaluation_reservations.csv) | 全局划分、素材、历史评测暴露及 9 道需要暂时保留的题 |
| [reference_media.json](reference_media.json) | 全局 V2C 参考素材解码与画幅记录，用 `references` 单独刷新 |
| [media_check.json](media_check.json) | 成片路径、视频流、帧数、摘要与解码结果 |
| [curriculum.json](curriculum.json) | 阶段是否具备条件、各视图行号和整条保留的题目 |
| [screening.json](screening.json) · [archive.json](archive.json) | 不同筛选规则的覆盖与旧批次核对 |
| [validation.json](validation.json) · [rollouts.json](rollouts.json) | 交叉验证、学生自主执行与同状态修复 |
| [audit_files.json](audit_files.json) · [study.json](study.json) | 审计和实验汇总所依赖的文件摘要及论文原图定位 |

## 只读访问

在 `video_pipeline/` 下运行以下命令，打印每个视图的行数和总监督量。读取时先校验全部摘要、划分与行号，再按原文件顺序返回原始行，不写训练包。

```sh
python3 -B - <<'PY'
from posttraining.curriculum import stage_rows

for name in ["single-turn", "agent", "teacher-repair"]:
    rows = list(stage_rows(name))
    print(name, len(rows), sum(row["target_tokens"] for row in rows))
PY
```

`single-turn` 只含 90 条原始首次调用，其中 83 条只写计划、7 条规划带代码。`agent` 提供 555 条完整上下文候选。`teacher-repair` 是其中紧接明确失败、看见诊断且随后通过预览的 24 次教师修复，供诊断用。`posttraining.selection.selected_rows(include_long=True)` 可做长思考敏感性分析。

## 更新页面

从项目根目录运行 `python3 -B video_pipeline verify`。仅修改模板时运行 `python3 -B video_pipeline review`。此目录的 `audit.py`、`build.py`、`media_check.py` 和 `selection.py` 兼容旧调用，核心逻辑在 [posttraining](../../posttraining)。网页引用本地媒体和完整原始调用，包含项目私有内容，不宜整目录公开。
