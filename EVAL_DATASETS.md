# 评测数据集

[四阶段全量训练](TRAINING.md) · [开发集验证命令](06_Experiments/SERVER_TASKS.md#eval)

## 当前训练如何使用留出数据

- 前两阶段的冻结包合计 50 道独立开发题。Single 有 36 道、52 行，Agent 有 50 道、50 条完整轨迹，前者题号包含在后者中。每个阶段都对这 50 道英文短视频题做同预算闭环比较。训练集不使用这些题的历史或修复。
- 下表的 500 道全局验证题另有用途。测试集 400 题中的 220 道短片和 112 道长片组成 T2V 候选范围。I2V 和 V2C 单列。50 道开发题的短片执行器不适合评估长视频。
- 正式盲评前按[历史使用记录](05_Code/workspace/eval/README.md)检查已见题、同源任务和审稿未决项。报告实际使用的题号与分母，已经参与选择的题只做诊断。不得将测试或验证失败回流到纠错 SFT 和 GRPO。

评分规则以 [`05_Code/workspace/eval/EVALUATION.md`](05_Code/workspace/eval/EVALUATION.md)（协议 1.1）为准。

下面的路径都相对于 `05_Code/workspace/`。

## 1. 自建评测集（数据在仓库里）

每一行是一条**任务**：提示词、画布（宽、高、帧率、帧数）、核对项（`meta.checks`）。

| 数据集 | 文件 | 条数 | 用途 |
|---|---|---|---|
| 测试集（全量） | `dataset/benchmark/benchmark_400_all.jsonl` | 400 | 论文主结果 |
| 测试集（小子集） | `dataset/benchmark/benchmark_lite_100.jsonl` | 100 | 日常对比、消融；论文里另做 3 次重复生成 |
| 验证集 | `dataset/val/val_holdout_500_all.jsonl` | 500 | 训练中选检查点、调提示词 |
| 同源隔离任务 | `dataset/benchmark/heldout_related.jsonl` | 109 | **不训练、不评测**，只为防止泄漏而留出 |

测试集按输入方式分四个子集，各有单独的文件：

| 子集 | 文件 | 条数 | 其中在小子集里 |
|---|---|---|---|
| 短片 T2V（3–30 秒） | `dataset/benchmark/benchmark_400_short.jsonl` | 220 | 55 |
| 长片 T2V（31–300 秒） | `dataset/benchmark/benchmark_400_long.jsonl` | 112 | 24 |
| 带图片素材 I2V | `dataset/benchmark/benchmark_400_i2v.jsonl` | 28 | 9 |
| 参考视频 / 关键帧重建 V2C | `dataset/benchmark/benchmark_400_v2c.jsonl` | 40 | 12 |

- **验证集**另有两个文件：`val_holdout_500_t2v_i2v.jsonl`、`val_holdout_500_v2c.jsonl`，是同 500 条按输入方式分开。
- **素材**　I2V 的图片在 `seed_sources/prompt_pool/assets/`，V2C 的参考视频在 `work/refs/`，路径与任务里写的一致。仓库里只放了测试集和验证集用到的这部分（约 140 MB）。
- **没过审的任务**：`dataset/benchmark/not_accepted.txt` 列出 1 条（`pp-v2-0047rf`）。主结果包含它；要去掉就给评测命令加 `--exclude`。
- **逐条属性**：`dataset/benchmark/benchmark_index.tsv`；每条任务属于哪个子集见 `dataset/split_index.tsv`。
- 组成、选取方式和与训练集的隔离方式见 `dataset/benchmark/BENCHMARK.md`。

## 2. 怎么评

以下示例使用短片 T2V 子集，定稿前替换为完成历史使用排查的冻结清单。把同一份清单交给 `prepare` 和 `score`。长片另设任务路径和输出目录。准备、生成、评分三个环节分别运行。

```bash
cd "$REPO/05_Code/workspace"
export TASKS=dataset/benchmark/benchmark_400_short.jsonl
export EVAL_OUT="$MT_RUN/eval-short-S4"
python3 eval/run_eval.py prepare --tasks "$TASKS" --out "$EVAL_OUT/inputs"
```

被测模型只读取 `inputs` 中允许看到的内容。将每题成片存至 `$EVAL_OUT/videos/<task_id>.mp4`。没有产出的题保留在分母中。之后先做免费的技术检查。

```bash
python3 eval/run_eval.py score --tasks "$TASKS" --videos "$EVAL_OUT/videos" \
  --out "$EVAL_OUT/validity" --no-judge
```

下方命令会发送评测请求。明确指定已授权且与训练奖励不同的评委，输出写到新目录，避免沿用无评委模式的缓存。

```bash
python3 eval/run_eval.py score --tasks "$TASKS" --videos "$EVAL_OUT/videos" \
  --out "$EVAL_OUT/judged" --judge "${EVAL_JUDGE:?set an independent evaluation judge}"
```

| 指标 | 含义 | 适用 |
|---|---|---|
| 成片率 | 成片能解码、尺寸和时长对、不空白、不静止的任务占比 | 全部 |
| 核对项成立比例（主指标） | 成立的核对项数 ÷ 核对项总数 | T2V、I2V |
| 任务通过率 | 核对项全部成立的任务占比 | T2V、I2V |
| 质量分（1–5） | 按要求、排版、设计、动效、连贯五个维度的平均 | T2V、I2V |
| SSIM、评委相似度 | 成片与参考视频有多像 | V2C |
| 成对胜率 | 两个系统直接比较 | T2V、I2V |

所有指标以全部任务为分母，成片失败记零分。成对比较、重复生成、评委一致率的命令见 `eval/EVALUATION.md` 第 1 节。

评委默认是 `codex-gpt-6.2-sol`，需要本机装好并登录 Codex CLI；`--judge` 可以换成别的模型。`prepare` 和 `--no-judge` 不需要评委。

## 3. 外部评测集（数据不在仓库里）

以下是可供单独评估的历史候选。它们不属于当前四阶段的训练或验收输入。

| 评测集 | 规模 | 特点 |
|---|---|---|
| Code2Video-Compass | 2,104 条 | 网页技术栈（HTML、SVG、Canvas），T2V / I2V / V2V，规则加评委打分 |
| VibeVideoBench | 239 条 | 目标时长中位数约 2 分钟，带音频 |
| HeyGen Code2Video | — | 3.6–7.5 秒无声单片段，成对比较 |
| Animation2Code | 1,069 条 | 带真值代码的网页动画，视频到代码重建 |
| MotionGraphicsBench | 100 条 | 每条带验证程序 |

要跑哪几个、用它们各自的评分方式还是本项目的协议，还没有定。

## 4. 现状

- 本轮全参数训练尚未产出协议 1.1 下的正式成绩。
- 评委可靠性的两项检查（换一个家族的评委、人工标注对照）还没做，见 `eval/EVALUATION.md` 第 8 节。
- 流水线对 I2V 和 V2C 的支持情况见 `eval/EVALUATION.md` 第 10 节；不支持的子集不能跳过后只报其余任务的总分。

## 5. 使用纪律

- 测试集和同源隔离任务不能用于训练、试跑或调流水线。验证集不得用于更新参数。
- 调提示词、选检查点用验证集，不用测试集。
- 测试集的成片和评委回答不回流到训练数据。
