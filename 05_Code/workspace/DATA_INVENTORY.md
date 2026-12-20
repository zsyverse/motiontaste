# 数据清单与保存边界

[项目首页](README.md) · [质量审计](docs/DATA_AUDIT.md) · [全局统计](video_pipeline/motion200/posttraining/catalog.json) · [早期数据的恢复说明](DATA_INVENTORY.legacy.md)

## 先分清任务、尝试、训练行和视频

任务是一份需求及其输入。一次尝试会生成一条成功或中断的轨迹。一条轨迹可拆成多条监督行，最多交付一部成片。同一任务在新旧教师批次和不同学生模型上可有多次尝试。不能将这些计数相加当成独立题量。

### 全局题目

以 [dataset/split_index.tsv](dataset/split_index.tsv) 中的 25,404 个题号为准。核对结果截至 2026-12-19。下表的七个分区互斥。

| 分区 | 题数 | 文件位置 |
|---|---:|---|
| SFT | 8,000 | `dataset/train/sft_8k/` |
| Planner RL | 2,000 | `dataset/train/planner_rl_2k/` |
| Coder RL | 2,000 | `dataset/train/coder_rl_2k/` |
| 备用 | 12,395 | `dataset/train/reserve_pool/` |
| 验证 | 500 | `dataset/val/val_holdout_500_all.jsonl` |
| 测试 | 400 | `dataset/benchmark/benchmark_400_all.jsonl` |
| 测试相关隔离 | 109 | `dataset/benchmark/heldout_related.jsonl` |

`premium` 10,000 题、精简基准、按模态或题型切分的文件均为派生视图。99 个视图合计 81,790 个条目，包含重复引用。原始划分与用途见 [dataset/README.md](dataset/README.md) 和 [SPLIT_REPORT.md](dataset/SPLIT_REPORT.md)。

全局验证、测试和关联隔离任务不用于训练、试跑和调试。现有历史实验中已经用过的评测题按暴露记录处理，见[隔离清单](video_pipeline/motion200/posttraining/evaluation_reservations.csv)。批次内部的训练和验证来自全局 SFT 题目，和全局验证分区分开管理。

### 素材与原始来源

- 提示词源在 `seed_sources/prompt_pool/`。`pool.jsonl`、`v2c_tasks.jsonl`、`pool_revisions.jsonl` 分别记录源任务、参考视频任务和修订。保留 `split_frozen_20261211.tsv` 与原审稿记录。
- 图片来自 `seed_sources/prompt_pool/assets/`。同一装饰图可能配不同题面，审计时另按文件字节核对。V2C 参考视频按任务路径在 `work/refs/` 等目录读取。
- 修改题意要走源任务修订和复审流程。不要直接手改 `dataset/`、原始题池和冻结划分。历史数据快照与恢复背景见[旧清单](DATA_INVENTORY.legacy.md)。

### 教师与学生实验

以下路径相对 `video_pipeline/`。原始材料保留在原位置，不搬动大型目录。

| 位置 | 含义 |
|---|---|
| `motion200/tasks_200.jsonl` | 本轮及旧批次共用的教师题目 |
| `motion200/videos/<题号>/` | 短思考教师的任务、最终源码、执行轨迹、预览、视频 |
| `archive_motion200_20261218/videos/` | 旧批次教师工作区，回放精度低于新批次 |
| `motion200/retrain_v3/holdout.json` | 批内固定 20 个留出题号，优先于逐步拆分 |
| `motion200/retrain_v3/data/` | 原短思考打包行、抽样划分、图片与统计 |
| `motion200/archive_cot_trial/data/` | 旧批次独立训练包 |
| `motion200/retrain_v3/paired/` | 三个模型在四道开发题上的 12 次自主执行 |
| `motion200/retrain_v3/repair_diagnostic/` | 三个固定失败现场的隔离副本，仅供诊断 |
| `motion200/posttraining/` | 可重建的报告和页面、入口适配文件。训练行只用原文件的行号引用 |
| `motion1000/` | 老三工具试验，797 条冻结候选，16 题小试 |
| `motion1000/view1k/`、`motion1000/view1k_queue/` | 新四工具批次。2,229 个已冻结候选，10 个仅做兼容性检验。实际尝试 1,973 条正式任务，入库 1,500 条完整轨迹 |
| [本地视频库](reports/view1k_20261220/index.html) | 按视频查看预览、原始思考、动作和观察。`qwen/` 保存 20 个整段训练分片。1–500 参与 LoRA，501–550 独立验证，551–1500 保留。原分辨率交付包在 Lovelace |
| `batch_*`、`project_*`、`retrain_v2/` 等 | 早期实验、对照和历史重试。应保留原调用参数及目录关系 |

新批次的整段分片、训练清单、日志、对照数据统一保存在 [`reports/view1k_20261220/`](reports/view1k_20261220/README.md)。原始轨迹及视频存放于 Lovelace，JS2 另有已核验的全部 20 个 Qwen 分片。早期 `sft_data_*`、`server_bundle_*`、其他报告和外部参考工程继续独立保存。

## 备份与恢复

[重构前快照](backups/before_five_stage_20261219.tar.gz) 只含选定代码、文档、实验脚本与旧论文等。另有 [原件 SHA-256 索引](backups/before_five_stage_20261219.protected.json)。索引只用于发现变化，无法拿来恢复文件。备份在同一块磁盘，不提供异地容灾。凭据文件不属于交付物。

在根目录执行以下命令可检查压缩包本身，列目录不解包。

```sh
shasum -a 256 -c backups/before_five_stage_20261219.tar.gz.sha256
tar -tzf backups/before_five_stage_20261219.tar.gz | head
```

需要找回旧文件时，先解压到新的临时目录，逐项核对。不要把历史快照直接覆盖到当前目录。当前有效论文在 [paper/out](paper/out)，旧稿中的估算结果仅留作排版历史。
