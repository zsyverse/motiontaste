# 数据集

由 `seed_sources/prompt_pool/build_training_splits.py` 从任务池（`pool.jsonl` + `v2c_tasks.jsonl`，共 25404 条）生成，不要手改；要改就改脚本后重跑。
这里的每一行都是**任务**（提示词 + 画布 + 核对项），不是训练样本；训练样本要用 video_pipeline 跑这些任务后导出。

| 目录 | 内容 | 条数 | 用途 |
|---|---|---|---|
| `train/sft_8k/` | SFT 任务 | 8000 | 批量生成训练样本的任务来源 |
| `train/planner_rl_2k/` | Planner RL 任务 | 2000 | 偏高自主度、长视频 |
| `train/coder_rl_2k/` | Coder RL 任务 | 2000 | 全部不超过 30 秒 |
| `val/` | 验证集 `val_holdout_500_*.jsonl` | 500 | 训练中选检查点、调参；不进训练 |
| `train/reserve_pool/` | 备用任务 | 12395 | 按质量分排序，某类不够时从头部补 |
| `train/premium/` | 精选任务：审稿通过且分高、11 类尽量均衡，选自 `sft_8k` 和 `reserve_pool` | 10000 | 最先用来生成训练数据，说明见 `train/premium/PREMIUM.md` |
| `benchmark/` | 留出测试集 `benchmark_400_*.jsonl`、小子集 `benchmark_lite_100.jsonl` | 400 | 只用于最终评测，说明见 `benchmark/BENCHMARK.md` |
| `benchmark/heldout_related.jsonl` | 与测试集或验证集共用来源的任务 | 109 | 不训练、不评测 |

## 规矩

- `benchmark/` 和 `val/` 里的任务不能用于训练、试跑或调流水线。`pipeline.batch_run` 抽样时会按 `split_index.tsv` 跳过它们；手工挑任务试跑时从 `train/` 下的文件里挑。
- 各子集两两无重叠；共用来源的任务不会一边在测试集或验证集、一边在可训练的子集里（脚本里有断言）。
- 批量生成开始后不要再重跑划分脚本，否则任务会换子集。
- 任务里的路径：图片素材 `assets/...` 相对于 `seed_sources/prompt_pool/`，V2C 的 `reference_video` 相对于 `data/`。

逐条任务在哪个子集见 `split_index.tsv`，各子集的分布见 `SPLIT_REPORT.md`。
