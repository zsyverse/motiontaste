> 归档于 2026-12-19。以下是重构前的历史说明，保留原路径与实验背景。当前入口见同目录的 [DATA_INVENTORY.md](DATA_INVENTORY.md)。

# 数据清单（2026-12-12）

每样数据放在哪、由什么生成、丢了怎么恢复。改动数据前先看这里。

## 1. 任务（提示词）

| 内容 | 位置 | 说明 |
|---|---|---|
| 任务池 | `seed_sources/prompt_pool/pool.jsonl`（24,623 条）、`v2c_tasks.jsonl`（781 条） | 源头，不手改 |
| 修改记录 | `seed_sources/prompt_pool/pool_revisions.jsonl`（1,129 条） | 2026-12-11、12 审稿后按原编号修改的任务；`pool.jsonl` 不变，重建数据集时自动套用 |
| 审稿结论 | `seed_sources/prompt_pool/iterations/`、`audit/`；本轮在 `audit/unreviewed_review/`、`audit/bench_review/` | 每条任务取最新一份 |
| V2C 画幅对照表 | `seed_sources/prompt_pool/v2c_canvas.tsv`（781 条，其中 255 条不是 16:9） | 2026-12-12 由 `work/pipeline/make_v2c_canvas.py` 按参考视频的实际宽高比生成；`v2c_tasks.jsonl` 里画幅一律写的 1920×1080，重建数据集时用本表改正 |
| 划分冻结表 | `seed_sources/prompt_pool/split_frozen_20261211.tsv` | 25,404 条任务各属哪个子集；重建脚本发现任何一条换了子集就报错停下 |
| 整理好的数据集 | `dataset/` | 由 `seed_sources/prompt_pool/build_training_splits.py` 生成，说明见 `dataset/README.md` |

`dataset/` 里：

- `train/`：`sft_8k`（8,000）、`planner_rl_2k`（2,000）、`coder_rl_2k`（2,000）、`reserve_pool`（12,395）、`premium/`（精选 10,000 条，取自 sft_8k 和 reserve_pool）
- `val/`：验证集 500 条
- `benchmark/`：测试集 400 条（lite 100 条）、同源隔离的 109 条、`not_accepted.txt`（1 条没过审稿的测试任务：`pp-v2-0047rf`，六轮修改后引用的数据定义仍无法核实）

**恢复**：`dataset/` 丢了，在 `data/` 下跑 `python3 -I seed_sources/prompt_pool/build_training_splits.py` 即可重建，只依赖上表前五行。

## 2. 评测

| 内容 | 位置 |
|---|---|
| 评测标准（协议 1.1） | `eval/EVALUATION.md` |
| 评分脚本 | `eval/run_eval.py` |

## 3. 生成的训练样本（教师轨迹）

每条任务一个工作区 `video_pipeline/<批次>/<task_id>/`：

- `TASK.md`：生成时实际用的提示词（样本以它为准）
- `video_plan.json`、`src/Shared.tsx`、`src/Segment_N.tsx`：规划和代码
- `trace/session.jsonl`：Codex 原始会话；`trace/agent.json`：简单工具格式的智能体轨迹；`trace/snaps/`：每步快照；`trace/revise_samples.jsonl`：看帧修改样本
- `out/final.mp4`、`out/quality_gate.json`：成片和验收结论

| 批次 | 状态（2026-12-12 凌晨） |
|---|---|
| `batch_codex_astra_sft2k_20261211` | 另一个会话在跑，333 个工作区，50 条已完成 |
| `batch_codex_astra_20261211` | 3 条，已完成 |
| 更早的 `batch_*` | 试跑和对比用的旧数据（教师为 sol），不进训练集 |

- 后续要跑的任务：`work/pipeline/tasks_sft_queue.jsonl`（11,372 条，`make_sft_queue.py` 生成，每起一批后重跑）。
- **这部分没有备份**：工作区只在本机这一份，`~/.codex/sessions` 里的原始会话会被清理，以工作区里的 `trace/` 为准。

## 4. 脚本

- 造数据、审稿、修改、回写：`work/pipeline/`（说明见其中的 `README.md`；任务说明和日志在 `agyq/`）
- 本轮新增：`make_review_unreviewed.py`、`make_revise_unreviewed.py`、`make_bench_review.py`、`collect_revisions.py`、`make_sft_queue.py`、`review_unreviewed.sh`、`revise_unreviewed.sh`、`bench_revise.sh`

## 5. 备份

| 文件 | 内容 |
|---|---|
| `backups/dataset_snapshot_20261212.tar.gz`（91 MB，校验值在同名 `.sha256`） | 第 1、2、4 节的全部内容：任务池、修改记录、冻结表、本轮审稿和修改稿、`dataset/`、`eval/`、脚本 |
| `backups/benchfix_20261212.tar.gz`（校验值在同名 `.sha256`） | 2026-12-12 测试集修订后的 `dataset/`、`eval/`、修改记录、V2C 画幅对照表、冻结表、`audit/bench_review/` 和相关脚本 |
| `backups/pre_benchfix_20261212/` | 这次修订前的测试集、修改记录和两个脚本 |
| `seed_sources/prompt_pool/.cache/backup_20261210_*` | 划分脚本改动前的版本和被替换掉的旧划分 |

快照不含：图片素材（`seed_sources/prompt_pool/assets/`，396 MB）、V2C 参考视频（`work/refs/`）、更早的审稿记录（`iterations/`，610 MB）、生成批次的工作区。

**快照和原件在同一块硬盘上**，只能防误删误改，防不了硬盘损坏。

## 6. 不能做的事

- 测试集、验证集和 `heldout_related` 的任务不能用于训练、试跑或调流水线。
- 不要手改 `dataset/` 和 `pool.jsonl`；要改任务内容，走修改 → 复审 → `collect_revisions.py`。
- 不要删 `split_frozen_20261211.tsv`。
