# 训练什么

更新：2026-12-14。本文件写明要训练的模型、用什么数据、分几步、哪些已经定了、哪些还没定。

## 1. 目标

让开源小模型 **Qwen3.5-9B** 根据提示词写出 Remotion（TSX）代码，渲染成动态图形视频，时长从几秒到几分钟。

- 推理时只用开源小模型；闭源模型只当教师，用来生成训练数据。
- 模型承担两个角色：规划（把提示词展开成 `video_plan.json`）和写代码（`Shared.tsx`、各段 `Segment_N.tsx`、看帧修改）。
- 两种推理方式各训一份权重（2026-12-14 定）：**流水线模型**用前四类样本，**智能体模型**只用智能体轨迹，样本不混在一起。
- **未定**：流水线模型内部，规划和写代码用同一份权重还是两份。

## 2. 第一步：监督微调（SFT）

### 数据

| 项 | 内容 |
|---|---|
| 位置 | Hugging Face 私有数据集 `zhoushengyao/motiontaste-sft-20261212` |
| 规模 | 1,377 条视频、8,188 个样本，全部通过验收 |
| 教师 | Codex，模型 gpt-6.3-astra |
| 任务来源 | 只来自训练子集，不含测试集和验证集的任务 |
| 格式 | OpenAI 对话格式，Qwen3.5 的对话模板可直接用；图片以 data URI 内嵌 |

五类样本，分给两份权重：

| 类型 | 样本数 | 学什么 | 训哪份权重 |
|---|---|---|---|
| `plan` | 1,377 | 提示词 → 整条视频的规划 | 流水线模型（推理用 `pipeline/run_v2.py`） |
| `shared` | 1,377 | 规划 → 共用组件 `Shared.tsx` | 同上 |
| `segment` | 2,484 | 规划 + 共用组件 → 一段的代码 | 同上 |
| `revise` | 2,127 | 看静帧和验收结果 → 局部修改 | 同上 |
| `agent` | 823 | 带工具调用的完整多轮轨迹 | 智能体模型（推理用 `harness/run.py`） |

格式细节见 [`05_Code/workspace/sft_data_20261212/DATA_FORMAT.md`](05_Code/workspace/sft_data_20261212/DATA_FORMAT.md)。

### 步骤

```bash
cd 05_Code
# ① 下载样本（约 2.3 GB）
hf download zhoushengyao/motiontaste-sft-20261212 --repo-type dataset --local-dir data/raw
# ② 按视频划分训练 / 验证，再打散：各输出 train.jsonl、val.jsonl、stats.json
python3 workspace/sft_data_20261212/prepare_sft.py data/sft_pipeline4 data/raw/*.by_video.jsonl \
  --val-ratio 0.05 --types plan,shared,segment,revise          # 流水线模型
python3 workspace/sft_data_20261212/prepare_sft.py data/sft_agent data/raw/*.by_video.jsonl \
  --val-ratio 0.05 --types agent                               # 智能体模型
# ③ 训练（两份分开训，都从原始权重开始；LoRA 换成 qwen35_9b_lora.yaml）
NPROC_PER_NODE=8 bash scripts/train_sft.sh configs/sft/qwen35_9b_full.yaml \
  --dataset data/sft_pipeline4/train.jsonl --val_dataset data/sft_pipeline4/val.jsonl --output_dir outputs/exp003_sft_full_pipeline4
NPROC_PER_NODE=8 bash scripts/train_sft.sh configs/sft/qwen35_9b_full.yaml \
  --dataset data/sft_agent/train.jsonl --val_dataset data/sft_agent/val.jsonl --output_dir outputs/exp005_sft_full_agent
```

`prepare_sft.py` 切出的 5% 只用来看训练损失；选检查点用验证集 500 条跑评测（见第 4 节）。

### 状态

- 训练配置（`configs/sft/`）和启动脚本是 2026-12-09 搭的骨架，**还没有跑过**。
- **未核实**：ms-swift 能否直接读内嵌 data URI 的图片；不能的话要先把图片落盘再改写样本。
- **上下文长度**：`agent` 样本约 2–4 万 token，另带几十张图。LoRA 配置的 `max_length` 是 16,384，全量配置是 32,768，超长样本会被丢弃，开训前要按 `stats.json` 核对。
- **未定**：全量微调还是 LoRA（两份配置都在）。

## 3. 第二步：强化学习（RL）

还没开始，只有骨架。

| 项 | 内容 |
|---|---|
| 任务 | `05_Code/workspace/dataset/train/planner_rl_2k/`（2,000 条，偏长视频）、`coder_rl_2k/`（2,000 条，都不超过 30 秒） |
| 起点 | SFT 得到的权重 |
| 算法配置 | `configs/rl/qwen35_9b_grpo.yaml`（verl，GRPO） |
| 奖励 | `src/motiontaste/rewards.py`：没通过验收得 0 分，通过得 0.5 + 0.25 × T + 0.25 × A |

RL 配置还没有接上智能体执行框架的工具定义，训练数据文件（`data/rl_train.parquet`）也还没生成。

## 4. 训练后怎么测

1. 在验证集（500 条）上按评测协议出分，与未训练的 Qwen3.5-9B 对比。
2. 中途对比用测试集小子集（100 条），论文主结果用测试集全量（400 条）。

数据集和命令见 [`EVAL_DATASETS.md`](EVAL_DATASETS.md)。

## 5. 数据还在扩充

- 训练任务：`sft_8k`（8,000 条）和精选任务 `premium_10000`（10,000 条，最先用来造数据），都在 `05_Code/workspace/dataset/train/`。
- 已经跑过的批次的任务列表：`05_Code/workspace/work/pipeline/tasks_codex_astra_*.jsonl`。
- 剩余约 5,200 条任务因教师模型额度用完暂停，额度 2026-12-19 恢复后继续。
- 造数据的方法和服务器上的启动方式见 `05_Code/workspace/server_bundle_all_20261211/README.md`。
- 新一批样本导出后要另传 Hugging Face（目前私有空间已满，需先腾空间）。

## 6. 不能用于训练的数据

测试集、验证集和 `heldout_related.jsonl` 的任务，以及在它们上面生成的成片和评委回答。
