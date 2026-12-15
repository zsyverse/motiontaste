# 05_Code — 科研代码

本项目采用 **`ms-swift`（多模态多轮 SFT）+ `verl`（Harness 内多轮 Agentic GRPO）** 训练 **Qwen3.5-9B**，并使用 [`uv`](https://docs.astral.sh/uv/) 管理环境。

## 目录结构

```text
05_Code/
├── configs/
│   ├── sft/
│   │   ├── qwen35_9b_lora.yaml   # ms-swift 多模态多轮 LoRA SFT 配置
│   │   └── qwen35_9b_full.yaml   # ms-swift 全参 SFT 配置（ZeRO-3 + 序列并行）
│   └── rl/
│       └── qwen35_9b_grpo.yaml   # verl 多轮 Agentic GRPO 配置
├── scripts/
│   ├── sync_from_workspace.sh    # 从原电脑的 ~/data 同步 workspace/、论文和周报
│   ├── run_v2_tasks.py           # 对一个任务文件逐条运行分阶段流水线
│   ├── train_sft.sh              # ms-swift SFT 启动脚本
│   └── train_grpo.sh             # verl GRPO 启动脚本
├── src/motiontaste/
│   ├── __init__.py
│   └── rewards.py                # 混合奖励函数：未过门 0，过门 0.5 + 0.25*T + 0.25*A
├── tests/
│   ├── test_smoke.py
│   └── test_rewards.py
└── pyproject.toml
```

## `workspace/`：流水线、造数据、评测和数据集

目录结构与原电脑的 `~/data` 一致，脚本之间按相对位置互相找。只放现在还在用的部分。

| 路径 | 内容 |
| --- | --- |
| `workspace/video_pipeline/pipeline/` | 分阶段推理流水线 `run_v2.py`，提示词和校验在 `contract.py` |
| `workspace/video_pipeline/harness/` | 智能体执行框架（6 个工具），`python3 -m harness.run` |
| `workspace/video_pipeline/renderer/` | Remotion 渲染脚本和模板；依赖版本锁定在 `package.json` |
| `workspace/work/pipeline/` | 教师模型造数据（`make_contract_batch.py` 等）、任务审稿与修改脚本、已跑批次的任务列表 |
| `workspace/server_bundle_all_20261211/` | 在服务器上跑批的脚本和说明 |
| `workspace/eval/` | 评测标准 `EVALUATION.md` 和评分脚本 `run_eval.py` |
| `workspace/dataset/` | 测试集、验证集、训练任务和各自的说明 |
| `workspace/seed_sources/prompt_pool/` | 划分脚本、冻结的划分表、任务规范，以及测试集和验证集用到的图片 |
| `workspace/work/refs/` | 测试集和验证集用到的参考视频 |
| `workspace/sft_data_20261212/` | 训练样本的格式说明和整理脚本 `prepare_sft.py` |

没有放进来的旧代码（仍在原电脑的 `~/data` 里）：

- 旧的逐镜头流程：`pipeline/run_v1.py`、`shot_coder.py`、`preview.py`、`storyboard.py`、`batch_run.py`、`export_samples.py`。`video_pipeline/README.md` 里“v1”一节和 `ARCHITECTURE.md` 讲的是这套旧流程，留作背景。
- 写任务池时用的脚本和过程记录（抓取、写任务、合并、改动日志）。任务池已冻结，这些不再运行。
- 对比页和样片页的生成脚本、被 `harness/` 取代的 `harness_agent.py`。

## 本地开发（Mac / CPU）

```bash
cd 05_Code
uv sync
uv run pytest
uv run ruff check .
```

## GPU 集群训练流程

> 建议在 GPU 集群上为 `sft` 和 `rl` 分别建立独立虚拟环境（`ms-swift` 与 `verl/vllm` 的依赖版本要求不同）。

### 阶段 1：整理样本与 `ms-swift` SFT

```bash
# 1. 安装 SFT 环境
uv sync --extra sft

# 2. 下载样本并整理成两份训练文件（流水线模型、智能体模型各一份）
hf download zhoushengyao/motiontaste-sft-20261212 --repo-type dataset --local-dir data/raw
python3 workspace/sft_data_20261212/prepare_sft.py data/sft_pipeline4 data/raw/*.by_video.jsonl --val-ratio 0.05 --types plan,shared,segment,revise
python3 workspace/sft_data_20261212/prepare_sft.py data/sft_agent data/raw/*.by_video.jsonl --val-ratio 0.05 --types agent

# 3. 启动 SFT（单机 8 卡示例；全量微调换成 qwen35_9b_full.yaml）
#    流水线模型和智能体模型分开训，下面是流水线模型；智能体模型把 sft_pipeline4 换成 sft_agent
NPROC_PER_NODE=8 bash scripts/train_sft.sh configs/sft/qwen35_9b_lora.yaml \
  --dataset data/sft_pipeline4/train.jsonl --val_dataset data/sft_pipeline4/val.jsonl

# 4. 如使用 LoRA，合并权重供 verl RL 使用
swift export \
  --adapters outputs/sft_qwen35_9b_lora/checkpoint-final \
  --merge_lora true \
  --output_dir outputs/sft_qwen35_9b_merged
```

训练配置还没有实际跑过，开训前要核对的事项见仓库根目录的 [`TRAINING.md`](../TRAINING.md)。

### 阶段 2：`verl` Agentic GRPO

```bash
# 1. 在独立环境中安装 RL 依赖（或使用 verl 官方 Docker 镜像）
uv sync --extra rl

# 2. 以 SFT 权重为起点启动 GRPO
MODEL_PATH=outputs/sft_qwen35_9b_merged \
N_GPUS=8 \
bash scripts/train_grpo.sh configs/rl/qwen35_9b_grpo.yaml
```
