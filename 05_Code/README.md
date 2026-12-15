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
│   ├── prepare_sft_data.py       # Harness 轨迹 -> ms-swift 多模态 JSONL（含 c_bad 轮次 loss mask）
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

## `workspace/`：流水线、造数据与评测

`workspace/` 是本机数据工作区（`~/data`）里代码和说明的副本，目录结构与工作区一致，脚本之间按相对位置互相找：

| 路径 | 内容 |
| --- | --- |
| `workspace/video_pipeline/` | 视频生成流水线（`pipeline/`）、智能体执行框架（`harness/`）、Remotion 渲染（`renderer/`） |
| `workspace/work/pipeline/` | 教师模型造数据、审稿、修改、导出样本的脚本 |
| `workspace/eval/` | 评测标准 `EVALUATION.md` 和评分脚本 `run_eval.py` |
| `workspace/seed_sources/` | 素材来源、任务池的生成与检查脚本、划分脚本 `prompt_pool/build_training_splits.py` 和冻结的划分表 |
| `workspace/dataset/` | 数据集各子集的说明（任务本体不进 git） |
| `workspace/sft_data_20261212/` | 训练样本的格式说明和整理脚本 `prepare_sft.py`（样本在 Hugging Face：`zhoushengyao/motiontaste-sft-20261212`） |
| `workspace/server_bundle_all_20261211/` | 在服务器上跑批的脚本 |

不要直接改 `workspace/` 里的文件：在工作区改完后运行 `bash 05_Code/scripts/sync_from_workspace.sh` 重新同步（脚本不带数据、产物、`node_modules` 和 `.env`）。

## 本地开发（Mac / CPU）

```bash
cd 05_Code
uv sync
uv run pytest
uv run ruff check .
```

## GPU 集群训练流程

> 建议在 GPU 集群上为 `sft` 和 `rl` 分别建立独立虚拟环境（`ms-swift` 与 `verl/vllm` 的依赖版本要求不同）。

### 阶段 1：数据转换与 `ms-swift` SFT

```bash
# 1. 安装 SFT 环境
uv sync --extra sft

# 2. 将 Harness 轨迹转换为 ms-swift 多模态 JSONL（自动对 c_bad 轮次设 loss: false）
uv run python scripts/prepare_sft_data.py \
  --input data/raw_trajectories.jsonl \
  --output data/sft_train.jsonl

# 3. 启动 LoRA SFT（单机 8 卡示例）
NPROC_PER_NODE=8 bash scripts/train_sft.sh configs/sft/qwen35_9b_lora.yaml

# 4. 如使用 LoRA，合并权重供 verl RL 使用
swift export \
  --adapters outputs/sft_qwen35_9b_lora/checkpoint-final \
  --merge_lora true \
  --output_dir outputs/sft_qwen35_9b_merged
```

### 阶段 2：`verl` Agentic GRPO

```bash
# 1. 在独立环境中安装 RL 依赖（或使用 verl 官方 Docker 镜像）
uv sync --extra rl

# 2. 以 SFT 权重为起点启动 GRPO
MODEL_PATH=outputs/sft_qwen35_9b_merged \
N_GPUS=8 \
bash scripts/train_grpo.sh configs/rl/qwen35_9b_grpo.yaml
```
