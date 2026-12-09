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
