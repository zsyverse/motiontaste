# 服务器任务清单

更新：2026-12-14。本文件写明要在新服务器上跑的实验：每个实验用什么框架、输入是什么、命令是什么、产出放哪、做到什么算完成。按顺序做。

背景说明见根目录的 [`TRAINING.md`](../TRAINING.md) 和 [`EVAL_DATASETS.md`](../EVAL_DATASETS.md)。下面的命令没有在新服务器上跑过，第一次执行时按报错调整，并把改动记回本文件。

## 总览

两种推理方式各训一份权重，样本不混在一起（2026-12-14 定）：前四类样本训**流水线模型**，智能体轨迹单独训**智能体模型**。两份都从 Qwen3.5-9B 原始权重开始。

| 编号 | 实验 | 框架 | 输入 | 状态 |
|---|---|---|---|---|
| 准备 | 装环境、起模型服务 | vLLM、Node.js + Remotion | 本仓库、Qwen3.5-9B 权重 | 待做 |
| `exp001_base9b_val` | 未训练的 9B 在验证集上的基线 | vLLM 推理 + 本项目流水线 + 评测脚本 | 验证集 450 条 | 待做 |
| `exp002_sft_data_check` | 整理 SFT 样本并核对长度、图片格式 | `prepare_sft.py`、ms-swift | Hugging Face 上的 8,188 个样本 | 待做 |
| `exp003_sft_full_pipeline4` | 流水线模型：9B 全量微调（前四类样本） | ms-swift | exp002 的训练文件 | 待做 |
| `exp004_sft_val` | 流水线模型在验证集上评测，与 exp001 的方式 A 对比 | 同 exp001 | exp003 的检查点 | 待做 |
| `exp005_sft_full_agent` | 智能体模型：9B 全量微调（只用智能体轨迹） | ms-swift | exp002 的训练文件 | 待做，与 exp003 互不依赖 |
| `exp006_sft_agent_val` | 智能体模型在验证集上评测，与 exp001 的方式 B 对比 | 同 exp001 | exp005 的检查点 | 待做 |
| 以后 | 测试集主表、消融、强化学习 | — | — | 有前置条件没满足，见第 7 节 |

## 0. 准备

### 0.1 代码和依赖

```bash
git clone https://github.com/zsyverse/motiontaste.git && cd motiontaste
cd 05_Code/workspace/video_pipeline && npm install            # 渲染依赖，版本锁定在 package.json
node -e "import('@remotion/renderer').then(r => r.ensureBrowser())"   # 无头浏览器
python3 -m pip install pillow requests
```

- 需要 Node.js（原电脑用的是 v26.8.1）、Python ≥ 3.10、ffmpeg 和 ffprobe（评测脚本用）。
- Linux 上无头浏览器要系统库（libnss3、libatk、libgbm 等，见 Remotion 文档 “Linux dependencies”）。
- 服务器连不上 `remotion.media` 时，把别处下载好的 chrome-headless-shell 放到 `video_pipeline/node_modules/.remotion/chrome-headless-shell/` 后重跑第二条命令。

### 0.2 模型服务

框架：**vLLM**，OpenAI 兼容接口。

```bash
vllm serve <Qwen3.5-9B 权重路径> --served-model-name qwen3.5-9b \
  --host 127.0.0.1 --port 31064 \
  --enable-auto-tool-choice --tool-call-parser hermes
export LOCAL_LLM_BASE_URLS=http://127.0.0.1:31064/v1     # 分阶段流水线读这个
export HARNESS_BASE_URL=http://127.0.0.1:31064/v1        # 智能体执行框架读这个
```

- `--enable-auto-tool-choice --tool-call-parser hermes` 是智能体执行框架要求的。
- 多张卡就每张卡起一个服务，地址用逗号隔开，两个变量都支持轮询。
- 上下文长度、显存占用等参数，沿用旧服务器上的启动脚本 `~/motiontaste/serve/serve_qwen9b_pipeline.sh`（不在本仓库里，需要从旧服务器拷过来）。

### 0.3 冒烟测试

```bash
cd 05_Code/workspace/video_pipeline
python3 -m pipeline.run_v2 --prompt "A 6-second title card that says HELLO" \
  --project-dir batch_smoke/one --width 1920 --height 1080 --duration 6 --model qwen3.5-9b
```

完成标准：`batch_smoke/one/run_summary.json` 生成，日志里走完规划、Shared、逐段、验收四步。

## 1. `exp001_base9b_val`：未训练 9B 的基线

**目的**：得到训练前的分数，后面所有微调结果都和它比。

| 项 | 内容 |
|---|---|
| 模型 | Qwen3.5-9B 原始权重 |
| 任务 | 验证集 `dataset/val/val_holdout_500_all.jsonl` 里的 T2V 442 条 + I2V 8 条；V2C 50 条不跑（两种推理方式都不接收参考视频） |
| 推理方式 A | 分阶段流水线 `pipeline/run_v2.py`（每步一次独立调用） |
| 推理方式 B | 智能体执行框架 `harness/run.py`（一段带工具的连续对话） |
| 评测 | `eval/run_eval.py`，协议 1.1 |

```bash
cd motiontaste
VAL=05_Code/workspace/dataset/val/val_holdout_500_all.jsonl

# A. 分阶段流水线：先跑 20 条看通不通，再跑全部
python3 05_Code/scripts/run_v2_tasks.py --tasks $VAL --batch-dir batch_exp001_base9b_val_v2 --limit 20
python3 05_Code/scripts/run_v2_tasks.py --tasks $VAL --batch-dir batch_exp001_base9b_val_v2 --parallel 2

# B. 智能体执行框架：先去掉 V2C 任务
cd 05_Code/workspace/video_pipeline
python3 -c "
import json
rows = [l for l in open('../dataset/val/val_holdout_500_all.jsonl') if json.loads(l)['mode'] != 'V2C']
open('val_t2v_i2v.jsonl', 'w').writelines(rows)"
python3 -m harness.run --tasks val_t2v_i2v.jsonl --batch-dir batch_exp001_base9b_val_agent --model qwen3.5-9b --parallel 2

# 评分：先做不调用评委的成片检查，再做完整评分
cd ..
python3 eval/run_eval.py score --tasks dataset/val/val_holdout_500_t2v_i2v.jsonl \
  --videos video_pipeline/batch_exp001_base9b_val_v2 --out ../../07_Results/raw/exp001_v2 --no-judge
python3 eval/run_eval.py score --tasks dataset/val/val_holdout_500_t2v_i2v.jsonl \
  --videos video_pipeline/batch_exp001_base9b_val_v2 --out ../../07_Results/raw/exp001_v2
# 方式 B 同样两条命令，--videos 和 --out 换成 agent 的目录
```

**产出**：每种推理方式一份 `report.md`、`report.json`、`per_task.tsv`。把成片率、核对项成立比例、任务通过率、质量分四个数（带置信区间）记进 `06_Experiments/exp001_base9b_val.md`。

**要先定的两件事**：

- **验收没通过的成片交不交**：`run_v2` 默认不渲染验收为 reject 的视频，这些任务会记成片失败。要交就加 `--render-rejected`。同一张表里的所有系统必须用同一种做法。
- **评委在哪跑**：默认评委 `codex-gpt-6.2-sol` 需要 Codex CLI 并登录。450 条约 400 万 token（每条约 9 千）。服务器上不方便装 Codex 的话，把成片目录拷回原电脑再评分；`--no-judge` 的成片检查可以直接在服务器上跑。

**注意**：`run_v2_tasks.py` 是 2026-12-14 新写的，只试过打印命令，没有实际跑过整批。

## 2. `exp002_sft_data_check`：整理并核对 SFT 样本

**目的**：生成训练文件，并在开训前排除两个已知风险。

```bash
cd motiontaste/05_Code
hf download zhoushengyao/motiontaste-sft-20261212 --repo-type dataset --local-dir data/raw      # 约 2.3 GB
# 前四类（规划、共用组件、段代码、修改）
python3 workspace/sft_data_20261212/prepare_sft.py data/sft_pipeline4 data/raw/*.by_video.jsonl \
  --val-ratio 0.05 --types plan,shared,segment,revise
# 智能体轨迹，单独一份
python3 workspace/sft_data_20261212/prepare_sft.py data/sft_agent data/raw/*.by_video.jsonl \
  --val-ratio 0.05 --types agent
```

要核对并记录的三件事：

1. **样本数**：两份 `stats.json` 里训练和验证两侧相加，`sft_pipeline4` 应为 plan 1,377、shared 1,377、segment 2,484、revise 2,127，`sft_agent` 应为 agent 823。
2. **长度**：用 Qwen3.5-9B 的分词器统计每类样本的 token 数（中位数、95 分位、最大值），以及超过 16,384 和 32,768 的各有多少条。格式说明里估计前四类约 0.5–2 万、智能体轨迹约 2–4 万另加几十张图。
3. **图片格式**：样本里的图片是内嵌的 data URI（`revise` 和 `agent` 两类有图）。用 ms-swift 加载 10 条 `revise` 样本试一次；读不了就先把图片存成文件，再把样本改写成 ms-swift 的 `images` 字段格式。

完成标准：上面三项的结果写进 `06_Experiments/exp002_sft_data_check.md`，`configs/sft/` 里的 `max_length` 按统计结果确认或修改。

## 3. `exp003_sft_full_pipeline4`：全量微调

**目的**：流水线模型的第一版权重。

| 项 | 内容 |
|---|---|
| 框架 | ms-swift（`swift sft`），DeepSpeed ZeRO-3 |
| 起点 | Qwen3.5-9B 原始权重 |
| 方式 | 全量微调，视觉编码器冻结 |
| 数据 | `data/sft_pipeline4/train.jsonl`（前四类，约 7,000 个样本），`val.jsonl` 只用来看损失 |
| 配置 | `configs/sft/qwen35_9b_full.yaml`：2 个 epoch、学习率 1e-5、cosine、批大小 1 × 累积 8、`max_length` 32,768、每 100 步存一次 |

```bash
cd motiontaste/05_Code
uv sync --extra sft          # 或 pip install ms-swift deepspeed peft
NPROC_PER_NODE=<显卡数> bash scripts/train_sft.sh configs/sft/qwen35_9b_full.yaml \
  --dataset data/sft_pipeline4/train.jsonl --val_dataset data/sft_pipeline4/val.jsonl \
  --output_dir outputs/exp003_sft_full_pipeline4
```

- 只用前四类样本：它们对应分阶段流水线的四步。智能体轨迹不混进来，单独在 exp005 里训。
- 配置文件默认的数据路径是 `data/sft/`，所以上面用命令行参数覆盖；配置里的超参数是 2026-12-09 写的初值，没有调过。
- 显存不够跑全量微调时，改用 `configs/sft/qwen35_9b_lora.yaml`（LoRA，rank 32），实验名相应改成 `exp003_sft_lora_pipeline4`。
- 配置里 `report_to: wandb`，服务器不能联网就改成 `tensorboard`。

**产出**：`outputs/exp003_sft_full_pipeline4/` 下的检查点和训练日志。在 `06_Experiments/exp003_sft_full_pipeline4.md` 里记下显卡数、训练时长、最终训练损失和验证损失。

## 4. `exp004_sft_val`：微调后评测

**目的**：回答“微调有没有用”。

1. 用 vLLM 起 exp003 的检查点（步骤同 0.2，权重路径换成检查点，`--served-model-name` 仍是 `qwen3.5-9b`）。
2. 用和 exp001 **完全相同**的命令跑分阶段流水线，批次目录换成 `batch_exp004_sft_val_v2`。
3. 用相同的评测命令评分，结果放 `07_Results/raw/exp004_v2`。
4. 与 exp001 做成对比较：

```bash
cd motiontaste/05_Code/workspace
python3 eval/run_eval.py pair --tasks dataset/val/val_holdout_500_t2v_i2v.jsonl \
  --a video_pipeline/batch_exp004_sft_val_v2 --b video_pipeline/batch_exp001_base9b_val_v2 \
  --out ../../07_Results/raw/exp004_vs_exp001
```

- 有多个检查点时，先各跑验证集的前 100 条（`--limit 100`）挑一个，再用挑中的跑全部 450 条。
- 流水线模型只测分阶段流水线；智能体执行框架用 exp005 的权重在 exp006 里测。

**产出**：`06_Experiments/exp004_sft_val.md`，一张表两行（exp001、exp004），四个指标加成对胜率。

## 5. `exp005_sft_full_agent`：智能体模型

**目的**：智能体执行框架用的权重。只用智能体轨迹训，与 exp003 互不依赖，显卡够的话可以同时跑。

| 项 | 内容 |
|---|---|
| 框架 | ms-swift（`swift sft`），DeepSpeed ZeRO-3 |
| 起点 | Qwen3.5-9B 原始权重（不是 exp003 的检查点） |
| 数据 | `data/sft_agent/train.jsonl`（823 条轨迹的 95%，约 780 条），带工具定义 `tools` 和多轮工具调用 |
| 配置 | `configs/sft/qwen35_9b_full.yaml`，`max_length` 按 exp002 的统计设置 |

```bash
cd motiontaste/05_Code
NPROC_PER_NODE=<显卡数> bash scripts/train_sft.sh configs/sft/qwen35_9b_full.yaml \
  --dataset data/sft_agent/train.jsonl --val_dataset data/sft_agent/val.jsonl \
  --output_dir outputs/exp005_sft_full_agent
```

开训前要先解决的三件事（都依赖 exp002 的结果）：

- **长度**：轨迹约 2–4 万 token 另加几十张图，配置里的 `max_length` 32,768 会丢掉超长的轨迹。按 exp002 的统计决定是调大上限还是接受丢弃，并记下实际用了多少条。
- **图片数**：推理时执行框架一次请求最多带 4 张图（`--max-images 4`），较早的图在请求里省略；训练样本里的图片数要和这个做法对齐，否则训练和推理看到的输入不一致。
- **样本少**：只有 823 条，2 个 epoch 的步数很少。epoch 数是初值，按验证损失调整；教师额度恢复后新增的轨迹继续并入。

**产出**：`outputs/exp005_sft_full_agent/` 下的检查点；`06_Experiments/exp005_sft_full_agent.md` 记录实际用的样本数、被长度上限丢掉的条数、训练时长和损失。

## 5b. `exp006_sft_agent_val`：智能体模型评测

1. 用 vLLM 起 exp005 的检查点，启动参数必须带 `--enable-auto-tool-choice --tool-call-parser hermes`。
2. 用和 exp001 方式 B **完全相同**的命令跑智能体执行框架，批次目录换成 `batch_exp006_sft_agent_val_agent`。
3. 评分后与 exp001 方式 B 的成片做成对比较（命令同第 4 节，目录换成这两个）。

**产出**：`06_Experiments/exp006_sft_agent_val.md`，一张表两行（exp001 方式 B、exp006）。流水线模型和智能体模型谁更好，用 exp004 和 exp006 的成片再做一次成对比较。

## 6. 记录规则

- 每个实验一份 `06_Experiments/<实验名>.md`，写日期、git commit、命令、结果表、现象。
- 批次目录名用 `batch_<实验名>_<推理方式>`；评测结果放 `07_Results/raw/<实验名>_<推理方式>/`（这个目录不进 git），汇总表放 `07_Results/`。
- 生成出的批次目录（`video_pipeline/batch_*`）不进 git。
- 换评委或换协议版本必须换结果目录，不同版本的分数不能放在同一张表里。
- 测试集、验证集的任务和成片不能回流到训练数据。

## 7. 以后的实验和各自的前置条件

| 实验 | 对应论文里的表 | 还缺什么 |
|---|---|---|
| 测试集主结果（400 条 + 小子集 3 次重复） | 主表 | 验证集上选定检查点；对比系统里的多智能体基线还没实现；直接生成基线的脚本还没写 |
| I2V、V2C 结果 | I2V / V2C 表 | 两种推理方式都还不支持 V2C |
| 流水线消融（去掉修改、去掉共用组件等） | 流水线消融表 | `run_v2` 目前只有 `--revise-rounds 0` 这一个开关，其余开关要先加 |
| 训练消融（只训规划、只训写代码、不要修改样本等） | 训练消融表 | exp003 跑通后，用 `prepare_sft.py --types` 切不同的样本组合重训 |
| 强化学习 | 训练消融表后三行 | verl 配置没接上执行框架的工具定义，训练数据文件没生成，奖励里的成对胜率没实现 |
| 评委可靠性（换评委、人工标注） | 人工评测表 | 需要另一个家族的评委模型和人工标注 |
| 继续造训练数据（剩余约 5,200 条任务） | — | 教师模型额度 2026-12-19 恢复；在旧服务器上接着跑，方法见 `05_Code/workspace/server_bundle_all_20261211/README.md` |
