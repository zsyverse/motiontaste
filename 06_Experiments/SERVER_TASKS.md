# 服务器操作手册 · Qwen3.5-9B 四阶段全参数训练

[训练原理与数据口径](../TRAINING.md) · [已验证的范围](VERIFICATION.md) · [代码入口](../05_Code/README.md)

按顺序执行。假定单机 Linux、Bash、Python 3.12、CUDA BF16、Node.js、FFmpeg、ffprobe。多卡示例使用同一台机器分配到的 8 张卡。把卡数改为调度系统实际分配的数量。9B 权重、长序列激活、优化器、检查点和渲染工作区都需要单独规划容量。**先做预检，再试两步和最长样本，最后正式训练。**

| 要做的事 | 直接跳转 |
|---|---|
| 首次拿到仓库 | [准备环境与数据](#setup) |
| 训练前三个阶段 | [Single](#s1) → [Agent](#s2) → [采集纠错并训练](#s3) |
| 看效果与定位失败 | [固定验证题](#eval) |
| 训练第四阶段 | [GRPO 预检、试跑、正式训练与导出](#s4) |
| 作业中断或换机器 | [断点、存储和故障排查](#resume) |

<a id="setup"></a>
## 准备环境与数据

### 1. 在服务器上定义一次路径

仓库和实验目录分开。下文的 `$MT_HOME` 是服务器上独立的、可持久化的实验根目录。按部署情况改前几行。重新登录时重新设置变量，续跑沿用同一 `MT_RUN`，新实验换目录。动作和环境日志可能包含私有训练文本，使用受限目录。

```bash
git clone https://github.com/zsyverse/motiontaste.git
cd motiontaste
set -euo pipefail
umask 077
export REPO="$PWD"
export MT_HOME="$HOME/experiments/motiontaste"
export QWEN_BASE="$HOME/models/Qwen3.5-9B"
export MT_ARCHIVES="$MT_HOME/archives/sft22"
export MT_DATA="$MT_HOME/checked/sft22"
export MT_REPAIR_BANK="$MT_HOME/archives/repair1k/bank.jsonl"
export MT_RUN="$MT_HOME/runs/full-01"
export MT_PIPE="$REPO/05_Code/workspace/video_pipeline"
export NPROC_PER_NODE=8
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$MT_PIPE:$REPO/05_Code/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$MT_HOME/envs" "$MT_RUN" "$MT_HOME/tmp"
export TMPDIR="$MT_HOME/tmp"
if [ -e "$MT_RUN/code-revision.txt" ]; then
  test "$(git rev-parse HEAD)" = "$(cat "$MT_RUN/code-revision.txt")"
else
  git rev-parse HEAD > "$MT_RUN/code-revision.txt"
fi
df -h "$MT_HOME"
nvidia-smi
```

已经有压缩包时把 `MT_ARCHIVES` 指向存放它们的目录。缺少数据时，使用 Hugging Face CLI 从[公开数据集](https://huggingface.co/datasets/zhoushengyao/MotionTaste-SFT)下载固定版本，无需登录。S3 题库见[阶段 3](#s3)。基座使用项目校验过的完整 Qwen3.5-9B 本地快照，包含 `config.json`、`model.safetensors.index.json`、分片、分词器、对话模板和处理器配置。仅有权重文件无法重建监督区间。

```bash
# 仅在服务器上缺少训练包时执行
hf download "${MT_DATASET_ID:-zhoushengyao/MotionTaste-SFT}" single.zip agent.zip \
  --repo-type dataset --revision c6113354db9e7fb443756950572d48e90126ae4a \
  --local-dir "$MT_ARCHIVES"
```

### 2. 安装 SFT 与渲染环境

使用与节点驱动匹配的 PyTorch 构建。下面版本来自这次验证环境。[Python 配置](../05_Code/pyproject.toml) 分开列出 SFT 和 RL 的依赖。运行代码、数据加载和测试都在 `MT_PIPE` 下完成。

```bash
python3.12 -m venv "$MT_HOME/envs/sft"
source "$MT_HOME/envs/sft/bin/activate"
python -m pip install -U pip setuptools wheel
python -m pip install torch==2.14.0 torchvision==0.29.0
DS_BUILD_OPS=0 python -m pip install -e "$REPO/05_Code[sft]"
python -m pip check
python -m pip list --format=freeze > "$MT_RUN/sft-packages.txt"

cd "$MT_PIPE"
npm install
node -e "import('@remotion/renderer').then(r => r.ensureBrowser())"
node --version
# Linux x86_64 glibc 节点若缺 ffprobe，可复用已安装的 Remotion 工具
if ! command -v ffprobe >/dev/null && [ -x "$MT_PIPE/node_modules/@remotion/compositor-linux-x64-gnu/ffprobe" ]; then
  export PATH="$PATH:$MT_PIPE/node_modules/@remotion/compositor-linux-x64-gnu"
fi
ffmpeg -version
ffprobe -version
python -B . doctor
python -c 'import torch; print(torch.cuda.device_count(), torch.cuda.is_bf16_supported())'
python -B -m unittest tests.test_training tests.test_training_model tests.test_singleturn_release \
  tests.test_view tests.test_rl tests.test_rl_media
HARNESS_RENDER_TEST=1 python -B -m unittest tests.test_view_render tests.test_training.RenderReplayTests
```

CUDA 检查应显示已分配的卡数和 `True`。真实渲染测试执行仓库里的固定例子。提前安装 Chromium 的系统依赖和字体，确认节点能运行无头浏览器。对模型生成的程序使用隔离的渲染用户或容器，限制网络和挂载，不要把 SSH 密钥或云服务凭据交给生成代码。SFT 只读训练输入，不执行生成的代码。

### 3. 解包并检查所有训练输入

```bash
cd "$MT_PIPE"
python -m motion1000.training.data --archives "$MT_ARCHIVES" --data "$MT_DATA" --encode all
python -m motion1000.training.tasks validation --data "$MT_DATA" --out "$MT_RUN/validation"
python -m motion1000.training.tasks rl --data "$MT_DATA" --out "$MT_RUN/rl-pool"
```

- 首次解包必须指定新目录。校验 ZIP、内部清单、文本、图像、掩码和数据集交叉。`--encode all` 用实际处理器逐条核对，预期 4,100 / 52 与 4,815 / 50 行。重复检查用 `python -m motion1000.training.data --data "$MT_DATA" --encode all`。`sample` 只复核各分区首行、末行和最长行的模型输入。
- `validation/tasks.jsonl` 含 50 道短片开发题。S3 的独立题单在[阶段 3.1](#s3)准备。`rl-pool/train.parquet` 是单独的 1,587 道 RL 训练题。三者不能互换。题单已有时复用，去掉 `--out` 可只查统计。

<a id="s1"></a>
## 阶段 1　从基座训练 Single

以下命令使用同一组 Bash 数组。`train_sft.sh` 调用仓库的 Hugging Face Trainer 入口。默认仅检查数据、阶段、模型接续和批量，传 `--run` 才用 torchrun 启动当前节点的训练。`--zero2` 选择 DeepSpeed ZeRO-2，省略时为原生单卡或 DDP。

```bash
cd "$MT_PIPE"
SFT=(bash "$REPO/05_Code/scripts/train_sft.sh")
COMMON=(--data "$MT_DATA" --zero2 "$REPO/05_Code/configs/sft/zero2.json"
        --epochs 1 --accum 2 --save-steps 50 --seed 1217)
ONE=(single "${COMMON[@]}" --lr 1e-5)

"${SFT[@]}" "${ONE[@]}" --out "$MT_RUN/S1"
"${SFT[@]}" "${ONE[@]}" --out "$MT_RUN/probe-single" --max-steps 2 --run
"${SFT[@]}" "${ONE[@]}" --out "$MT_RUN/S1" --run 2>&1 | tee "$MT_RUN/S1.log"
test -f "$MT_RUN/S1/complete.json"
python -m motion1000.training.processor --model "$MT_RUN/S1/model"
```

试跑跳过预热，确认有限损失、非零学习率、有效梯度、保存和重新加载。正式作业从基座重新开始。`S1/run.json` 记录启动时的配置，`history.json` 记录各步和验证损失，`model/` 是原生全量权重。`complete.json` 最后落盘。运行下面的[同题验证](#eval)记录基座和 S1。

<a id="s2"></a>
## 阶段 2　从 S1 训练 Agent

```bash
TWO=(agent "${COMMON[@]}" --lr 5e-6 --parent "$MT_RUN/S1")
"${SFT[@]}" "${TWO[@]}" --out "$MT_RUN/S2"
"${SFT[@]}" "${TWO[@]}" --out "$MT_RUN/probe-long" --max-steps 1 --longest-only --run
"${SFT[@]}" "${TWO[@]}" --out "$MT_RUN/S2" --run 2>&1 | tee "$MT_RUN/S2.log"
test -f "$MT_RUN/S2/complete.json"
```

`--parent` 接收运行目录。最长样本试跑让每张卡反复加载 48,983 token 的整段轨迹，便于发现显存峰值或图像网格错误。正式训练仍从 S1 开始，读取 4,815 条完整轨迹。比较 S1 / S2 闭环表现，确认模型可以解析工具、读反馈和交片，再用 S2 采集纠错数据。


<a id="s3"></a>
## 阶段 3　先让 S2 出错，重放确认修复，再全量训练

本节的本地推理使用单卡和贪心解码。一次只装载一个模型，使用作业分配到的第一张可见卡。先核对它的显存能容纳权重、图像和长上下文。教师需要另行准备。现成的两份 ZIP 只包含前两个阶段。

### 3.1 学生采集

[公开题库 `repair1k`](https://huggingface.co/datasets/zhoushengyao/MotionTaste-SFT/tree/8a5adaf90ef26f9ec142d7dde55cfbec25d329f9/repair1k) 包含 [1,000 道可在线浏览的题目](https://huggingface.co/datasets/zhoushengyao/MotionTaste-SFT/viewer/repair1k/train)。`bank.jsonl` 保留来源和分组，`tasks.jsonl` 是同一批题的采集输入。题库不含教师答案，实际可训练的纠错样本数取决于学生失败和教师修复重放的结果。

在服务器上下载固定版本并校验。如果已经有同版题库，将 `MT_REPAIR_BANK` 指向已有的 `bank.jsonl`，跳过下载。

```bash
hf download zhoushengyao/MotionTaste-SFT --repo-type dataset \
  --revision 8a5adaf90ef26f9ec142d7dde55cfbec25d329f9 \
  --include 'repair1k/*' --local-dir "$MT_HOME/archives"
(cd "$MT_HOME/archives/repair1k" && sha256sum -c SHA256SUMS)
```

首次采集时从 `MT_REPAIR_BANK` 导出本次实验的 `tasks.jsonl`。脚本会核对[题库摘要](VERIFICATION.md)、S1 和 S2 的题号与题面。若文件缺失或版本不符，采集停止，避免误用旧题库。已有题单的续跑跳过导出命令，沿用原文件。

```bash
cd "$MT_PIPE"
test -r "$MT_REPAIR_BANK"
python -m motion1000.training.tasks repair --data "$MT_DATA" --count 1000 --out "$MT_RUN/attempts"
cat "$MT_RUN/attempts/stats.json"
ATTEMPT=(--data "$MT_DATA" --tasks "$MT_RUN/attempts/tasks.jsonl" --checkpoint "$MT_RUN/S2")
python -m motion1000.training.rollout repair "${ATTEMPT[@]}" --out "$MT_RUN/student"
python -m motion1000.training.rollout repair "${ATTEMPT[@]}" --out "$MT_RUN/student" --run
cat "$MT_RUN/student/summary.json"
```

先执行不带 `--run` 的命令核对父权重、划分和题单。小批次可在独立的实验目录导出 `--count 100`，得到固定题序的前 100 道，含 70 道英文和 30 道中文。采集、教师重放和打包全程传入同一份题单。

执行后，每题在 `student/<题号的 SHA-256>/` 保存 `rollout.json`、`trace/turns.json`、观察图和工作区。`first_failure` 表示还有机会让教师接手，故障采集不能当作完整交片评测。相同参数重跑会跳过已完成且摘要一致的题。

### 3.2 教师修复与重放

`MT_TEACHER` 指向独立的本地多模态教师。该实现使用与 Qwen3.5-9B **相同的分词器、图像处理和工具模板**，需要可由 `AutoModelForImageTextToText` 加载的完整权重。下例填写自己的已授权目录。前两阶段的 DeepSeek 数据来源与本节本地教师是两个环节。尚未指定正式纠错教师或生成正式 S3 样本。

```bash
export MT_TEACHER="$HOME/models/compatible-teacher"
FIX=("${ATTEMPT[@]}" --student "$MT_RUN/student" --teacher "$MT_TEACHER"
     --out "$MT_RUN/replayed")
python -m motion1000.training.repair "${FIX[@]}"
python -m motion1000.training.repair "${FIX[@]}" --run
python -c 'import json,sys; print(json.load(open(sys.argv[1]))["counts"])' "$MT_RUN/replayed/summary.json"
```

检查被接受的修复是否真正解决原错误，尤其是计划删项、文字消失、布局和运动方向。重放会重新执行学生历史并比较反馈、文件和画面，发生漂移时停止。先核对渲染依赖和输入版本。候选未通过时保留判定记录。**没有通过重放的学生修复时，先分析故障或扩大合规采集，不能直接跳成教师自修复实验。**

### 3.3 打包、核对并训练 S3

```bash
python -m motion1000.training.mix "${ATTEMPT[@]}" \
  --repairs "$MT_RUN/replayed" --out "$MT_RUN/mix"
cat "$MT_RUN/mix/mix.json"

THREE=(repair "${COMMON[@]}" --lr 2e-6 --parent "$MT_RUN/S2" --repairs "$MT_RUN/mix")
"${SFT[@]}" "${THREE[@]}" --out "$MT_RUN/S3"
"${SFT[@]}" "${THREE[@]}" --out "$MT_RUN/S3" --run 2>&1 | tee "$MT_RUN/S3.log"
test -f "$MT_RUN/S3/complete.json"
```

如需仅训练人审通过的学生修复，在 `mix` 命令增加 `--approved "$MT_RUN/approved.txt"`，文件每行一个已通过重放的原题号。检查 `mix.json` 的 `attempts`、`counts.student`、题单与父模型摘要，再核对 `summary.json` 中的监督量。`counts.student` 以重放和审查通过数为准，每题至多一条。旧 Agent 自修复和正常交片样本不加入本阶段。`--repairs` 在打包命令指向重放结果，在 SFT 命令指向已编码的纠错集。

<a id="eval"></a>
## 各阶段共用的验证

基座和每个完成的阶段各执行一次对应命令。在 SFT 环境下运行，预算固定，不调用评分模型。下面的 Bash 函数只负责开发集闭环推理，调用前确保相应权重已经生成。

```bash
cd "$MT_PIPE"
run_motiontaste_validation() {
  local label="$1"
  shift
  python -m motion1000.training.rollout validation \
    --data "$MT_DATA" --tasks "$MT_RUN/validation/tasks.jsonl" \
    --out "$MT_RUN/val-$label" "$@" --run
  cat "$MT_RUN/val-$label/summary.json"
}
run_motiontaste_validation base
run_motiontaste_validation S1 --checkpoint "$MT_RUN/S1"
run_motiontaste_validation S2 --checkpoint "$MT_RUN/S2"
run_motiontaste_validation S3 --checkpoint "$MT_RUN/S3"
```

- `delivered / tasks` 是技术交片率，`next_accept / explicit_failures` 是下一回复恢复预览率，`output_tokens / tasks` 是每题平均生成量。检查 `stops`、每题 `metrics.json` 与 `out/final.mp4`。技术交片还需人工或独立评委核对画面内容。
- 对比要使用同一题单、解码和执行预算。用独立目录保存每个模型的输出，保留失败项。开发题没有最终评测的完整核对项，不能直接拿作论文主表。
- 正式测试使用[独立评测题](../EVAL_DATASETS.md)和[评测协议](../05_Code/workspace/eval/EVALUATION.md)。评测器接收 `<task_id>.mp4` 或 `<task_id>/out/final.mp4`。不要把上面按哈希命名的开发集目录直接传给它。最终测试要另备对应题号的成片，长片用多段执行器。

<a id="s4"></a>
## 阶段 4　全量 GRPO

### 4.1 安装独立的 RL 环境

```bash
deactivate
python3.12 -m venv "$MT_HOME/envs/rl"
source "$MT_HOME/envs/rl/bin/activate"
python -m pip install -U pip setuptools wheel
python -m pip install -e "$REPO/05_Code[rl]"
python -m pip install "verl @ git+https://github.com/verl-project/verl.git@1e6d6885a7150c07d422abf922a5b56d8139b2c4"
python -m pip check
python -m pip list --format=freeze > "$MT_RUN/rl-packages.txt"
cd "$MT_PIPE"
python -B -m unittest tests.test_rl tests.test_rl_verl
```

确保没有跳过 verl 集成测试。生产节点还需要与 GPU、CUDA 和 PyTorch 匹配的注意力内核及 vLLM 运行环境。Ray 工作进程要能读取相同的代码、模型、数据与输出绝对路径，并继承评委及渲染环境变量。两步试跑用于检查采样、图像拼接、参数更新、权重同步和存盘。

### 4.2 配好评委，先做无调用预检

选择与最终评测不同的视觉模型。下面示范使用已有的、兼容 OpenAI 接口的独立本地评委。将服务名和地址替换为自己的部署。使用 `qwen` 开头的服务名会走本地客户端。若选用经授权的外部评委，先确认题目和画面可发送以及调用预算。预检只检查名称和训练输入，不验证服务连通性。

```bash
export JUDGE=qwen-visual-judge
export LOCAL_LLM_BASE_URLS=http://127.0.0.1:31064/v1
export MODEL_PATH="$MT_RUN/S3/model"
export TRAIN_FILE="$MT_RUN/rl-pool/train.parquet"
export N_GPUS="$NPROC_PER_NODE" GEN_TP=1 BRIEFS=8 GROUP=4 OPPONENTS=2
export WORKERS=8 JUDGE_JOBS=8 LR=1e-6 EPOCHS=1
export ROLLOUT_GPU_MEM_UTIL=0.5 TEMPERATURE=1.0
GRPO=(bash "$REPO/05_Code/scripts/train_grpo.sh")
export EXPERIMENT_NAME=motiontaste-probe OUT="$MT_RUN/probe-rl"
PROBE=1 SAVE_FREQ=1 "${GRPO[@]}"
```

脚本核对 S3 完成凭证、参数文件、RL 题单摘要、Parquet 中的每条提示和卡数。按默认配置，每次更新最多 32 条轨迹、64 次逻辑评判。两步最多 64 条轨迹、128 次逻辑评判。完整一轮上界为 6,348 条轨迹和 12,696 次逻辑评判。服务重试可能产生额外请求。评委、渲染与 GPU 均可能产生成本。

### 4.3 两步试跑与正式训练

```bash
PROBE=1 SAVE_FREQ=1 "${GRPO[@]}" --run
```

检查 `$OUT/train.log`、`rollouts/` 和 `checkpoints/`，核对每组同一题号、四次尝试、奖励组成、`skipped`、KL、梯度与显存。先确认运行到了真实更新、评委正常返回，且能保存检查点。再从 S3 在新目录开始正式实验。

```bash
export EXPERIMENT_NAME=motiontaste-full-grpo OUT="$MT_RUN/S4"
export SAVE_FREQ=10
"${GRPO[@]}"
"${GRPO[@]}" --run
```

### 4.4 导出可独立评测的模型

verl 的 FSDP 分片保留给续训。下面将最后一次保存的策略合并为 Hugging Face 模型。显式核对选择的步数。按开发集选用更早的检查点时更换 `STEP` 和导出目录，记录选择依据。

```bash
STEP=$(cat "$MT_RUN/S4/checkpoints/latest_checkpointed_iteration.txt")
ACTOR="$MT_RUN/S4/checkpoints/global_step_${STEP}/actor"
test -d "$ACTOR"
test ! -e "$MT_RUN/S4/model"
python -m verl.model_merger merge --backend fsdp \
  --local_dir "$ACTOR" --target_dir "$MT_RUN/S4/model"
python -m motion1000.training.processor --model "$MT_RUN/S4/model"
printf '%s\n' "$STEP" > "$MT_RUN/S4/exported-step.txt"

deactivate
source "$MT_HOME/envs/sft/bin/activate"
run_motiontaste_validation S4 --export "$MT_RUN/S4/model"
```

不要把采样结果或分片目录当成独立推理模型。导出后按相同预算评估 S3 和 S4，分开报告训练评委得分、独立评测与人工抽查。

<a id="resume"></a>
## 中断恢复与排查

| 情况 | 处理方式 |
|---|---|
| 三个 SFT 阶段之一中断 | 回到同一 Python 环境和提交，保留 `run.json`。原命令加 `--resume` 指向同一输出目录下完整保存的 `checkpoint-N`。参数、父阶段、数据摘要和卡数应一致 |
| SFT 阶段已完成 | 使用 `complete.json` 与 `model/` 作为下一阶段输入。要重训时另建输出目录。单独拷走一个权重分片不足以续训 |
| 学生或教师作业中断 | 原命令重跑，核对已有逐题结果后跳过。换题单、模型或预算要新建输出目录。纠错集打包使用新目录 |
| RL 作业中断 | 同一 `OUT`、同一评委和参数，设置 `RESUME=1`。确认 `latest_checkpointed_iteration.txt` 对应的完整分片仍在。用 `tee -a` 追加日志 |
| 出现未期望的哈希、分词或图像网格差异 | 核对基座快照、项目提交、训练包与处理器版本。先跑 `training.processor` 检查完整导出。不要单独替换 tokenizer 文件或跳过检查 |
| 显存不足 | 先查峰值样本、卡数、ZeRO-2 和梯度检查点。微批已为 1，继续调小梯度累积无法降低单条长轨迹激活。增加可用显存、采用实测可行的分片策略后重新试跑。不能截掉动作或推理后沿用旧标签 |
| 评委无回复、整组跳过 | 先查服务名、图像支持、可用额度、限流和网络，再查渲染环境。`skipped` 和真实未交片分开统计，检查三组失败保护是否触发 |
| 交片率高但画面不对 | 回看 `out/final.mp4` 和过程图片，分别标记需求遗漏、错字、布局和时序。先用训练侧样本修正问题，保持验证与测试集合封闭 |

```bash
# 仅在 S2 中断且 checkpoint-50 确实存在时使用。其余参数与启动时保持一致
"${SFT[@]}" "${TWO[@]}" --out "$MT_RUN/S2" --resume "$MT_RUN/S2/checkpoint-50" \
  --run 2>&1 | tee -a "$MT_RUN/S2.log"

# 仅在正式 S4 中断时，在 RL 环境中恢复第 4.2 和 4.3 节的正式参数
RESUME=1 "${GRPO[@]}" --run
```

对于独立作业，重新激活对应虚拟环境，恢复本页开头设置的路径、卡数与 Bash 数组。不要覆盖原作业的提交记录。每次实验记录代码提交、环境清单、配置、数据摘要、父模型、实际更新步数、训练时长、峰值显存、评委用量和失败原因。公开记录只写汇总数据。完整日志、样本及模型留在服务器。
