# 服务器用的整套东西（2026-12-11 打包）

解压后保持这个目录结构，脚本按相对位置找彼此，不依赖本机路径。

| 路径 | 内容 | 用来做什么 |
|---|---|---|
| `setup.sh` | 一次性安装 node 依赖、无头浏览器、Python 依赖 | 造数据和推理都要先跑它 |
| `run_batch.sh` | 跑一批 Codex 造数据并导出 | 造数据 |
| `work/pipeline/` | 造数据脚本、抽题脚本、第一批的题目列表；详细说明 `README_DATAGEN.md` | 造数据 |
| `video_pipeline/pipeline/` | 规划提示词、编译、验收、样本拼接（`contract.py`）；分阶段推理 `run_v2.py` | 造数据 + 9B 推理 |
| `video_pipeline/harness/` | 智能体执行框架（9B 自己调工具做完一条视频），说明在 `run.py` 开头 | 9B 推理 |
| `video_pipeline/renderer/`、`package.json`、`tsconfig.json` | Remotion 渲染脚本、模板、锁定版本的依赖 | 渲染 |
| `video_pipeline/README.md` | 推理流水线说明（v2 在前） | — |
| `dataset/` | 任务划分：训练子集、精选任务、验证集、留出测试集；说明 `dataset/README.md` | 抽题、评测 |
| `eval/` | 评测说明和脚本 | 评测 |
| `sft_data/` | 已生成的训练样本（一行一条视频）和整理脚本 `prepare_sft.py` | 训练 |
| `ARCHITECTURE.md` | 项目总体结构 | — |

## 1. 安装

```sh
./setup.sh
```
需要先有：Node.js（本机 v26.8.1）、Python ≥ 3.10、curl；造数据还要 Codex CLI（本机 0.177.1）并已登录。
Linux 上无头浏览器需要系统库（libnss3、libatk、libgbm 等，见 Remotion 文档 “Linux dependencies”）。

## 2. 造数据（教师模型 gpt-6.3-astra）

```sh
# 第一批剩下的 289 条（本机已跑完 50 条，样本在 sft_data/ 里）
./run_batch.sh batch_codex_astra_sft2k_20261211 work/pipeline/tasks_codex_astra_sft2k_20261211.remaining.jsonl 6
# 之后要更多：从精选任务里抽新题，排除已用过的
python3 work/pipeline/sample_tasks.py 1000 work/pipeline/tasks_astra_b2.jsonl --seed 2 --exclude work/pipeline/tasks_codex_astra_sft2k_20261211.jsonl
./run_batch.sh batch_codex_astra_b2 work/pipeline/tasks_astra_b2.jsonl 6
```
产物在 `video_pipeline/<批次>/`：`samples.jsonl`（一行一个样本）、`samples_by_video.jsonl`（一行一条视频）。
可断点续跑。细节、注意事项见 `work/pipeline/README_DATAGEN.md`。

## 3. 整理训练集

```sh
python3 sft_data/prepare_sft.py sft_data/out sft_data/*.by_video.jsonl video_pipeline/batch_*/samples_by_video.jsonl --val-ratio 0.05
# 只要分阶段样本（不含智能体轨迹）：加 --types plan,shared,segment,revise
```
按视频划分训练 / 验证集（同一条视频的样本只在一侧），再把样本打散，输出 `train.jsonl`、`val.jsonl`、`stats.json`。
样本的 `messages` 是 Qwen3.5 对话模板能直接用的格式（工具调用的参数是对象，图片内嵌，说明文字在 `reasoning_content`）。

已带的数据（都是 gpt-6.3-astra、验收入选）：

| 文件 | 视频 | 样本 |
|---|---|---|
| `sft_data/batch_codex_astra_sft2k_20261211.by_video.jsonl` | 50 | 310（规划 50、Shared 50、逐段 66、修改 99、智能体 45） |
| `sft_data/batch_codex_astra_20261211.by_video.jsonl` | 3 | 18 |

注意：第二个文件的 3 个题目来自 reserve_pool，是对比实验用的，可以训练。gpt-6.2-sol 时期的旧数据没有带。

## 4. 9B 推理

```sh
cd video_pipeline
# 分阶段：规划 → Shared → 逐段 → 验收 → 修改 → 成片（每步一次独立调用，与分阶段样本同格式）
python3 -m pipeline.run_v2 --prompt "..." --project-dir project_x --width 1920 --height 1080 --duration 20 --model qwen3.5-9b
# 智能体：一段带工具的连续对话
python3 -m harness.run --prompt "..." --project-dir project_x --width 1920 --height 1080 --duration 20 --model qwen3.5-9b
```
模型服务地址等见 `video_pipeline/README.md` 和 `harness/run.py` 开头。

## 没验证过的地方

- 整套东西只在 macOS 上跑过；`setup.sh` 的全新安装、`run_batch.sh` 整体没有跑过（它调用的各脚本分别验证过）。先用 3–5 个题目试。
- `harness/` 是另一条线写的，这次只是原样带上，没有在这个包里测试。它的系统提示、任务说明和 6 个工具与 `sft_data` 里的智能体样本逐字相同
  （转换脚本直接导入 `harness/task.py` 的定义）；改那里的文字后要重新转换、导出智能体样本。
- 带图片素材的题目（I2V）需要 `seed_sources/prompt_pool/assets/`（396 MB），没有打进包；目前造数据只用纯文字题目。
- `dataset/benchmark/` 和 `dataset/val/` 只用于评测，不能训练、试跑。
