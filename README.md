# motiontaste

MotionTaste：让开源小模型（Qwen3.5-9B）写 Remotion 代码生成动态图形视频。本仓库放代码、说明、评测数据集和任务划分；换一台电脑 `git clone` 后即可继续工作。

## 视频生成与训练数据

[MotionTaste-1K](https://huggingface.co/datasets/zhoushengyao/MotionTaste-1K) 提供 1,000 条完整轨迹、原始视频、源码和 Qwen 训练分片。第 501–550 条用于验证，其余 950 条可用于训练。

- [生成与测试](05_Code/workspace/video_pipeline/README.md) 介绍 Python 依赖、Remotion 渲染环境和测试命令。
- [四工具轨迹](05_Code/workspace/video_pipeline/motion1000/view1k/README.md) 说明如何采集、验收和打包完整对话。
- [单轮 SFT](05_Code/workspace/video_pipeline/motion1000/singleturn/) 包含规划、场景实现和直接生成的数据处理、训练与评测脚本。

工作区文档里指向本地实验报告、权重和论文的链接需要相应的本地文件。集群脚本中的 SSH 别名、作业号、分区和路径需要按部署环境设置。只同步代码时，在仓库根目录运行 `python3 05_Code/scripts/sync_code.py ~/data`。

## 项目指南

| 文件 | 内容 |
| --- | --- |
| [`TRAINING.md`](TRAINING.md) | 要训练什么：模型、数据、步骤、哪些已定、哪些未定 |
| [`EVAL_DATASETS.md`](EVAL_DATASETS.md) | 评测数据集：测试集、验证集、外部评测集，各自的位置和用法 |
| [`06_Experiments/SERVER_TASKS.md`](06_Experiments/SERVER_TASKS.md) | 服务器任务清单：要跑哪些实验、用什么框架、具体命令 |
| [`05_Code/workspace/README.md`](05_Code/workspace/README.md) | 生成流水线和数据的总体说明 |

## 目录

| 目录 | 内容 |
| --- | --- |
| `01_Literature/` | 文献列表、BibTeX、分类索引 |
| `05_Code/` | 训练配置和脚本（ms-swift SFT、verl GRPO） |
| `05_Code/workspace/` | 生成流水线、造数据脚本、评测、数据集，说明见 [`05_Code/README.md`](05_Code/README.md) |
| `06_Experiments/` | 实验记录 |
| `07_Results/` | 实验结果汇总 |
| `08_Paper_Writing/` | 论文撰写（论文源文件未投稿，不放在本仓库） |
| `10_Weekly_Reports/` | 周报 |

## 数据在哪

| 数据 | 位置 |
| --- | --- |
| 测试集 400 条、验证集 500 条及其图片和参考视频 | 本仓库 `05_Code/workspace/dataset/`、`seed_sources/prompt_pool/assets/`、`work/refs/` |
| 训练任务（SFT 8,000 条、精选 10,000 条、两个 RL 集各 2,000 条、备用 12,395 条） | 本仓库 `05_Code/workspace/dataset/train/` |
| SFT 训练样本（1,377 条视频、8,188 个样本，约 2.3 GB） | Hugging Face 私有数据集 `zhoushengyao/motiontaste-sft-20261212` |
| 任务池本体、审稿记录、各批次工作区和成片、训练任务的图片素材 | 不在仓库里，只在原电脑的 `~/data` 和它的备份里；清单见 `05_Code/workspace/DATA_INVENTORY.md` |

## 在新电脑上开始

```bash
git clone https://github.com/zsyverse/motiontaste.git && cd motiontaste

# 渲染依赖（Node.js、无头浏览器）和 Python 依赖
bash 05_Code/workspace/server_bundle_all_20261211/setup.sh   # 脚本针对服务器包的目录结构，见下
# 等价的手动步骤：
cd 05_Code/workspace/video_pipeline && npm install
node -e "import('@remotion/renderer').then(r => r.ensureBrowser())"
python3 -m pip install pillow requests

# 训练样本
cd ../.. && hf download zhoushengyao/motiontaste-sft-20261212 --repo-type dataset --local-dir data/raw
```

- `setup.sh` 假定 `video_pipeline/` 在它旁边，在本仓库里请用上面的手动步骤。
- 模型密钥放在 `05_Code/workspace/video_pipeline/.env`（不进 git）：`OPENAI_API_KEY`、`MINIMAX_API_KEY`；自建 vLLM 的地址用环境变量 `LOCAL_LLM_BASE_URLS`，智能体执行框架的密钥用 `HARNESS_API_KEY`。
- 造数据和默认评委要用 Codex CLI，需另行安装并登录。

## 同步规则

`05_Code/workspace/` 和周报是从原电脑的 `~/data` 同步来的：在 `~/data` 改完后运行 `bash 05_Code/scripts/sync_from_workspace.sh`，再提交推送。换到新电脑后没有 `~/data`，直接在仓库里改即可，不要再运行这个脚本。

## 命名规范

- 按时间排序的文档用 `YYYY-MM-DD_主题.md`。
- 实验记录用 `exp001_简短描述.md`，与配置和结果目录用同一编号。
