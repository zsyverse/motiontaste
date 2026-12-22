# MotionTaste 工作区

[项目首页](../../README.md) · [四阶段全量训练](../../TRAINING.md) · [服务器操作](../../06_Experiments/SERVER_TASKS.md) · [代码索引](../README.md)

本目录保留任务划分、四工具执行环境、训练代码与评测协议的相对路径。当前正式训练使用同一份 Qwen3.5-9B 权重，依次完成 Single-turn SFT、Agent SFT、纠错 SFT 和 GRPO。完整训练包在授权服务器上，命令详见[执行手册](../../06_Experiments/SERVER_TASKS.md)。

| 路径 | 读什么 |
|---|---|
| [docs/POST_TRAINING.md](docs/POST_TRAINING.md) | 四阶段顺序、切换条件和数据单位 |
| [video_pipeline/motion1000/training](video_pipeline/motion1000/training/) | 当前的全量 SFT、纠错采集和模型检查 |
| [video_pipeline/motion1000/rl](video_pipeline/motion1000/rl/README.md) | 在线交互、按组打分和 GRPO 启动 |
| [video_pipeline](video_pipeline/README.md) | 推理、渲染与历史审计命令 |
| [docs/VIEW_TOOL.md](docs/VIEW_TOOL.md) | 如何读取源文件和检查渲染帧 |
| [dataset](dataset/README.md) | 原始需求、核对项、训练与留出范围 |
| [eval/EVALUATION.md](eval/EVALUATION.md) | 评价协议和成片检查 |

## 历史结果的边界

早期 [Motion200](video_pipeline/motion200/README.md) 和 [500 条 Agent LoRA](video_pipeline/motion1000/view1k/README.md) 使用不同的数据、模型与工具预算。500 条试训在 50 条给定历史的留出轨迹上，监督损失从 1.0307 降至 0.8466。独立运行的四道诊断题中，技术交片从 0 条到 1 条，成片仍有图表错误。此试验不能证明当前四阶段方案的收益。

[历史审计](docs/DATA_AUDIT.md)、[架构](ARCHITECTURE.md)、[数据清单](DATA_INVENTORY.md) 和早期报告中的 `reports/`、权重及视频路径可能只在原实验环境中存在。历史脚本不用于当前四阶段初始化。
