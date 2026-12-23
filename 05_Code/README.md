# 训练代码

[四阶段设计与监督原则](../TRAINING.md) · [从安装到导出的命令](../06_Experiments/SERVER_TASKS.md) · [验证记录](../06_Experiments/VERIFICATION.md)

正式路线是同一个 Qwen3.5-9B 的全参数训练。可执行源代码位于 [workspace/video_pipeline](workspace/video_pipeline/)，训练模块为 [motion1000/training](workspace/video_pipeline/motion1000/training/)。保持目录结构，训练数据与运行结果使用仓库外的绝对路径。

| 顺序 | 入口 | 作用 |
|---|---|---|
| 准备 | [training/data.py](workspace/video_pipeline/motion1000/training/data.py) | 校验两个 ZIP，拒绝错误版本，核对题目和监督区间 |
| 准备 | [training/tasks.py](workspace/video_pipeline/motion1000/training/tasks.py) | 生成短片开发题、S2 采集题或已去交叉的 RL 题库 |
| S1、S2、S3 | [train_sft.sh](scripts/train_sft.sh) → [training/sft.py](workspace/video_pipeline/motion1000/training/sft.py) | 分别传 `single`、`agent` 或 `repair`，只在传入 `--run` 后开始训练 |
| SFT | [reader.py](workspace/video_pipeline/motion1000/singleturn/reader.py) → [encode_full.py](workspace/video_pipeline/motion1000/view1k/encode_full.py) → [model.py](workspace/video_pipeline/motion1000/training/model.py) | 读取已核验序列，展开图片和标签，只在受监督位置分块计算交叉熵 |
| 阶段切换 | [lineage.py](workspace/video_pipeline/motion1000/training/lineage.py) 和 [processor.py](workspace/video_pipeline/motion1000/training/processor.py) | 验证模型来源、文件摘要、词表、模板和图像处理一致性 |
| S3 和验证 | [rollout.py](workspace/video_pipeline/motion1000/training/rollout.py) | 在短片环境执行学生模型。采集时停在首次失败，验证时运行到终止 |
| S3 | [repair.py](workspace/video_pipeline/motion1000/training/repair.py) → [mix.py](workspace/video_pipeline/motion1000/training/mix.py) | 重建独立题单中的真实故障，只对重放成功的教师修复编码，拒绝旧题和重复行 |
| S4 | [train_grpo.sh](scripts/train_grpo.sh) → [run_grpo.sh](workspace/video_pipeline/motion1000/rl/run_grpo.sh) | 检查 S3 完成标记和题单，启动 verl、四工具交互和组内奖励 |

## 查看命令行参数

从本目录开始，激活[对应的 Python 环境](../06_Experiments/SERVER_TASKS.md#setup)。

```bash
cd workspace/video_pipeline
python -m motion1000.training.data --help
python -m motion1000.training.sft --help
python -m motion1000.training.rollout --help
python -m motion1000.training.repair --help
python -m motion1000.training.mix --help
python -m motion1000.training.tasks --help
```

## 版本边界

- 当前 SFT 使用 Transformers Trainer 和可选的 [ZeRO-2](configs/sft/zero2.json)。当前 RL 使用 [四工具 GRPO](workspace/video_pipeline/motion1000/rl/README.md)。开发环境分开安装，`pyproject.toml` 中的 `rl` 附加依赖需要配合手册指定的 verl 提交。
- `configs/sft/qwen35_9b_*.yaml`、`configs/rl/qwen35_9b_grpo.yaml`、`src/motiontaste/rewards.py` 和 `workspace/sft_data_20261212/` 保留旧实验口径。旧版 ms-swift 的通用对话读法无法表达本轮完整序列的按步掩码。新入口不会自动读取旧 YAML。
- [view1k](workspace/video_pipeline/motion1000/view1k/README.md) 中的 `train_full.py` 名称里的 full 指整段轨迹，历史模型采用 LoRA。当前全参数训练请使用 `scripts/train_sft.sh`。
- 旧同步工具用于导入历史工作区，部分脚本会覆盖配置或同步媒体。开发和发布四阶段代码直接使用 Git，提交前检查差异。不要将训练包、生成文件、日志、账号配置和私有报告纳入版本控制。
