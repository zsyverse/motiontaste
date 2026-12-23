# MotionTaste

让 Qwen3.5-9B 从文字需求出发，编写 Remotion 场景，查看渲染后的画面，修改代码并交付 MP4。

**当前训练方案采用同一个模型，连续做四次全参数后训练。** 从基座开始，前一阶段的完整权重是下一阶段的起点。数据清洗在训练前完成。旧的 LoRA 试训只作历史对照。

[四阶段原理与数据格式](TRAINING.md) · [服务器逐条命令](06_Experiments/SERVER_TASKS.md) · [实际检查记录](06_Experiments/VERIFICATION.md) · [评测数据集](EVAL_DATASETS.md)

| 阶段 | 训练信号 | 输出和主要验收 |
|---|---|---|
| 1　[Single-turn SFT](TRAINING.md#s1) | 2,000 道题的 4,100 个独立回答，包含计划、场景和直接生成 | `S1/model`，检查首稿与计划 |
| 2　[Agent SFT](TRAINING.md#s2) | 4,815 条完整教师轨迹，按动作屏蔽失败回复，保留真实反馈 | `S2/model`，检查独立调用工具和交片 |
| 3　[纠错 SFT](TRAINING.md#s3) | S2 尝试 1,000 道独立新题，只训练重放通过的教师修复 | `S3/model`，检查失败后恢复率与交片率 |
| 4　[GRPO](TRAINING.md#s4) | 1,587 个独立训练需求，每题采样一组视频，按交片、需求覆盖和组内偏好更新 | `S4/checkpoints`，导出完整策略后与 S3 同题比较 |

**从哪里开始**　按照[服务器手册](06_Experiments/SERVER_TASKS.md)准备 Qwen3.5-9B，从 [Hugging Face](https://huggingface.co/datasets/zhoushengyao/MotionTaste-SFT) 下载 `single.zip` 和 `agent.zip`。S3 使用 [1,000 道独立纠错题](https://huggingface.co/datasets/zhoushengyao/MotionTaste-SFT/viewer/repair1k/train)，通过 `MT_REPAIR_BANK` 指定[题库](https://huggingface.co/datasets/zhoushengyao/MotionTaste-SFT/tree/8a5adaf90ef26f9ec142d7dde55cfbec25d329f9/repair1k)中的 `bank.jsonl`。

GitHub 提供训练代码、配置、数据校验摘要和原有任务划分。题面、观察图、推理日志、密钥、生成视频和模型权重不随代码提交。完整训练与评测结果待实跑。

## 代码入口

| 位置 | 用途 |
|---|---|
| [训练脚本](05_Code/README.md) | 三个 SFT 阶段、数据加载、学生采样、纠错重放、RL 启动和测试 |
| [四工具环境](05_Code/workspace/video_pipeline/harness/) | `write`、`edit`、`view`、`finish` 及自动检查 |
| [渲染器](05_Code/workspace/video_pipeline/renderer/) | TypeScript / React 场景和 Remotion 渲染 |
| [GRPO 实现](05_Code/workspace/video_pipeline/motion1000/rl/README.md) | 环境交互、分组、奖励与训练配置 |
| [评测协议](05_Code/workspace/eval/EVALUATION.md) | 交片有效性、需求核对、偏好与盲评 |
| [实验记录](06_Experiments/README.md) | 运行前后应保存的项目、指标和结果边界 |

[MotionTaste-1K](https://huggingface.co/datasets/zhoushengyao/MotionTaste-1K) 和 [500 条 Agent 试训](05_Code/workspace/video_pipeline/motion1000/view1k/README.md) 可以用来了解早期实验。复现时请核对[分阶段输入和文件摘要](06_Experiments/VERIFICATION.md)。

## 研究资料

[文献与索引](01_Literature/README.md) · [工作区与历史试验](05_Code/workspace/README.md) · [结果汇总](07_Results/README.md) · [论文目录](08_Paper_Writing/README.md) · [周报](10_Weekly_Reports/README.md)
