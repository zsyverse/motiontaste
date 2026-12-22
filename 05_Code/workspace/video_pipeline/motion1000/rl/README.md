# 阶段 4 · 四工具 GRPO

[四阶段全量训练](../../../../../TRAINING.md#s4) · [安装、训练、恢复和导出](../../../../../06_Experiments/SERVER_TASKS.md#s4) · [评测协议](../../../eval/EVALUATION.md)

使用 S3 的完整模型初始化策略和固定的参考模型。策略的视觉塔和语言层都参与更新。`run_grpo.sh` 使用 FSDP2、vLLM 与 [verl 的固定提交](https://github.com/verl-project/verl/tree/1e6d6885a7150c07d422abf922a5b56d8139b2c4)。当前按单节点编写。已在 CPU 上运行配置、token 流和奖励管理器检查，尚未验证 9B 的 GPU 在线训练。

## 一道题如何完成更新

1. [training/tasks.py](../training/tasks.py) 从两个 RL 训练子集筛出不带素材、带核对项的短片需求，再去掉重复、SFT 和留出题。[prepare.py](prepare.py) 将它们转换成 verl 记录。`prompt` 只放系统指令和用户需求。`extra_info.task` 保留原始核对项，供评分侧读取。单独执行 `rl.prepare` 只处理一个输入文件，复现实验统一执行 `training.tasks rl`。
2. [agent_loop.py](agent_loop.py) 逐次请求采样，保留原始生成 token、对数概率和掩码。系统和用户构成前缀，采样部分掩码为 1，自动反馈和预览图掩码为 0。即使模板会改写 JSON 空格，原始采样动作也保持原样。
3. [episode.py](episode.py) 为每次尝试建独立工作区，执行 `write`、`edit`、`view` 或 `finish`。限制为 6 次回复、每次最多 12,288 个输出 token、合计 24,576 个。初始提示上限 4,096，后续回复及观察最多 45,056，模型上限 49,152。观察也占长度，不能仅按生成量推算剩余空间。
4. [reward_manager.py](reward_manager.py) 将同题尝试送到 [group.py](group.py)。`reward.num_workers=1` 让同一进程凑齐一整组。`JUDGE_JOBS` 控制同时评价多少组，`WORKERS` 控制同时等待环境渲染的线程数。
5. [reward.py](reward.py) 先用任务原始画布和评测协议检查交片，再给已交片视频核对需求和两两比较。组内中心化得到优势，verl 更新策略。单独的 KL 损失约束策略偏离 S3 的程度。

## 奖励和故障边界

| 结果 | 分数 |
|---|---:|
| 没有通过计划检查 | 0 |
| 通过计划检查，或在此之后代码检查失败 | 0.1 |
| 保存后的预览被拒收，或提交后未通过视频有效性检查 | 0.2 |
| 预览或提交仍需复核 | 0.3 |
| 预览通过但没有提交 | 0.4 |
| `finish` 干净重建通过，最终 MP4 通过技术复核 | `0.50 + 0.35 × T + 0.15 × A` |

- 看最后一次保存造成的状态。被工具拒绝、没有写入文件的尝试和只读查看不改变已保存状态。提交后缺文件或工作区题意、画幅不符得 0。
- `T` 是评委确认成立的题目核对项占比，逐条采用原任务的 `meta.checks`。`A` 是与同组其他已交片作品比较的得分均值，赢 1、平 0.5、输 0。没有对手记 0.5。顺序按题号与对手编号固定交换。未交片不请求评委。
- 环境崩溃或评判失败时，整组同为 0，记录 `skipped`，组内相对优势为 0。仍需查看 KL 项。实际请求评委的组连续失败三次会报错，未请求评委的组不计为成功。单独监控持续发生的渲染故障和全组无交片。
- 优势为 `R − mean(R_group)`，不按组内标准差缩放。`clip_ratio_low/high` 为 0.2 / 0.28，每批一轮，KL 0.001，熵系数 0。奖励评委和最终评测评委必须分开。

## 启动与规模

从 `05_Code/workspace/video_pipeline` 执行。先按[服务器手册](../../../../../06_Experiments/SERVER_TASKS.md) 配好 `MT_DATA`、`MT_RUN`、完整 S3 和 RL 环境。`JUDGE` 要显式设置为已授权的视觉评委。未传 `--run` 只核验，预检不会开始采样或发出评委请求。

```bash
python -m motion1000.training.tasks rl --data "$MT_DATA"
export MODEL_PATH="$MT_RUN/S3/model"
export TRAIN_FILE="$MT_RUN/rl-pool/train.parquet"
export OUT="$MT_RUN/probe-rl" EXPERIMENT_NAME=motiontaste-probe
export GROUP=4 OPPONENTS=2 BRIEFS=8 N_GPUS=8 GEN_TP=1
PROBE=1 SAVE_FREQ=1 bash motion1000/rl/run_grpo.sh
```

| 环境变量 | 初始值 | 对训练的影响 |
|---|---|---|
| `GROUP` / `OPPONENTS` | 4 / 2 | 单题尝试数与每条交片的最大对手数。`OPPONENTS=` 空值代表全比较 |
| `BRIEFS` / `EPOCHS` | 8 / 1 | 每批题数 / 题池轮数 |
| `N_GPUS` / `GEN_TP` / `ROLLOUT_GPU_MEM_UTIL` | 8 / 1 / 0.5 | 设备数、采样张量并行数与采样引擎显存占比 |
| `WORKERS` / `JUDGE_JOBS` | 8 / 8 | 环境并发量和评分组并发量 |
| `TEMPERATURE` / `LR` | 1 / 1e-6 | 采样温度和学习率。`top_p=1`、`top_k=-1` |
| `SAVE_FREQ` / `PROBE` / `RESUME` | 10 / 0 / 0 | 保存间隔、两步试跑、从同一实验的最新检查点恢复 |

默认完整题池最多 6,348 次尝试和 12,696 次逻辑评判，不含重试。用 [trial.py](trial.py) 可以在两组已有成片上先检查评委的一致性，不带 `--run` 仅报告调用量。先在少量授权样本上对比人工盲评，再决定是否扩大规模。

`$OUT/run.json` 保存父模型、题单摘要、评委和实际传给 verl 的设置。`rollouts/<task_id>/<尝试编号>/` 下有 `rollout.json`、`reward.json`、工作区和交片。`train.log` 留存训练日志。`checkpoints/global_step_N/actor/` 保存策略分片，合并后才能加载独立的 HF 模型。
