# HeyGen Code2Video Benchmark（公开的 50 题）

- 来源：https://www.kaggle.com/datasets/heygen/code2video-public 第 5 版，2026-12-17 下载，CC BY 4.0。完整评测有 168 题，其余 118 题没有公开。
- `code2video-public_v5.zip`：原包，sha256 `2c8fb2d5711d4bab35eaa682a7090459dca4fb9fe5783751011cb0cb32bb320f`；`raw/` 是解压后的原样文件。
- `tasks.jsonl`：`convert.py` 生成，题目原文不变。`raw/tasks/<编号>/tests/golden.mp4` 是人工制作的参考视频。
- **只用于测评**，不进训练，也不拿来造数据。2026-12-17 检查过：和任务池、数据集各子集没有 8 个词以上的重合。
- 官方评分：成片与参考视频成对比较，5 个方面（engagement / prompt_intent / composition / temporal_consistency / craft），由 HeyGen 的评委接口判胜负，需要 `HEYGEN_API_KEY`。官方要求模型输出 HyperFrames 的 HTML；我们输出 Remotion，所以结果不能直接和官方排行榜比。
