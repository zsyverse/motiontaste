# MotionTaste

让代码智能体根据文字或参考图制作动态图形。模型写计划和 React / TypeScript 场景，工具环境负责检查、返回画面和渲染 MP4。项目同时保存教师轨迹、带思考的 LoRA 训练记录、评测和论文。

**本批次已入库 1,500 条完整视频轨迹。** 使用带 `view` 的四工具协议。前 500 条完整轨迹用于 Qwen3.5-9B 的 BF16 LoRA 试训，501–550 条独立验证。每个视频一条连续序列，监督真实思考和通过检查的动作。原 200 条及历史模型独立保留。

[本轮适配器](reports/view1k_20261220/Qwen3.5-9B-Video500-LoRA/README.md)完成 250 次更新。在 50 条留出视频上，给定教师历史时的监督损失从 1.0307 降至 0.8466，每条都有改善。给参考规划后的首次代码预览通过数由 0/6 变为 1/6，独立 6 轮内技术交片数由 0/4 变为 1/4。唯一交片的图表存在断线和刻度错误，见[试训结果](reports/view1k_20261220/README.md)。

[打开本地视频轨迹库](reports/view1k_20261220/index.html) · [检查和下载原件](reports/view1k_20261220/README.md) · [数据分布](reports/view1k_20261220/index.html#data) · [训练与评测](reports/view1k_20261220/index.html#train) · [采样与训练说明](video_pipeline/motion1000/view1k/README.md)

本页命令用于读取实验记录、更新本地报告或编译论文，无需 API 密钥和 GPU。

[五阶段方案](docs/POST_TRAINING.md) · [历史 200 条审计](docs/DATA_AUDIT.md) · [历史逐步复核](video_pipeline/motion200/posttraining/index.html) · [四工具实测回放](docs/view-demo/index.html) · [view 接口](docs/VIEW_TOOL.md) · [模型对照](video_pipeline/motion200/comparison.html) · [论文](paper/README.md)

## 开始复查

在项目根目录执行。已有完整本地工作区时可直接使用。新环境的 Python 依赖、离线分词器和原始文件要求见[运行说明](video_pipeline/README.md)。

```sh
python3 -B video_pipeline doctor
python3 -B video_pipeline verify
open reports/view1k_20261220/index.html
```

`open` 是 macOS 命令。在其他系统直接用浏览器打开上面的 HTML 文件。`verify` 会校验已有视频的内容摘要，复算历史指标。需要从头解码全部成片时，改用 `python3 -B video_pipeline verify --decode`。这两个命令都会更新复查页，浏览器里的人工意见保留在原存储键下。

## 五阶段路线与本批进度

| 阶段 | 要学会什么 | 当前证据与缺口 |
|---|---|---|
| 1. 数据清洗 | 区分写入成功、检查结果、预览和交片 | 入库 1,500 部，5,131 个可监督动作均有思考。另有[分组抽帧检查](reports/view1k_20261220/index.html#data)，记录内容和动作上的疑点 |
| 2. Single-turn SFT | 在一次回复里完成一个定义清楚的动作 | 已导出 889 个首轮规划相关动作的索引。独立实现与修改应另测，尚未进行该阶段参数更新 |
| 3. Agent SFT | 依照真实工具反馈继续写、改、提交 | 已从基座直接训练 500 条完整轨迹，每个视频一条序列，共监督 1,655 轮。留作日后与先单轮再多轮比较 |
| 4. 针对性纠错训练 | 在学生真正失败的代码版本上改对 | 230 个教师纠错动作可供参考。学生纠错训练只能从训练题采集，留出题的失败记录仅用于诊断 |
| 5. RL | 固定预算下提高交片率和内容质量 | 等学生能稳定交付、奖励经人工校准后再做 |

首轮和纠错索引来自 1,450 条非验证视频的[单步诊断导出](reports/view1k_20261220/verification/steps/curriculum.json)。正式试训只读取前 500 条整段分片，索引没有加入训练。尚未从头跑完五阶段。

## 旧 200 题的经验

- **成片与决策分开看。** 短思考教师尝试 200 题，190 部成片可解码，185 部通过技术检查。原训练集的 812 行中，78 行当步失败或预览被拒，却被当作正例。这是本次最重要的数据问题。
- **保留修复所需的反馈。** 把 45 条受影响的轨迹整条删除会额外丢掉 197 个动作。新筛选索引仅决定哪一步计算损失，不篡改历史回答或最终视频。
- **历史微调改善了模仿。** 同四题诊断中，新 LoRA 有 60/66 条回复可解析，基座为 18/37。基座和两个 LoRA 合计 12 次都未交片。现有证据不足以证明成片质量提升。

## 在哪里继续

| 想查的内容 | 入口 |
|---|---|
| 工具接口、文件流、训练行格式 | [项目架构](ARCHITECTURE.md) · [三工具基线与四工具试验](video_pipeline/harness/README.md) · [历史渲染对照](docs/render-view.html) |
| 任务池、七个互斥划分、图片、备份 | [数据清单](DATA_INVENTORY.md) |
| 每个命令会做什么、测试方法 | [运行说明](video_pipeline/README.md) |
| 筛选规则、每步的源码与截图、人工标记 | [复核指南](video_pipeline/motion200/posttraining/README.md) |
| 原批次、两套独立 LoRA、训练与学生评测 | [Motion200](video_pipeline/motion200/README.md) · [评测边界](eval/README.md) |
| 新批次与真实模型验证 | [四工具数据及 Qwen3.5-9B 验收](video_pipeline/motion1000/view1k/README.md) · [旧试跑](video_pipeline/motion1000/README.md) |
| 匿名英文稿、中文阅读版、排版源码 | [论文说明](paper/README.md) · [英文 PDF](paper/out/MotionTaste_en.pdf) · [中文 PDF](paper/out/MotionTaste_zh.pdf) |

旧版 Planner + Coder、历史数据包和已完成的训练目录保留原路径。带 `.legacy.md` 的文档记录重构前的状态。论文旧排版用的估算数字已另外归档。不要把归档内容或历史基线当成本轮筛选后的实验结果。
