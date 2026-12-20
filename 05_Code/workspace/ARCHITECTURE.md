# MotionTaste 项目架构

从[首页](README.md)进入。历史实验采用三工具智能体。新短视频使用[四工具工作区](docs/VIEW_TOOL.md)。离线核验、执行模型、论文排版各自有入口，默认只有离线核验。历史工程位置不变，保留旧命令需要的相对路径。

## 一道题如何成为训练行

```text
dataset/split_index.tsv + 冻结题单
    └── 任务与输入素材
        └── 一次完整任务尝试
            ├── trace/calls.jsonl       模型每次回复，含未解析的重试
            ├── trace/decisions/        动作执行前的上下文与当次目标
            ├── trace/turns.json        执行动作和返回的检查信息
            ├── trace/snaps/            素材或当时可见的预览
            └── run_summary.json        整题停止原因、最终验收和消耗

教师轨迹 + 历史打包行 ── 原始题号和执行步号对齐 ── 候选行与复核报告
学生日志 + 验证分数 ── 核验数据及权重摘要 ── 实验汇总 ── 中英文论文
```

题目先分区，再拆步。每个任务尝试是一条轨迹。模型一次回复若通过协议解析，计一次执行决策，可以有多次工具操作。格式重试只计为回复。打包时可能跳过步骤，一个 MP4 对应的训练行数并不固定。判断一个样本时应能还原执行前的输入、动作的实际更改与下次调用可见的反馈。

## 执行路径

代码在 [video_pipeline/harness](video_pipeline/harness/README.md)。通用调度循环与具体工具协议分开，保留 `run` 原有入口给旧实验调用。

| 模块 | 职责 |
|---|---|
| `jobs.py`、`run.py` | 参数与任务目录、步数和重试、调用顺序、保存与收尾 |
| `client.py`、`protocol.py`、`messages.py` | 构造请求、解析并校验工具调用、把本地图片引用转换成请求格式 |
| `context.py`、`checkpoint.py` | 预算、完整历史轮的保留、工作区摘要、调用记录与恢复 |
| `three.py`、`changes.py` | 三工具工作区、批量写入与顺序精确替换。先在内存准备整批修改，匹配不唯一时整批放弃 |
| `four.py`、`view.py` | 共用原写入、编辑和交片逻辑。新增一次只看一帧或一个文件的 `view`，按当前版本复用检查图或单独补渲染 |
| `short.py` | 新短视频的单段规划说明、简短反馈和四工具配置。长视频和参考图任务沿用原完整说明 |
| `feedback.py`、`quality.py`、`results.py` | 记录状态、识别循环、解释技术检查、区分单步反馈和成片验收 |
| `export_steps.py` | 对齐快照与执行记录，筛掉不合格目标，保留修复所需的历史 |

工具只改 `video_plan.json`、`src/Shared.tsx` 和 `src/Segment_*.tsx`。场景可以用 HTML、SVG 和 React 组件。模型通过 `finish` 请求干净构建，环境按计划、代码、预览、视频检查结果决定是否通过。若 `write` 已把代码写入磁盘，再返回类型错误，下个动作仍要面对有错误的代码。审计程序会回放该修改，同时取消它作为正例的资格。

## 离线核验路径

代码集中在 [video_pipeline/posttraining](video_pipeline/posttraining)。[motion200/posttraining](video_pipeline/motion200/posttraining/README.md) 保存当前批次的报告、复核页面模板和旧命令转接文件。前者维护算法，后者查具体证据。

| 过程 | 主要模块 | 核对条件 |
|---|---|---|
| 全局划分 | `catalog.py`、`exposure.py`、`references.py` | 连通来源、规范化题面与视觉输入、派生视图、素材及已使用的评测题 |
| 动作回放 | `traces.py`、`media.py`、`readability.py` | 回执与快照、逐步状态、最终源码、成片哈希和解码、文字要求变化 |
| 训练边界 | `packing.py`、`policy.py`、`audit.py` | 提示与答案分界、图片次序、采集时上下文、当步 CoT、互斥处理组 |
| 候选视图 | `selection.py`、`curriculum.py` | 整份索引和原始文件摘要通过后才返回原行。保留明确的阶段限制 |
| 复核界面 | `review.py` | 用本地模板构建 HTML，并验证每条记录链接。人工意见另存 |
| 旧数据和学生实验 | `historical.py`、`validation.py`、`rollouts.py`、`edits.py`、`probes.py`、`study.py` | 分批还原历史标签、权重、交叉验证、完整运行和固定状态对照 |
| 公用接口 | `cli.py`、`files.py` | 统一命令、路径、校验、原子替换报告。主流程不依赖可被 `-O` 关闭的断言 |

## 三种索引

- `call` 是该轨迹里第几次模型回复。拒绝解析的回复也有编号。
- `step` 是第几次执行，用 `(task, step)` 关联观察和训练行。旧批次用单独的打包索引读取分数，不能拿打包索引加一代替执行步号。
- `line` 是冻结训练或验证 JSONL 的行号，从 1 开始。必须配合集合与文件 SHA-256 才能解释。没有打包的动作在复核页记为 0。

## 监督与评测

当前训练行将 `prompt` 和 `answer` 分开。前者含题意、工具定义、当时保留的可见历史、图片占位符和当前思考起始边界。后者含当步推理、结束标记、序列化工具调用和回复结束符。实际输入由模型处理器展开图片。历史回答、工具反馈和输入图片标签全部屏蔽，当前推理与动作参加损失。筛选时读取原行，既不拼接未来源码，也不把失败步从后继上下文里抹掉。

离线指标按原验证行上的相同词元比较。自主执行评测从空目录开始，另记解析、有效改动、预览、预览接受、提交和交片。两类指标及其适用范围见[评测说明](eval/README.md)。

## 边界与兼容

- [`video_pipeline/motion1000/view1k/`](video_pipeline/motion1000/view1k/README.md) 分开管理四工具任务清单、教师采样、完整交付、逐步审计、整条视频单序列训练和留出集评测。`episodes.py` 和 `encode_full.py` 对齐图像、词元和监督区间。`train_full.py` 每次更新等权使用两段视频，`eval_full.py` 重新加载适配器做配对比较。历史试验目录不接收新数据。
- `video_pipeline/pipeline/`、`renderer/` 保存分阶段生成和公共编译渲染逻辑，`python3 -m harness.run` 保留旧工具协议。旧架构细节在[早期设计](ARCHITECTURE.legacy.md)。
- `motion200/retrain_v3/` 和 `archive_cot_trial/` 记录已完成实验，内部脚本按原版本保存。新的选样规则只用于新视图和新的通用导出，历史手工打包脚本不会自动采用。
- 报告可由 `python3 -B video_pipeline verify` 刷新。训练、模型调用和渲染需要独立执行入口，离线命令不会触发。核验失败先查对应原件，不能通过修改留出表或跳过检查来恢复。
- 论文只从已核验汇总采集数字。独立排版包用快照生成宏和表格，不能替代原始实验复核。
