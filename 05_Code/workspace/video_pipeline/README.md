# 运行 MotionTaste

[返回项目首页](../README.md) · [架构与文件契约](../ARCHITECTURE.md) · [数据复核](motion200/posttraining/README.md) · [历史实验](motion200/README.md)

## 当前训练入口

[四阶段全量训练](../../../TRAINING.md) · [服务器逐条命令](../../../06_Experiments/SERVER_TASKS.md) · [训练脚本](../../README.md) · [GRPO](motion1000/rl/README.md)

在本目录运行 `python -m motion1000.training.sft --help` 查看前三阶段共用的参数。正式训练读取服务器上的冻结数据。下方旧批次的实验、论文与报告文件可能只在原工作区存在。

## 离线入口

以下命令从 `05_Code/workspace/` 执行。`python3 -B video_pipeline --help` 可查看当前列表。若已在本目录，等价写法是 `python3 -B . doctor` 等。

| 命令后缀 | 作用 | 何时使用 |
|---|---|---|
| `plan` | 打印[已确认的训练路线](../docs/POST_TRAINING.md) | 先确认阶段与边界 |
| `doctor` | 检查 Python 包、本地 Qwen 分词器、聊天模板、FFmpeg 及可选工具 | 换机器或核对依赖 |
| `catalog` | 核对全局任务、派生视图、素材和历史评测暴露 | 只看任务池 |
| `references` | 逐个解码 V2C 参考文件，比对画幅、文件哈希与时长 | 独立核对参考素材 |
| `audit` | 回放短思考轨迹，检查历史训练行及媒体，更新筛选、阶段索引和本地页面 | 常规数据复查 |
| `stages` | 校验原始数据及筛选索引，刷新各阶段候选统计 | 已有一致的审计报告 |
| `review` | 核验引用文件，重建 HTML | 只更新页面样式或交互 |
| `study` | 核对旧批次、两套 LoRA 和交叉评测，重算历史筛选对照与固定现场诊断 | 已有一致的审计与阶段统计 |
| `verify` | 依次完成 `audit`、阶段与网页更新、`study` | 推荐的完整复现路径 |

`audit` 和 `verify` 可加 `--decode`，从头解码所有短思考成片。默认核对文件摘要，复用匹配的完整解码证据。核验程序只在内存中应用文件修改，既不运行生成的 TSX，也不发出推理请求。`references` 单独生成参考素材报告。报告写入 [motion200/posttraining](motion200/posttraining/README.md)。如果单独的 `catalog` 更新了索引，先做完整 `verify` 再依赖其它报告。

## 环境和依赖

- Python 3.11+，本机使用 3.14。新环境可在虚拟环境中安装 [requirements.txt](requirements.txt)。已有本地依赖时无需重复安装。
- 系统需能找到 `ffmpeg` 与 `ffprobe`。训练模板核对还需 `.cache/qwen9/tokenizer.json` 和 `.cache/qwen9/chat_template.jinja`。要复现原实验，保留同版文件。不存在时 `doctor` 会指出缺项，不会自动下载模型。
- `verify` 需要[数据清单](../DATA_INVENTORY.md)中的完整本地工作区，包括历史训练文件、模型归档和多媒体证据。仅有代码时可先看已有报告、运行小型测试或单独编译[论文快照](../paper/BUILD.md)。
- Node 与 [package.json](package.json) 中的 Remotion 依赖用于实际执行场景。复算数据报告不需要安装渲染依赖。不要将 `.env`、接口凭据或原始调用记录发到公开仓库。

```sh
# 在项目根目录，按需为新环境安装 Python 依赖
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r video_pipeline/requirements.txt

# 在已有工作区只需以下两步
python3 -B video_pipeline doctor
python3 -B video_pipeline verify --decode
```

## 测试与维护

切换到 `video_pipeline/`，运行 `npm test`。等价 Python 命令如下。测试使用临时目录、合成记录和模拟调用，真实渲染测试默认跳过。

```sh
python3 -B -m unittest discover -s harness -t .
python3 -B -m unittest discover -s tests -t .
python3 -B -O -m unittest discover -s tests -t .
```

后训练逻辑在 `posttraining/`。旧版 `motion200/posttraining/{audit,build,media_check,selection}.py` 保留为兼容命令。复核页修改 `layout.html`、`review.css` 或 `review.js`，随后执行 `python3 -B . review`。不要直接改生成的 `index.html` 或 `mask.json`。报告摘要、题号、训练行和媒体证据必须能对上。

## 会调用模型的独立路径

[新批次](motion1000/view1k/README.md)用 `python3 -m harness` 的四工具短视频配置，每个视频用一条完整序列训练，按决策标记可监督的思考和动作。可以在[本地视频库](../reports/view1k_20261220/index.html)里逐步查看。`harness.three` 保留三工具基线，`harness.four` 可按需查看全片指定帧或当前源码。见[接口说明](harness/README.md)和[四工具实测回放](../docs/view-demo/index.html)。`pipeline/` 中的分阶段 Planner + Coder 作为旧对照保留，用法见[旧流水线](README.legacy.md)。批量生成、远端提交、训练和付费评分脚本均为独立入口，未接入上述离线命令。
