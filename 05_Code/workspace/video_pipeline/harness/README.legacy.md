> 归档于 2026-12-19。以下是重构前的历史说明，保留原路径与实验背景。当前入口见同目录的 [README.md](README.md)。

# 三工具视频 Agent

在 `video_pipeline` 下运行 `python3 -m harness.three`。Agent 只用 `write`、`edit` 和 `finish`。编译、采样预览、检查和渲染由本地框架完成。分阶段 Pipeline 保留原有入口和验收逻辑。旧的六工具实验通过 `python3 -m harness.run` 启动。

## 跑一题

下例需要先在本地兼容接口加载对应模型。Qwen3.5 在本项目的 vLLM 环境使用 `--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3`。请把模型名、地址和输出目录换成当前实验的值。

```sh
python3 -m harness.three \
  --model qwen-agent-v2 --base-url http://127.0.0.1:31489/v1 \
  --prompt 'A small amber satellite completes an orbit around a blue planet.' \
  --width 1280 --height 720 --duration 6 --project-dir runs/orbit-off \
  --seed 42 --no-thinking
```

- 三工具入口默认模型为 `deepseek-flash`。本地 Qwen 实验请明确传入 `--model` 和 `--base-url`。Qwen 默认开启思考，加 `--no-thinking` 关闭。DeepSeek 紧凑模式默认 low，关闭思考后请求不会同时发送思考强度。
- 默认最多执行 15 步。无效回复计入调用次数和 token 用量，跳过执行。连续 3 次格式错误停止。网络故障另计。Qwen 默认每次最多输出 16,384 tokens，包含思考。默认总预算 49,152 tokens。开始前核对服务端容量。
- 三工具 Qwen 默认 `--repetition-penalty 1.10`，设为 `1.0` 可关闭。该默认值来自本项目的小规模重复生成对照。模型名以 qwen 开头时才发送此参数和可选的 `--seed`。比较思考开关时应使用相同权重、题目、预算、采样设置和独立目录。
- 批量运行用 `--tasks tasks.jsonl --batch-dir runs/check --parallel 1` 代替单题参数。每条记录需要唯一的 `task_id`、`prompt` 和 `canvas`，包含 width、height、fps、durationInFrames。提供图片时用 `assets` 和 `--assets-root`。
- `--max-images` 统一限制一次请求里的参考图和预览。默认 4 张，先保留全部参考图，再把其余位置分给最新预览。只剩一个位置时取中间帧，多个位置则覆盖首尾。设置小于参考图数量时会在推理前报错。
- 本地依赖包括项目的 Node 依赖、tsc、Remotion 浏览器、FFmpeg、ffprobe、Pillow、requests 和[上下文计数依赖](CONTEXT.md)。技术验收全程不调用第二个模型。

## 如何理解结果

先看 `run_summary.json`，再看视频和 `out/quality_gate.json`。

| 结果 | 含义 |
|---|---|
| `submitted` | 至少尝试过一次 finish，失败时仍可继续修改 |
| `rendered` | 本次复检成功渲染并保留了一份可解码的 MP4 |
| `accepted` | 主动提交且通过干净目录内的技术检查，成片为 `out/final.mp4` |
| `needs_review` | 存在待复核项，产物为 `out/review.mp4`，不作为通过样本自动导出 |
| `content_verified` | 自动流程始终置为 false。需对照题目核实主体、文字、运动方向、时序和画面质量 |
| `steps` 和 `model_calls` | 已执行的回复数和收到的模型回复数。一次回复可能包含多次工具调用，格式重试不会消耗执行步 |
| `steps_with_reasoning` | 执行步骤中收到非空思考字段的次数。设置开启无法保证模型每次都返回该字段 |
| `format_error_kinds`、`normalizations`、`failed_checks`、`loop_warnings` | 参数异常、安全归一化、失败反馈和循环警告的计数 |

验收只使用交付的计划、源码、任务配置和题目图片。框架会重新编译并运行 TypeScript、排版和 SVG 命名空间检查。采样帧和最终 MP4 都做可见性与运动检查。最终 MP4 另核对编码、分辨率、帧率、时长和实际解码帧数。每帧缩小至 160×90，任一通道变化超过 12 的像素达到 6 个时记录一次变化。静止或近乎纯色的整片会被拒绝。持续至少 2.5 秒且达到观测时长 60% 的停顿会标为待复核。极小幅动作、刻意留白和静态标题可能需要人工判断。

连续多帧有大量图形越界、主体被大幅裁切、变换后图层极大、引号内文案的大小写改变，或者单参数平移方向和变量命名冲突，都会提示人工复核。变量名只能提供线索。复杂镜头、文字内容、动作顺序和审美仍需对照片子检查。

三工具模式用完步数或格式失败后不会代为提交。旧成片在源码改变或重新验收时移入 `trace/withdrawn/`，避免当成当前交付。历史实验的文件不自动迁移。统计时以本次 `artifact` 指向的文件为准。使用旧版报表脚本时留意它们可能只认 `out/final.mp4`。

## 调试和续跑

模型返回后，先核对整个回复的工具名、嵌套参数、路径和字段类型。达到上限且 JSON 不完整时按截断处理。完整合法的参数即使刚好达到上限仍可执行。额外序列化的合法数组、少量无行为含义的元数据和已知重复闭合符可归一化，日志中保留原始回复。每次 write 或 edit 的 items 作为一个批次提交，任一替换不唯一时整批保持原状。

失败时给出局部原文和行号。类型错误会联合显示相关导入、定义和重复声明。运行期颜色插值失败会追溯到疑似调用。相同动作连续失败 3 次、同一错误持续 4 次，或者文件内容在两个版本之间交替时先提醒。连续重复失败 5 次、相同错误持续 6 次仍无改善，或交替到第 6 个版本时停止。

进程中断后用原命令继续。已写入检查点的正确回复可以恢复，包括调用日志只写了一半的情况。若待恢复文件在执行中途被外部修改，会保留改动并报告冲突。已产生 `run_summary.json` 的任务默认跳过。对模型服务断线并且没有产物的任务，在原命令加 `--retry-model-errors` 可从上个完成的步骤继续。其旧报告会保存到 `trace/interrupted-*.json`。已提交成功的任务、达到步数上限等情况仍会跳过。重新测评需使用新目录。

- `trace/calls.jsonl` 记录原始模型返回、错误分类、预算和时间，可能含长回复与思考内容。
- `trace/turns.json` 记录执行过的操作和反馈。工具协议错误通过短提示修正，残缺代码不进入后续历史。
- `trace/decisions/` 记录当时的真实输入和归一化目标。思考监督与导出方法见[上下文与数据](CONTEXT.md)。
- `trace/context.json` 存储模型、工具集、温度、思考开关、种子和输出限制。续跑会核对设置。

## 验证修复

```sh
python3 -m unittest discover -s harness -t . -b
HARNESS_RENDER_TEST=1 RENDER_CONCURRENCY=3 python3 -m unittest harness.test_render
python3 -m harness.replay motion200/retrain_v2
python3 -m harness.replay --training motion200/retrain_v3/data/agent_train.jsonl --expect-thinking on
```

第一条运行本地测试，真实渲染用例默认跳过。第二条使用固定工具回复，先生成错误 SVG，再精确编辑和提交，真实运行 tsc、Remotion 和 MP4 解码。第三条在存在 Motion200 原始资料时只读回放历史调用并检查旧视频，不请求推理服务。回放只能验证错误识别和样本兼容性，不能估算修复后的成片率。

最后一条在训练前检查三工具样本。检查范围包括工具参数、思考前缀、监督目标、结束标记、图片占位符数量。任一行不符合预期会以非零状态退出。无思考实验使用 `--expect-thinking off`。历史 V1、V2 的打包和评测脚本保留了原实验设置，其中包含关闭思考的逻辑。新实验从 [逐步监督导出](CONTEXT.md) 或独立的 V3 入口运行，避免直接沿用旧脚本。
