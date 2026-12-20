# 视频 Agent 的工具与训练记录

[整体架构](../../ARCHITECTURE.md) · [上下文计数](CONTEXT.md) · [轨迹复核](../motion200/posttraining/README.md) · [历史运行示例](README.legacy.md)

新短视频用 `python3 -m harness` 或 `harness.short`。该入口保留四个工具，单段文字任务采用精简规划说明。[本批次的验证记录](../motion1000/view1k/README.md)与历史实验分开。`harness.three` 保留历史三工具基线，`harness.four` 单独启用 [view 看图与读源码](../../docs/VIEW_TOOL.md)。两种入口使用不同的任务目录。只看已有轨迹时，在项目根目录执行 `python3 -B video_pipeline verify`，也可以直接打开[四工具实测回放](../../docs/view-demo/index.html)。

在 `video_pipeline/` 下用 `python3 -B -m harness.four --help` 或 `python3 -B -m harness.three --help` 查看参数。默认 15 步，自动检查、预览和交片规则相同。正式提交题目会调用配置的模型接口。

## 一轮交互

1. 环境从题目、画布尺寸、参考图和当前文件构造上下文，保留预算容许的最近历史，超出时整轮裁减。
2. 模型给出当步推理和工具调用。协议解析失败会消耗一次回复，重试不增加执行步号。执行前保存输入快照。
3. `write` 一次给出一批完整文件。`edit` 逐项精确替换，后项可匹配前项的结果。任一旧串零命中或多命中时整批不写入。相互重叠的匹配也计为多次命中。
4. 成功保存后自动检查计划、依赖、类型与画面。文件尚不齐时指出缺项。文件齐全后返回预览和诊断。模型可以根据反馈继续改。
5. 仅在四工具模式下可额外调用 `view({"frame": 45})` 查看当前版本的一帧，或 `view({"path": "src/Segment_1.tsx"})` 查看源码。每次单独调用占一步。观察不更新检查结论，结果进入下一次请求。
6. `finish` 必须单独调用。环境在干净目录重新构建、检查和渲染，报告最终结果。已提交、已渲染、已验收、内容正确四个状态分别记录。

模型可写 `video_plan.json`、`src/Shared.tsx`、`src/Segment_*.tsx`。实际画面由 React / TypeScript 场景生成，可用 HTML、SVG 和组件。模型不直接操作浏览器或 shell。代码执行仍需独立隔离环境。

## 判定某一步能否作为正例

| 回执或反馈 | 状态 | 新通用导出 |
|---|---|---|
| `error:`、重复动作标记 | 工具未执行成功或陷入循环 | 跳过目标 |
| `Saved` 后有 `FAILED:` | 文件改了，技术检查失败 | 跳过目标，保留修改后的工作区 |
| `verdict: REJECT` | 预览拒收 | 跳过目标 |
| `verdict: REVIEW` | 画面存在待核实的问题 | 暂缓目标 |
| 文件已保存但检查格式无法确认 | 依据不足 | 跳过目标 |
| 阶段通过且缺少其它文件 | 可继续构建 | 可作为局部动作候选 |
| `view` 得到图片或源码 | 观察成功，原有检查结论保持不变 | 核对版本及下一步收到的观察后，保留调用目标 |
| `verdict: ACCEPT` | 此版本通过预览 | 可作为预览通过候选 |
| 轨迹以成功提交结束 | 整体验收另查 `run_summary.json` | 只有干净、通过的整题才可导出 |

同一决策多个工具里只要有失败就按失败处理，警告也不能被后面的成功覆盖。导出逐步核对工具参数和执行记录。步骤丢失、顺序错乱或缺少有效的终止提交会停止导出。合格修复的输入仍保留之前的失败。`export_steps.py` 负责技术判定，训练与验证划分、共图隔离、长思考和人工复核在 `posttraining/` 另做。

## 如何读历史记录

- 先看 `run_summary.json` 的 `stop`、`accepted`、`final_verdict`、`model_calls` 和 `steps`。成片在 `out/final.mp4` 或 `out/review.mp4`。`content_verified` 需要人工确认。
- `trace/calls.jsonl` 保存模型回复，`trace/decisions/0001.json` 为第一次执行前的输入与当步目标，`trace/turns.json` 保存动作及返回内容，`trace/snaps/` 存当时可见的图片。
- 中断恢复优先使用原运行目录及匹配的参数。存在 `run_summary.json` 的任务默认跳过。恢复后必须核对日志、源码和工作区是否一致。不要用最终源码回填早期输入。
- Short 批次的推理软预算分别是规划 4,096、共享模块 1,024、片段 4,096、修复 768、提交 128 个 Token。合并动作取其中最大值。推理提示不会硬截断工具参数和代码。默认历史最多 4 步、输入最多 4 张图，参考图优先。

## 测试

在 `video_pipeline/` 运行 `python3 -B -m unittest discover -s harness -t .`，再运行 `python3 -B -m unittest discover -s tests -t .`。新测试包含反馈优先级、替换原子性、缺少记录时拒绝覆盖、保留失败上下文和已知文字的时长变化。

`HARNESS_RENDER_TEST=1 npm test` 还会用测试场景在临时目录运行两种协议的真实渲染与交片。模型请求由固定回复接管，不需要 API 密钥。单独复现四工具试跑可用 `HARNESS_RENDER_TEST=1 python3 -B -m unittest tests.test_view_render`。

正式执行时需准备依赖、模型接口和独立工作目录。无参默认模型及历史端口不能当作可用服务的证明。旧六工具协议仍由 `harness.run` 提供。历史示例中关闭思考的设置仅用于旧对照。
