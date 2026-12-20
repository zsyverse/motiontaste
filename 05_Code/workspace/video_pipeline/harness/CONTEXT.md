# 短历史推理及逐步监督

在 video_pipeline 目录运行。新任务默认保留最近 4 步，输入和本轮输出合计预算 49,152 tokens。DeepSeek 默认 low，Qwen 默认开启思考。三工具与四工具模式的使用方法见 [README](README.md)。设置 --context-budget 0 可关闭长度估算和自动导出，三工具与四工具模式仍保留参数检查、工作区摘要和决策快照。

本机已配置分词器。在新环境部署时，安装 tokenizers、jinja2、Pillow 和项目原有依赖，将 Qwen/Qwen3.5-9B 的 tokenizer.json 和 chat_template.jinja 放到 .cache/qwen9/。分词器只用于本地计数，不需要模型权重。

```sh
python3 -m harness.run --model deepseek-flash --tasks tasks.jsonl --batch-dir new_batch
python3 -m harness.export_steps new_batch/TASK_ID --budget 32768
python3 -m harness.export_steps new_batch/TASK_ID --qwen-pairs --thinking source --budget 49152
python3 -m unittest discover -s harness -t . -b
```

- 始终保留原始任务。用成功写入及修改过的文件、分镜和最近检查结果构建记忆。编辑后的旧检查会标为需要重检。
- 按完整工具交互回退，通常优先为回复预留最多 16,384 tokens，另留 512 tokens 余量。三工具和四工具的 Qwen 开启思考时，优先预留单次上限与总预算的 75% 两者中较小值。每次按剩余预算设置 max_tokens。教师端分词与 Qwen 不同，图像采用合并后每格 32 像素估算，因此生成时的预算是软限制。
- 四工具模式下，`view` 单独占一步。最新一条观察的调用和返回必须一起保留，图片优先占用参考图之后的剩余槽位。无法保留时报告上下文不足。观察不会覆盖最近一次检查。导出时核对成功观察和下一步输入。
- trace/decisions/ 记录请求快照与目标。trace/agent.json 继续存完整轨迹。trace/steps.jsonl 只为验收通过且无排除项的任务生成。手动导出写入 steps_预算.jsonl。超限步骤不截断，清单在同名 .stats.json。旧版干净轨迹可按原设置回放，标记为 legacy_replay。
- 每行 messages 只含模型输入，target 是当前 assistant 回复，tools 为工具定义。图片 file 相对 trace/，复制样本时保留 snaps/。按 task 分组切分训练集和验证集，基准测试题留在评测集。
- 训练端应对 messages 和 tools 套用 Qwen 模板，使用 add_generation_prompt=True 得到前缀。对 messages + [target] 使用 add_generation_prompt=False 得到完整序列。按实际视觉处理器展开图片后，在补齐前调用 harness.export_steps.target_labels(prompt_ids, full_ids, budget) 检查长度并屏蔽前缀，补齐时对 padding 置 labels=-100，只监督当前回复。loss_on 是标记，不能直接交给默认全序列训练器。训练前需按训练端最终长度再次过滤。

## 思考字段与监督边界

- 采集时 `--thinking` 或 `--no-thinking` 控制请求。真实回复里的 reasoning_content 或 reasoning 保存到当前决策。返回正文以完整的 `<think>…</think>` 开头时也会分离。三工具和四工具的 Qwen 后续请求保留历史动作、正文和工具反馈，去掉旧思考。原始返回仍可在本地调用日志核对。
- `--qwen-pairs` 输出 `trace/qwen_模式_预算.jsonl`，附带相对 trace 目录的图片路径。默认 `--thinking source` 沿用采集设置。采集开启思考而当步缺失思考时，source 模式会跳过该步并记入统计。显式 `on` 要求每条保留的目标都含非空思考，缺失时停止导出并保留已有文件。显式 `off` 使用空思考前缀，仅监督随后正文与动作。旧训练包保持原状。
- 开启思考时，输入在 `<think>` 后的换行处结束，答案从该次教师记录的思考正文开始，直到工具调用和结束标记。导出会核对模板前缀、图像占位符数量和完整性。统计文件中的 source_thinking、thinking 与 targets_with_reasoning 分别代表采集开关、导出开关、含思考的目标数。
- `--budget` 过滤的是整条决策。超长记录会被跳过，目标不会从中间切断。训练前先核对 over_budget 和逐题文件覆盖，再检查实际视觉处理器展开后的长度。自动检查仅确认技术交付，入选高质量数据前仍须核实题意。
- 工具明确返回 `error:` 的步骤从监督目标剔除，包括混合多个动作且部分失败的步骤。失败历史保留在后续决策的输入里。已保存但未通过检查的代码可以作为修复轨迹的一部分。统计中的 omitted 会列出被跳过的步号和原因。
- 开训前对实际 JSONL 运行 `python3 -m harness.replay --training <文件路径> --expect-thinking on`。这条命令直接检查序列化后的前缀和答案，即使训练脚本参数被改动也能发现数据边界不符。原来的 `motion200/pack.py` 在 wrap 中移除思考并使用关闭思考的模板，保留该文件用于复现旧实验。
