> 归档于 2026-12-19。以下是重构前的历史说明，保留原路径与实验背景。当前入口见同目录的 [README.md](README.md)。

# Motion200 短思考批次

## 2026-12-19 最终结果

[本地对照报告](comparison.html)　[离线评测包](Motion200-evaluation.zip)　[旧数据 LoRA](Qwen3.5-9B-Motion200-CoT-archive-LoRA.zip)　[短思考 LoRA](Qwen3.5-9B-Motion200-CoT-short-LoRA.zip)

DeepSeek 教师数据已生成 200 题，其中 190 题产出视频，185 题通过技术验收。新模型从其中的 166 题学习，另 19 题验证。旧模型单独使用 177 题训练和 20 题验证。两批均在 3 张 A100 上完成一轮带思考与工具调用监督的 BF16 LoRA 训练。

| 模型 | 旧验证轨迹 NLL | 新验证轨迹 NLL | 可解析回复 | 有检查预览 | 最终提交 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 1.0763 | 1.0259 | 18/37 | 1/4 | 0/4 |
| 旧数据 LoRA | 0.9075 | 0.8577 | 52/61 | 1/4 | 0/4 |
| 新数据 LoRA | 0.9291 | 0.8568 | 60/66 | 1/4 | 0/4 |

三组均跑完相同的四道独立题，未发生模型服务错误。每题只测一个随机种子，最多 15 步。12 次中没有一次通过预览或调用 finish，未生成最终 MP4。新模型到首次规划编译通过共用 13,475 个思考 Token，旧模型用 51,128 个。实际成片能力能否提升仍待更多测试。离线包保留 164 次回复、130 步上下文和 52 张检查帧，解压后直接打开 comparison.html。三项评测服务均已停止，分配由原有 Slurm 作业管理。

## 数据与流程

此目录保留原始题目和脚本。新生成从空目录开始，全部 200 题独立生成，包含原先的 5 道试点题。旧视频、轨迹、训练集、模型和实验报告保存在 [旧批次](../archive_motion200_20261218/)，不混入新批次。

三工具 DeepSeek low 默认启用分步骤短思考提示。实验对照脚本使用独立配置。

## 2026-12-18 规划预算实验

[进度](progress.json) 保留最近一次任务状态。[生成日志](generate.log) 记录每步进度，[后续任务日志](follow.log) 记录连接、打包和训练状态。后台进程号保存在 generate.pid 和 follow.pid。

- generate.py 启动首批 10 题，余下 190 题由 stream_short.py 使用 8 个并发工作线程滚动执行，不重复提交首批题目。DeepSeek Flash low 开启思考，规划 4096、共享组件 1024、动画实现 4096、修复 768、提交 128 均为软预算。连续格式错误可能导致失败。
- retrain_v3/prepare_short.py 按 holdout.json 固定的 20 道题留出验证，其余 180 道为训练候选。只打包技术验收通过的任务。失败调用和缺失思考、超长的步骤不作监督，保留修复成功的动作。data/skipped.json 和 data/reasoning.json 记录筛选原因和分阶段思考长度。
- retrain_v3/follow_short.py 在 200 题结束后打包，使用 SSH 别名 lovelace 同步到 $HOME/motiontaste/motion200_short_1218_222945。同步只包括本批数据、训练脚本和评估脚本。原训练机已停用。连接中断后自动重试，打包后最多等约 24 小时。
- 原排队的单卡试跑已取消。首批 7 条轨迹已在用户提供的 3 张 A100 80 GB 上完成 BF16 LoRA 前向、反向和 Gloo 梯度汇总检查。正式训练优先使用 8696425、8695722、8684353 内的独立 Slurm 步骤。维持有效批量 3，单卡备用路径累积梯度，支持从最近的三卡检查点恢复。每 10 次更新存盘一次。训练成功后在仍有效的分配里启动单卡评测。若生成结束时三个分配均已结束，则回到独立排队的 lovelace.sbatch 和 eval_lovelace.sbatch。
- retrain_v3/results/agent/metrics.json 给出同一验证集训练前后的 NLL。eval_lovelace.sbatch 和 paired_short.py 在另外 4 道独立题上分别运行基座、旧适配器与新适配器，技术结果写入 retrain_v3/comparison.json。各题工作区和轨迹保存在 retrain_v3/paired。

本轮监督覆盖当步思考正文到工具调用结束。训练前逐行检查分词后的思考边界与工具调用，空思考目标无法通过检查。输入和历史不计入损失。supervision.json 记录训练与验证集中两段实际监督长度。验证集在更新权重前和最后一步后各测一次，cot_nll 为思考正文段损失，post_cot_nll 包含思考结束标记、可选说明、工具调用和结束符。

独立排队时成片对照评测和训练同时向 Slurm 提交，依赖 afterok，训练成功才可调度。单卡评测还需等待资源。对照使用相同题目和采样参数，comparison.json 记录每题的思考用量、工具错误、渲染和验收结果。

## 独立模型与评测

[三组评测报告](comparison.html) 按本地评测记录生成，直接在浏览器中打开即可查看。旧批次全部 359 步、验证和权重保存完成后，新批次才能开始更新参数。两批分别从同一 Qwen3.5-9B 原始基座开始，训练目录、优化器断点及适配器分开存放。旧批次使用 archive_cot_trial，短思考批次使用 retrain_v3。服务器目录分别为 $HOME/motiontaste/motion200_cot_v3_1218 和 $HOME/motiontaste/motion200_short_1218_222945，两者的适配器均在各自的 results/agent/adapter 中。

每批先比较本批验证集上的基座与 LoRA。两批内容、筛选和历史上下文等有差异，不直接用两套验证集的绝对 NLL 给模型排名。成片评测使用互不重叠的四道保留题。三组使用同一套提示、采样设置和步数上限。qwen-base 不加载适配器，qwen-archive 只选旧适配器，qwen-short 只选新适配器。测试输出按模型和题号独立保存，技术检查仅衡量可交付性。

## 两套模型和本次评测的核对方法

- 旧轨迹模型保存在 [旧适配器目录](archive_cot_trial/results/agent/adapter/)，[可移植压缩包](Qwen3.5-9B-Motion200-CoT-archive-LoRA.zip) 只含此适配器和核验信息。新轨迹模型对应 [新适配器目录](retrain_v3/results/agent/adapter/) 与 [独立压缩包](Qwen3.5-9B-Motion200-CoT-short-LoRA.zip)。加载时用 Qwen/Qwen3.5-9B 加上所选的一套适配器。两包没有合并，均未包含基座。
- 两次参数更新从第 0 步各自开始。旧批次完成 359 步后，新批次才开始 271 步更新。新进程曾提前预载原始基座。逐步数据在两套 results/agent/training_steps.jsonl 和 [训练记录 CSV](retrain_v3/training_steps.csv)。GPU 训练使用非量化 BF16 基座和全精度 LoRA 参数。训练时长只计更新阶段，另列数据就绪至最后验证的用时。
- 每一条训练记录包含当步的思考和工具目标。思考正文长度按单独分词计算，supervision.json 中的思考标签长度按结束标记所在的位置计算，因此训练总数比单独统计正文多一个边界 Token 每步。损失统计以后者为准。每道题由多个步骤构成，同题的所有步骤在同一划分中。
- 交叉打分在两批固定轨迹上分别比较原始基座、旧 LoRA 和新 LoRA。每批已保存的基座及本批模型分数与另一套模型重新计算的逐步结果对齐。交叉推理前，重新计算本批最短和最长验证样本作为核对。详见 [交叉分数](retrain_v3/cross_scores.json) 和 [逐题表格](retrain_v3/cross_per_video.csv)。共同的 19 道验证题另按每种参考答案各占一半、每题等权汇总。
- 成片结果在 retrain_v3/paired/模型名/题号/。同一组四道题对三个模型全部开放思考。提示采用三工具短思考版本，历史保留 4 步，上下文 98,304，最多输出 49,152，单题最多 15 步，温度 0.4，top_p 0.95，重复惩罚 1.10，随机种子 1217。模型服务使用 vLLM 0.18.0，单卡推理。serve_qwen35.py 只在本项目进程内将 GDN 的四段基础投影视为 QKV、Z 两段 LoRA 输出，并核验每套权重的 200 个非零投影。三张卡上同一模型的单 Token 探测首选一致，部分较低排名的概率有浮动，不能保证逐 Token 复现。
- 技术验收按 run_summary.json 的 accepted 及 final_verdict 统计。出现预览帧只表示执行到了画面检查。未交付时，网页可以显示最后一组可用的检查帧，用于定位问题，不计作成片。计入格式错误和重试的全部调用，另列格式正确回复的推理开销。原始轨迹保留在各题 trace/，网页的 [逐步摘要](retrain_v3/action_ledger.json) 只记录计数、动作、文件和反馈类别。
- 修复诊断从基座最终中断的三个纯文本状态出发。每个状态复制三份，给三套模型相同的请求和工作区，每个模型仅有一次修改机会，回复上限 4,096。核对的是当前阶段的编译或类型检查。结果写入 [repair_probe.json](retrain_v3/repair_probe.json)，与主评测分开。另有单 Token 换行诊断，只比较下一词排名，不执行工具。两者都是对基座失败案例的事后检查。
- [修改回放](retrain_v3/edit_audit.json) 在内存中按事务顺序重建全部 98 次已保存的写入及修改，逐次核验文件哈希。新模型 33 次 edit 中只有 13 次写入成功。[重复检查](retrain_v3/repetition_audit.json) 在已保存的参数中找到三次触及上限的重复生成。两项检查均为事后分析，没有改动模型输出或评测分数。
- 生成、训练和推理使用不同入口。若只需恢复评测，使用已启动的独立模型服务与 retrain_v3/resume_eval.py，传入经 Slurm 核对的算力步骤编号。已有结果会跳过。切勿为了重建静态报告重新提交生成或训练作业。

在本目录内重建本地统计和网页可使用以下命令。依赖项目已有分词器和 FFmpeg，交叉复核还需要保留归档批次的验证图片。下列命令不提交推理请求。

```bash
cd retrain_v3
python3 training_audit.py
python3 validation_audit.py
python3 check_cross.py
python3 trajectory_audit.py
python3 planning_audit.py
python3 repetition_audit.py
python3 edit_audit.py
python3 video_audit.py
python3 comparison_report.py
python3 bundle_report.py
```
