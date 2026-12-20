> 归档于 2026-12-19。以下是重构前的历史说明，保留原路径与实验背景。当前入口见同目录的 [README.md](README.md)。

# Video Pipeline

> **2026-12-11：新增 v2 流水线 `pipeline/run_v2.py`（规划 → Shared → 逐段 → 验收 → 修改 → 成片），格式与 Codex 造的训练数据一一对应；下面“v2”一节是现行做法，其后的 v1（逐镜头）内容保留作参考。**

## v2：规划 + Shared + 逐段（现行）

```bash
python3 -m pipeline.run_v2 --prompt "..." --project-dir project_x --width 1920 --height 1080 --duration 20 \
    --model qwen3.5-9b        # 也可 MiniMax-M4 / codex-gpt-6.2-sol
```

| 步骤 | 谁做 | 这次调用的输入 | 产物 / 检查 |
|---|---|---|---|
| 1 规划 | 模型 | `PLANNER_SYSTEM_PROMPT` + 需求、画布、时长 | `video_plan.json`（含 `design_notes`）；时长按比例纠正到目标；校验不过带报错重问 |
| 2 编译 | 代码 | — | `src/theme.ts`、`src/Root.tsx`、`src/LayoutProbe.tsx` |
| 3 Shared | 模型 | 规划 + theme.ts | `src/Shared.tsx`；导入规则 + 宽松类型检查，不过带报错重写 |
| 4 逐段 | 模型 | 规划 + theme.ts + Shared + 上一段 | `src/Segment_N.tsx`；同上 |
| 5 验收 | 代码 | — | 采样帧渲染 + 按渲染结果核对文字 + 排版检查 → accept / review / reject |
| 6 修改 | 模型 | 当前全部文件 + 验收结果 + 最多 4 张静帧 | 修改操作（JSON 列表，`[]` 表示不用改）；变差则撤回；默认最多 2 轮 |
| 7 成片 | 代码 | — | `out/final.mp4` |

- 每一步是独立调用，不累积对话历史；步骤之间靠文件传递。
- 提示词和校验都在 `pipeline/contract.py`，造数据的导出（`work/pipeline/contract_tools.py`）也调用它——**改提示词只改这一处**，训练和推理才一致。
- 类型检查只作提示：Codex 交的代码只保证能打包渲染，严格类型检查会误判，所以重试用完仍有类型错误时照样往下走，以渲染和验收为准。
- `--resume` 沿用已有的规划 / Shared / 各段；`--revise-rounds 0` 关闭修改。

## v1（逐镜头，旧）

### Lean v1.0 Planner + Coder Video Pipeline

精简自包含的 **一次调用的 Planner → Compiler → 逐镜头 Coder（Lint + `tsc` + 看帧修复）→ Remotion `<TransitionSeries>` 一次性渲染** 架构模板。流程按 Qwen3.5-9B 这类小模型的能力设计（每次调用只写一小块、数值和导入交给确定性代码），教师模型 MiniMax-M4 走同一套流程（已内置全部 `node_modules` 依赖，不依赖外部目录）。

## 目录结构

```
video_pipeline/
├── pipeline/
│   ├── run_v1.py         # 总控入口：规划 → 编译 → 写代码 → 渲染 → 检查
│   ├── batch_run.py      # 从提示词池批量运行并汇总
│   ├── planner_v1.py     # 第 1 步 规划：一次调用写出整份规划（全局设定 + 每个镜头的细节）
│   ├── compiler_v1.py    # 第 2 步 编译：规范化与确定性纠正规划，生成 theme.ts / layout.ts / GlobalStage.tsx
│   ├── shared_coder.py   # 第 3 步 写代码：共享组件；以及共用的静态检查和 tsc
│   ├── shot_coder.py     # 第 3 步 写代码：逐镜头初稿 → 修编译 → 看帧修复（审片 + 修改）
│   ├── preview.py        # 渲染镜头预览帧并量测（看帧修复用）
│   ├── layout_check.py   # 画面检查规则：文字交叠 / 被裁 / 过小 / 画面空，以及按渲染结果核对要求文字
│   ├── export_samples.py # 入选判定（accept / review / reject）+ 导出训练样本
│   ├── storyboard.py     # 把规划画成线框图，方便人看
│   └── llm.py            # 模型调用（MiniMax-M4 / 自建 vLLM 上的 qwen*）、用量统计、调用记录
├── renderer/
│   ├── render_final.mjs # Remotion 一次性合流渲染器（同一浏览器内先试渲染静帧，再渲染整片）
│   └── template/        # Remotion 入口模板（index.ts / style.css）
├── project_m4/          # 24 秒商业宣传片样例（final_m4.mp4）
├── project_long_60s/    # 60 秒 Transformer 教学长视频样例（final_60s.mp4）
└── node_modules/        # 自包含 Remotion + Chromium + Tailwind v4 + 离线字体依赖
```

## 快速运行

```bash
cd ~/data/video_pipeline

# 1. 从一句话提示词端到端生成（支持 15s 短片至 60s+ 长视频）
python3 -m pipeline.run_v1 \
  --prompt "用 60 秒讲清 Transformer 的核心工作原理" \
  --project-dir project_demo \
  --duration 60 \
  --model MiniMax-M4 \
  --max-attempts 2

# 2. 复用已有 VideoPlan IR JSON 跳过 Planner
python3 -m pipeline.run_v1 \
  --plan-json project_m4/video_plan_v1.json \
  --project-dir project_demo \
  --model MiniMax-M4 \
  --max-attempts 2

# 3. 断点续跑：沿用项目目录里的规划、共享组件和仍能通过 Lint + tsc 的章节段，只重做失败或规格变了的段
python3 -m pipeline.run_v1 --resume --project-dir project_demo --model MiniMax-M4

# 4. 带自己的图片素材（自动切到 I2V_asset，图片拷进 public/assets/ 并登记原始宽高）
python3 -m pipeline.run_v1 \
  --prompt "用 20 秒介绍我们的产品" \
  --asset embed_logo=./logo.png --asset ./screenshot.png \
  --project-dir project_demo
```

## 其他参数

| 参数 | 作用 |
|---|---|
| `--resume` | 断点续跑。每段在 `coder_report.json` 里记了输入指纹（规格、帧数、`theme.ts`、`SharedAssets.tsx`），指纹没变且仍通过双检才沿用 |
| `--asset [ROLE=]PATH` | 输入图片，可重复。不给且指定 `--task-mode I2V_asset` 时仍用内置演示 logo |
| `--workers N` | 已不起作用（全片镜头按顺序写），保留只为兼容旧命令 |
| `--no-smoke` | 跳过正式渲染前的静帧试渲染（排版检查也随之跳过） |
| `--review-rounds N` | 每个镜头看帧修复最多修改几次，默认 3；0 表示关闭 |
| `--max-attempts N` | 每个镜头通过 Lint + `tsc` 的最多尝试次数，默认 3；自建的小模型不花额度，建议 6 |
| `--model NAME` | `MiniMax-M4`（默认）或 `qwen3.5-9b`。`qwen*` 走自建服务，地址取环境变量 `LOCAL_LLM_BASE_URLS`（逗号分隔、按请求轮询，默认 `http://127.0.0.1:31064/v1,http://127.0.0.1:31067/v1`）；`LOCAL_LLM_THINKING=1` 打开思考 |
| `--no-vision` | 看帧修复时不发图片，只发量测结果（模型不支持看图时用） |
| `--check-only` | 只做试渲染和排版检查，不渲染整片；常与 `--resume` 连用，30 秒片约 15 秒 |
| `--render-repairs N` | 渲染阶段抛异常时最多回修几轮，默认 1；0 表示不回修 |

项目目录必须放在本目录下（`tsc` 和打包都从项目目录向上找 `node_modules`）。

## 每次运行的产物

| 文件 | 内容 |
|---|---|
| `video_plan_v1.json` | 规范化后的 VideoPlan IR |
| `coder_report.json` | 每段的尝试次数、是否截断、Lint / `tsc` 报错、行数、指纹、文案警告 |
| `trajectory/Shot_i_j/` | 每个镜头的全部过程：`draft_k.tsx` / `draft_k_reply.txt` / `draft_k_feedback.txt`（初稿与修编译），`round_k/`（该轮代码、静帧、量测、`judge.txt` 审片结论、`reply_n.txt` 修改），`review.json`，`record.json` |
| `src/Shot_i_j.tsx`、`src/Shared_*.tsx`、`src/layout.ts` | 镜头文件（文件头由流水线生成）、共享组件、各镜头元素的像素位置框 |
| `llm_calls/calls.jsonl`、`llm_calls/images/` | 每次成功的模型调用的完整输入输出（消息、回复、用量、所属镜头和轮次）；图片另存，记录里只留文件名。导出训练样本用 |
| `quality_gate.json` | 入选判定结果（运行 `python3 -m pipeline.export_samples` 后生成） |
| `out/smoke/frame_*.jpeg` | 每个 shot 中间一帧 + 每段末帧 + 每约 0.5 秒一帧（核对文字用）的半尺寸静帧 |
| `out/layout_probe.json` | 每个试渲染帧上量到的文字块原始数据（位置、不透明度、字号、被裁比例） |
| `out/layout_report.json` | 排版规则检查结果：每帧的度量、警告和所用阈值；`textAudit` 是每条要求文字的核对记录（出现帧数、最高不透明度、读得清的时长） |
| `out/render_report.json` | 渲染结果；失败时含阶段（`bundle` / `smoke` / `render`）、出错帧和报错 |
| `out/final.mp4`、`out/preview_strip.png` | 成片与 8 帧总览图 |
| `run_summary.json` | 各阶段耗时、token 用量、沿用与回修的段、警告 |

## 校验分层

1. **Planner（一次调用）**：一次写出整份规划——全局设定、章节段、每个镜头的位置框、文案、动效节拍、`end_state`。模型同时看到全片，才能做到同一个元素全片同名、位置前后衔接、时长按内容分配。提示词全部是英文。下一段沿用了上一段的元素时，段间转场由代码自动定为原地溶解（`continue`），不滑动。保持全片一致靠三条规则：同一个元素全片用同一个 `element_id`；反复出现的物体声明为共享组件，并在位置框条目里用 `component` 写明由哪个组件来画（镜头代码没用它会被静态检查打回）；主要物体的颜色可以在调色板里额外命名（如 `ring: #FF7A6B`），会写进 `THEME.palette`。共享组件按顺序写，后写的能看到先写的，保证叠在一起的图形坐标对得上。JSON 不合法、被截断、结构硬校验不过才打回；下面这些直接由代码纠正并记在规划里（`duration_autofix` / 每个镜头的 `layout_autofix`）：总时长偏离目标时按比例缩放各镜头时长；位置框写成两个角点、伸出画布、细到不足 2%；一个元素完全落在另一个里面（补 `inside`）；部分交叠（各让一半）；让不开的重合（记为叠放）；文字框按可读字号放不下它的文字时向空处扩大（可读下限：正文为画布短边的 2.4%，来源、坐标轴等小字 1.7%；每个文字区域算出的字号记在镜头的 `text_fit` 里）。
2. **共享组件**：每个组件单独一次调用、单独一个 `Shared_<名称>.tsx`，只许导入 React 和 `THEME`，不许调用动画函数。某个组件几次都没过就放弃它，镜头自己画。
3. **逐镜头 Coder**：全片所有镜头按顺序写。每个镜头都能看到它前一个镜头的代码和位置框（段的第一个镜头看到的是上一段最后一镜），并能复用前面所有镜头导出的子组件。
   - **文件头固定**：模型不写 `import`。导入、`BOX`（本镜头位置框）、`PREV_BOX`（上一镜位置框）由流水线拼在前面；模型写的 `import` 和 CSS `transition` 会被自动去掉。
   - **提示词**里给出全部可用名字、一段示例代码，以及按位置框和文字长度算好的建议字号（允许折行：一行放不下时按多行估算，而不是把字缩小）。
   - **编译报错按行修**：报错整理成“第几行 + 该行代码 + 报错”，模型用 `<edit start end>` 只改那几行；改完报错更多就撤回；连续两次修不好重新起稿。每次调用只带任务、当前文件和最近一次的问题，不累积历史。
   - **静态检查**除原有禁用写法外，还拦截提前 `return` 之后或条件表达式里调用 Hook（单帧预览不报错，整片渲染会崩）。
   - 行数目标 380，超过 650 才打回；380～650 收下并在记录里标 `overBudget`。
4. **看帧修复（每个镜头，默认最多修改 3 次；审片说没问题就立刻停，不改）**：渲染本镜头 2～4 帧并量测，然后分两步：
   - **审片**：只给规格、画面和量测，不给代码；回复 `<ok/>` 或最多 3 条 `<issue>`。
   - **修改**：有问题时才带着问题清单和带行号的代码去改。
   - **修改的应用**：先按模型给的行号原样应用；编译不过时，按替换内容的首尾行在附近对齐行号再试（不调用模型；语法错误比类型错误权重高）。仍不过且修改已应用上时，保留这次修改，把改完的文件带行号和报错交回模型只修报错处（一次）；修改根本应用不上时才让模型重给。
   - 改过之后再审时，把上一次提出的问题一并交给审片，只确认它们是否解决；解决了就停，不换一批新细节来挑。拿不准算不算问题时按没问题处理。
   - 用完修改次数后只做一次不调用模型的复检（渲染不抛异常、量测警告没变多），结局记为 `edited`。修改这一步不附图。
   - 早先默认 2 轮时的数据：4 次教师运行的 29 个镜头里，以“没问题”结束的都在 2 次修改以内，改到第 3 次的 2 个镜头最后都没通过。
   - 停止规则：审片回复 `<ok/>`；改完量测警告变多则撤回并停；问题数连续两轮不减则停（`no_progress`）；复渲抛异常则退回上一版。量测到文字交叠、被裁，或要求文字没上屏 / 始终不清楚 / 停留太短时，即使审片说没问题也按有问题处理。
5. **段内拼接**是确定性的：`Segment_N.tsx` 由流水线生成，相邻镜头 8 帧交叉淡入。
6. **渲染前试渲染**：整片渲染前，在同一个浏览器里每个 shot 抽一帧渲染静帧。只认组件真实抛出的异常，不做画面判断。出错的帧定位到章节段，带报错交给 Coder 回修后重渲。
7. **排版规则检查（只记警告，不打回）**：在试渲染帧上量文字块并分析静帧像素，规则在 `pipeline/layout_check.py`。
   - `text_overlap`：稳定帧上两块文字交叠超过三成；
   - `text_ghost_at_shot_change`：换镜后第 8 / 20 / 32 帧里连续两帧新旧文字交叠（单帧交叠是正常的交叉淡入）；
   - `text_clipped`：文字被容器裁掉或伸出画布四成以上；
   - `text_too_small`：字号小于 16px；
   - `content_sparse` / `empty_frame`：静帧里有内容的网格不到两成 / 完全没有前景。

   - `required_text_missing` / `required_text_faint` / `required_text_too_brief`：按渲染结果核对规格里的每条要求文字——每个镜头每约 0.5 秒采一帧（最多 10 帧，只量测、不发给模型），在量到的文字节点里找这条文字（忽略空白和大小写，允许被拆成相邻几个节点）。从没上屏、始终没有清楚显示（不透明度不到 0.8 或被裁）、清楚显示的时长不到 `min_read_s` 的 75% 时分别报这三条；字号低于可读下限的九成时报 `required_text_too_small`。它取代了原来“在源码里找这段文字”的检查（那个检查在文字被拆开渲染时会误报）。

   调了阈值后不用重新渲染：`python3 -m pipeline.layout_check <项目目录>` 直接对已有数据重算。
   已知误报：居中大标题式的开场镜头会被报 `content_sparse`。阈值只在 5 条成片上对过，属于初值。

## 入选判定与训练样本导出

```bash
# 只做入选判定：给项目目录或批次目录，逐条打印并写 quality_gate.json
python3 -m pipeline.export_samples batch_pilot3_en_pershot_20261210

# 判定并导出训练样本（默认只要 accept；--include-review 时连 review 档一起导出，样本里带档位）
python3 -m pipeline.export_samples batch_xxx --out samples_xxx
```

判定规则（初值，见 `pipeline/export_samples.py` 里的常量，尚未在足够多的成片上与人工判断对照）：

- **reject**：没渲染出成片，或任一镜头有硬缺陷（文字交叠、被裁、换镜重影、空帧、要求文字没上屏或始终不清楚、代码没过编译）。
- **review**：没有硬缺陷，但有软信号——字小、画面空、文字停留短；以“没问题”结束看帧修复的镜头不到六成；整片渲染回修过；成片时长偏离任务要求一成以上。
- **accept**：以上都没有。量测查不出构图和美观问题，accept 只表示没有量得出的缺陷。

样本按镜头入选：规划样本要求整片入选；写代码样本只要该镜头入选。`coder_draft` 的目标是该镜头**最终留用的代码**（经过修编译和看帧修复之后的版本），输入是最初的任务消息——让学生模型学会一次写到位。只有带 `llm_calls/` 的运行才能导出（2026-12-10 之后的运行）。

## 实测（2026-12-10，同一条 30 秒哈希表提示词）

| 配置 | 结果 | 耗时 | 用量 |
|---|---|---|---|
| MiniMax-M4 写代码（沿用教师规划，9 镜） | 9/9 通过编译，6 个镜头审片以 `<ok/>` 结束，整片排版警告 1 条 | 659s | 输入 36.3 万 / 输出 13.8 万 token（50 次调用） |
| Qwen3.5-9B 写代码（沿用教师规划，9 镜） | 9/9 通过编译，5 个以 `<ok/>` 结束，整片排版警告 28 条 | 约 520s（含一次续跑） | 自建服务 |
| Qwen3.5-9B 规划 + 写代码（3 段 3 镜） | 规划一次通过，3/3 通过编译，成片渲染成功 | 264s | 自建服务 |

9B 已能稳定走完全流程，但画面质量（构图、元素位置、镜头间一致性）明显不如教师模型，审片判断也偏宽松——这两项留给训练解决。项目目录分别是 `project_minimax_coder_fixedheader_hashtable_30s/`、`project_qwen9b_coder_teacherplan_hashtable_30s_judgefix/`、`project_qwen9b_e2e_hashtable_30s/`。

9B 服务的启动脚本在服务器 `~/motiontaste/serve/serve_qwen9b_pipeline.sh <gpu> <port>`；本机用 `ssh -N -L 31064:127.0.0.1:31064 -L 31067:127.0.0.1:31067 ...` 把端口转过来。
