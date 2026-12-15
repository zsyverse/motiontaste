# SFT 数据格式说明

更新：2026-12-12。对应数据：`batch_codex_astra_sft2k_20261211`（教师模型 gpt-6.3-astra）。
文中的数字来自本机已导出的 50 条视频、310 个样本。

## 1. 总览

一条视频由 Codex 做一次：它在 Remotion 工作区里自由构思、写代码、渲染静帧自查、修改，最后交付三类文件：

| 交付文件 | 内容 |
|---|---|
| `video_plan.json` | 整条视频的规划：设计说明、配色字体、共用组件、每段每个镜头的画面和文字 |
| `src/Shared.tsx` | 多个段落共用的组件和动画工具函数 |
| `src/Segment_<N>.tsx` | 每段一个文件，导出 `SegmentScene`，实现该段的全部镜头 |

同一次运行导出**两种格式**的训练样本：

| 格式 | 样本类型 | 一个样本是什么 | 对应的推理方式 |
|---|---|---|---|
| **pipeline 格式**（分阶段） | `plan`、`shared`、`segment`、`revise` | 一步的输入 → 这一步的输出，3 条消息，彼此独立 | `video_pipeline/pipeline/run_v2.py` |
| **agent 格式**（智能体轨迹） | `agent` | 一整段带工具调用的多轮对话，从接到任务到提交 | `video_pipeline/harness/run.py` |

两种格式来自同一份最终文件，区别在于怎么切：pipeline 格式只取每一步的"标准答案"，agent 格式保留做的过程（写、检查、看图、改）。

每条视频的样本数：`plan` 1 个、`shared` 1 个、`segment` 每段 1 个、`revise` 0–4 个、`agent` 0–1 个，平均约 6 个。

## 2. 文件

| 文件 | 一行是什么 | 用途 |
|---|---|---|
| `samples.jsonl` | 一个样本 | 直接混训 |
| `samples_by_video.jsonl` | 一条视频（含它的全部样本） | 按视频划分训练 / 验证集 |

`samples_by_video.jsonl` 的一行：

```json
{
  "task": "pp-v1-0010rvwh",
  "batch": "batch_codex_astra_sft2k_20261211",
  "verdict": "accept",
  "teacher": "codex gpt-6.3-astra (free-form, delivered in data format)",
  "prompt": "Give me a Russian avant-garde permit counter: slam \"DENIED\" onto ...",
  "canvas": {"width": 1920, "height": 1080, "fps": 30, "duration_s": 4.0},
  "samples": [ {样本}, {样本}, ... ]
}
```

每个样本的公共字段：

| 字段 | 含义 |
|---|---|
| `task` | 题目 id，同一条视频的样本相同 |
| `batch` | 批次名 |
| `verdict` | 这条视频的验收结果；默认只导出 `accept` |
| `type` | `plan` / `shared` / `segment` / `revise` / `agent` |
| `messages` | 对话，OpenAI 格式，Qwen3.5 的对话模板可以直接用 |
| `tools` | 只有 `agent` 有：工具定义 |
| `segment` | 只有 `segment` 有：段 id，如 `seg_1` |
| `trigger` | 只有 `revise` 有：`{"images": 看了几张图, "audit_issue": 验收是否报了问题}` |

消息里的约定：
- **说明文字放在 `reasoning_content`**，Qwen3.5 的模板会把它渲染成 `<think>…</think>`。这是 Codex 按任务要求写出来的说明，不是它内部的推理。
- **图片内嵌**：`{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`。
- **工具调用的参数是对象**，不是 JSON 字符串：`{"type": "function", "function": {"name": "...", "arguments": {...}}}`。
- **已去隐私**：本机路径改成工作区内的相对路径，用户名换成 `user`。

## 3. pipeline 格式

四类样本都是 3 条消息：`system`、`user`、`assistant`。每一步只给这一步需要的输入，不带对话历史。

```
题目 ──► plan ──► video_plan.json ──(编译)──► src/theme.ts
                        │                        │
                        ├────────► shared ──► src/Shared.tsx
                        │                        │
                        └────────► segment ×N ──► src/Segment_N.tsx（第 N 段还能看到第 N-1 段的代码）
                                                 │
                                   渲染静帧 + 验收
                                                 │
                                   revise ──► 修改操作列表，或者 []
```

`src/theme.ts` 不是模型写的：编译步骤从规划的 `design_tokens` 生成它，里面是 `THEME`（配色、字体）和 `CANVAS`。

### 3.1 `plan`：题目 → 规划

| 消息 | 内容 |
|---|---|
| system | 规划提示词（`PLANNER_SYSTEM_PROMPT`，约 7400 字符）：规划的 JSON 格式和规则 |
| user | 画布、语言要求和题目原文，各部分用方括号标签分开 |
| assistant | 一个 JSON：`video_plan.json` 的内容。没有 `reasoning_content`，思考写在 JSON 的第一个字段 `design_notes` 里 |

user 消息的结构：

```
[Task Mode] T2V
[Canvas] 1920x1080 (16:9 landscape), 30fps, target_duration_s: approx ~4s (...)
[Language] On-screen copy (required_texts) must be in the same language as the [User Prompt] ...
[Input Media Assets] ...
[Audio Cues] ...
[User Prompt] Give me a Russian avant-garde permit counter: ...
```

规划 JSON 的结构：

```
version
design_notes            60–150 词：视觉构思、为什么这样分段分镜、每段要让观众看懂什么
meta_canvas             width, height, aspect_ratio, fps, task_mode
design_tokens
  theme_name
  palette               bg, surface, border, text_primary, text_muted, accent, shadow（可以加自己命名的颜色）
  typography            font_title, font_body, title_body_scale
  motion_personality    preset, spring_config {damping, stiffness, mass}
  safe_margin_ratio
shared_assets
  global_stage          backdrop_style, backdrop_motion, persistent_hud
  media_assets          []（纯文字题目为空）
  reusable_components   [{component_name, purpose, props_spec, visual_spec}]   ← Shared.tsx 要实现的组件
  audio_cues
segments                [
  segment_id            "seg_1"
  chapter_goal
  uses_media, uses_components
  transition_out        {type, duration_frames}
  shots                 [
    narrative_role      如 "hook"
    duration_s          所有镜头的时长加起来必须等于目标时长
    visual_blueprint    这个镜头画面的文字描述
    layout              [{element_id, what, placement, inside, component}]   位置用文字描述，没有坐标框
    required_texts      [{role, text, min_read_s, region}]                  每个镜头最多 10 条
    motion_beats        [{shot_time_s: [起, 止], action}]
    end_state           [镜头结束时画面上应该是什么]
  ]
]
```

一个镜头的例子（节选）：

```json
{
  "narrative_role": "hook",
  "duration_s": 1.9,
  "visual_blueprint": "Look almost straight down on a long cream permit rising slightly to the right. ...",
  "layout": [{"element_id": "poster", "what": "Grainy buff stock with red and black industrial print.",
              "placement": "Full frame, visible around the edges of the permit.", "inside": null, "component": "PrintStage"}],
  "required_texts": [{"role": "headline", "text": "Quill Yard: 8 permit denials", "min_read_s": 1.5, "region": "branch"}],
  "motion_beats": [{"shot_time_s": [0, 0.5], "action": "Push in gently as eight red slashes snap onto the header from left to right."}],
  "end_state": ["The Quill Yard line is above the DENIED impression."]
}
```

`required_texts` 只列观众当作文字来读的内容（标题、标签、题目点名的数值）。数组、表格、坐标轴上的数字写在 `layout` 里，不列进来。验收按这个列表检查每条文字是否出现、是否清楚、显示时间够不够。

### 3.2 `shared`：规划 → `src/Shared.tsx`

| 消息 | 内容 |
|---|---|
| system | `SHARED_SYSTEM`：写共用组件；只能导入包和 `./theme`；一切由帧号驱动；只输出文件 |
| user | `[Video plan]`（规划 JSON）+ `[src/theme.ts]`（编译生成的主题）+ `Write src/Shared.tsx.` |
| assistant | `Shared.tsx` 的完整代码。没有 `reasoning_content` |

### 3.3 `segment`：规划 + 主题 + Shared + 上一段 → `src/Segment_<N>.tsx`

| 消息 | 内容 |
|---|---|
| system | `SEGMENT_SYSTEM`：写一段；导出 `SegmentScene`；第 0 帧是本段开始；画满整帧；`required_texts` 逐字出现且可读；可导入包、`./theme`、`./Shared` 和上一段 |
| user | `[Video plan]` + `[src/theme.ts]` + `[src/Shared.tsx]` +（第 2 段起）`[src/Segment_<N-1>.tsx (previous segment)]` + 最后一句指明写哪一段 |
| assistant | 这一段的完整代码。没有 `reasoning_content` |

user 消息的最后一句形如：``Write src/Segment_2.tsx for `seg_2` (6.0 s, 180 frames).``

第 N 段的样本里带着第 N-1 段的代码，所以样本之间可以随意打乱，不需要按顺序训练。

### 3.4 `revise`：当前文件 + 静帧 + 验收结果 → 修改操作

| 消息 | 内容 |
|---|---|
| system | `REVISE_SYSTEM`：看静帧和验收，输出一个操作列表；不用改就输出 `[]` |
| user | 一段文字 + 最多 4 张静帧图。文字是 `[Current files]`（全部交付文件，每个文件前有 `[路径]` 标签）+ `[Latest audit output]`（验收输出，没跑过则是 `(not run)`）|
| assistant | `reasoning_content`：诊断，哪一帧、哪个元素有什么问题、准备怎么改（180–335 字符）。`content`：操作列表的 JSON |

操作有两种：

```json
[
  {"tool": "edit_file", "path": "src/Shared.tsx", "old": "在文件里只出现一次的原文", "new": "替换成的内容"},
  {"tool": "write_file", "path": "video_plan.json", "content": "整份新文件"}
]
```

只能改交付文件（`video_plan.json`、`src/Shared.tsx`、`src/Segment_<N>.tsx`）。改了画面就要同步改规划。

怎么从 Codex 的运行里切出来：初稿写完并做过第一次检查之后，每一段"检查 → 连续的文件修改"算一个样本。只保留有明确原因的修改：看过静帧，或者验收报了问题。

**"不用改"的样本**：如果最后一次检查通过、之后没有再改，就做成一个输出为 `[]` 的样本，让模型学会什么时候停。99 个 `revise` 样本里有 21 个是这种。

## 4. agent 格式

一个样本是一整条轨迹，`messages` 是多轮对话，另带 `tools`。

### 4.1 消息结构

| 位置 | 角色 | 内容 |
|---|---|---|
| 第 1 条 | system | `AGENT_SYSTEM`：你是在 Remotion 工作区里工作的动效智能体，写规划、编译、写共用组件和各段、渲染看静帧、跑验收、修改到通过、渲染成片、提交；只用给定的工具 |
| 第 2 条 | user | 完整的任务说明（约 13000 字符）：题目原文、画布、交付什么、导入规则、怎么写说明、代码规则、怎么检查、质量要求；后面接规划格式说明 |
| 之后 | assistant / tool 交替 | 一轮 = 一条 assistant（可以同时发多个工具调用）+ 每个调用对应一条 tool 结果 |
| 最后 | assistant | 调用 `finish`，没有 tool 结果 |

assistant 消息：

```json
{
  "role": "assistant",
  "content": "",
  "reasoning_content": "I'll use two shots in one continuous move. The close-up will show eight red tally marks ...",
  "tool_calls": [
    {"id": "c0_0", "type": "function", "function": {"name": "write_file", "arguments": {"path": "video_plan.json", "content": "{...}"}}},
    {"id": "c0_1", "type": "function", "function": {"name": "run", "arguments": {"command": "./compile.sh"}}},
    {"id": "c0_2", "type": "function", "function": {"name": "read_file", "arguments": {"path": "src/theme.ts"}}}
  ]
}
```

`content` 恒为空，要说的话都在 `reasoning_content`；有些轮次的 `reasoning_content` 也是空的（Codex 那一步没写说明）。调用 id 的格式是 `c<轮次>_<序号>`。

### 4.2 六个工具

定义只有一份，在 `video_pipeline/harness/task.py`，训练样本和 9B 推理用的是同一份文字。

| 工具 | 参数 | tool 结果 |
|---|---|---|
| `write_file` | `path`, `content` | `"ok"` |
| `edit_file` | `path`, `old`, `new`（`old` 在文件里只出现一次） | `"ok"` |
| `read_file` | `path`（`video_plan.json` 或 `src/` 下的文件） | 整份文件内容 |
| `run` | `command`：`./compile.sh`、`./validate.sh`、`./audit.sh`、`./check.sh <帧号列表\|full>` | 脚本的输出；没有输出时是 `"(no output)"` |
| `view_images` | `paths`：`out/` 下的静帧路径列表 | 一段文字（如 `2 frame(s):`）+ 各张图 |
| `finish` | `summary` | 无 |

四个脚本的作用和典型输出：

| 脚本 | 作用 | 输出 |
|---|---|---|
| `./compile.sh` | 检查规划，生成 `src/theme.ts`、`src/Root.tsx` | `OK: src/theme.ts and src/Root.tsx generated from video_plan.json`，或 `FAILED:` 加错误列表 |
| `./validate.sh` | 检查交付格式和导入规则 | `OK`，或 `FAILED:` 加错误列表 |
| `./check.sh 0,90,300` | 渲染这些帧到 `out/stills/frame_00000.jpeg` 等 | `exit=0` 加渲染日志，或报错 |
| `./check.sh full` | 渲染成片 `out/final.mp4` | 同上 |
| `./audit.sh` | 每个镜头抽帧测量：文字是否出现、清楚、够久，有没有重叠、出界 | `verdict: ACCEPT` / `REVIEW` / `REJECT`，后面逐条列出问题 |

### 4.3 一条典型轨迹

```
A  write_file video_plan.json → run ./compile.sh → read_file src/theme.ts → read_file src/Root.tsx
A  write_file src/Shared.tsx
A  write_file src/Segment_1.tsx → run ./validate.sh → run ./check.sh 0,14,39,66,119
A  view_images [5 张静帧]
A  （说明：第 66 帧标题和图标太近，准备下移）edit_file ×3 → run ./compile.sh
A  run ./validate.sh → run ./audit.sh            → verdict: ACCEPT
A  run ./check.sh 119 → view_images [1 张]
A  run ./check.sh full
A  finish
```

### 4.4 轨迹是怎么得到的

Codex 用的是它自己的工具（shell 命令、打补丁、看图），不是这六个。轨迹是**重建**出来的：

| 来源 | 还原成 |
|---|---|
| 运行时每 0.3 秒给交付文件拍的快照 | `write_file`（新文件或大改）、`edit_file`（小改，由前后差异算出） |
| Codex 调用的 `./compile.sh` 等脚本及其输出 | `run` 和它的结果 |
| Codex 的看图调用 + 当时的静帧快照 | `view_images` 和图片 |
| Codex 读 `src/theme.ts`、`src/Root.tsx` | `read_file`，内容按当时的规划重新编译得到 |
| Codex 每步前写的说明 | 那一轮的 `reasoning_content` |
| Codex 的最后一条回复 | `finish` 的 `summary` |

**不还原的**：Codex 读自己写过的文件、读任务说明、搜索依赖的类型定义、自己写的临时检查脚本。所以轨迹比 Codex 实际做的动作少。

每条轨迹都做**回放检查**：按轨迹里的 `write_file` 和 `edit_file` 从头执行，结果必须和最终交付文件完全一致。

**被排除的轨迹**（`agent` 样本不导出，同一条视频的其他样本照常导出）：
- 看过的图有找不回来的（否则轨迹里会出现"没看图就改代码"）；
- 回放结果和最终文件不一致；
- 没渲染出成片；
- 最后没有总结。

50 条视频里有 45 条导出了 `agent` 样本。

## 5. 规模

单个样本的大小（文字按字符数，含代码；1 个 token 约 3–4 个字符）：

| 类型 | 样本数 | 消息数（中位） | 文字（中位 / 最大） | 图片（中位 / 最大） |
|---|---|---|---|---|
| `plan` | 50 | 3 | 1.8 万 / 3.8 万 | 0 |
| `shared` | 50 | 3 | 1.9 万 / 5.1 万 | 0 |
| `segment` | 66 | 3 | 3.3 万 / 5.6 万 | 0 |
| `revise` | 99 | 3 | 3.2 万 / 7.6 万 | 4 / 4 |
| `agent` | 45 | 43 | 6.4 万 / 11.6 万 | 20 / 82 |

`agent` 样本最长，图片也最多，训练时要留意上下文长度和图片数上限。

## 6. 两种格式怎么选

| | pipeline 格式 | agent 格式 |
|---|---|---|
| 训练目标 | 每一步独立：给输入、写输出 | 一段对话里完成全部步骤，自己决定下一步做什么 |
| 模型看到画面吗 | 只有 `revise` 这一步看静帧 | 随时可以渲染和看图 |
| 样本长度 | 短，约 0.5–2 万 token | 长，约 2–4 万 token，另加几十张图 |
| 推理 | `run_v2.py`，每步一次调用 | `harness/run.py`，多轮工具调用 |
| 训练和推理的一致性 | 提示词由同一份代码（`contract.py`）生成 | 系统提示、任务说明、工具定义来自同一份文件（`harness/task.py`） |
| 需要注意 | 训练时每步的输入都是教师写的；推理时是模型自己写的，错误会往后传 | 轨迹是重建的，少了探索动作；一轮里常有多个工具调用 |

两种可以混在一起训同一个模型（靠系统提示区分），也可以分开训。

## 7. 整理成训练集

```sh
python3 sft_data/prepare_sft.py <输出目录> <一个或多个 by_video.jsonl> --val-ratio 0.05
# 只要 pipeline 格式：加 --types plan,shared,segment,revise
# 只要 agent 格式：  加 --types agent
```

按视频划分（同一条视频的样本只在训练集或验证集一侧），再把样本打散，输出 `train.jsonl`、`val.jsonl`、`stats.json`。

## 8. 相关代码

| 文件 | 作用 |
|---|---|
| `work/pipeline/make_contract_batch.py` | 建工作区、并行跑 Codex、记录快照 |
| `work/pipeline/trajectory_tools.py` | 把 Codex 的运行重建成 `agent` 轨迹和 `revise` 样本 |
| `work/pipeline/contract_tools.py` | 编译、格式检查、验收、导出 |
| `video_pipeline/pipeline/contract.py` | pipeline 格式各步的系统提示和输入拼接（推理共用） |
| `video_pipeline/pipeline/planner_v1.py` | 规划提示词 |
| `video_pipeline/harness/task.py` | agent 格式的系统提示、任务说明、工具定义（推理共用） |

## 9. 带图片的题目（I2V，2026-12-12 加）

题目里多一项 `assets`：`[{"file": "assets/x.png", "width": 533, "height": 800}]`，每条 1–4 张 PNG。纯文字题目的样本和以前逐字相同，下面只说带图题目多出来的部分。

### 9.1 工作区和规则

- 图片拷进工作区 `public/assets/`，`contract.json` 多一项 `assets`（每张图的 `asset_id`、`role`、`sandbox_path`、`width`、`height`；`asset_id` 取文件名）。
- 规划必须把每张图登记在 `shared_assets.media_assets` 里，五个字段原样照抄；用到图的段在 `uses_media` 里列出 `asset_id`。没登记或尺寸不对，编译（`./compile.sh`）报错。
- 编译生成的 `src/theme.ts` 里有 `MEDIA_ASSETS`（路径已包成 `staticFile(...)`）。代码里用 `<Img src={MEDIA_ASSETS[0].sandbox_path} />` 或 `<Img src={staticFile('assets/x.png')} />`。
- 每张图必须在代码里被引用，否则格式检查（`./validate.sh`）报错。

### 9.2 各类样本的变化

| 类型 | 变化 |
|---|---|
| `plan` | user 消息变成列表：文字 + 每张图一个 `image_url`。文字里 `[Task Mode]` 是 `I2V`，`[Input Media Assets]` 下每张图一行：`- <asset_id>: role="provided image", sandbox_path="assets/x.png", size=533x800` |
| `shared`、`segment` | 系统提示里的 "no external assets" 换成 "no external assets except the provided images registered in the plan's `media_assets` (…)"。user 消息不加图：规划和 `theme.ts` 里已经有图片的路径和尺寸 |
| `revise` | 不变（静帧里能看到图片） |
| `agent` | 第一条 user 消息变成列表：任务说明 + 每张图。任务说明多一节 `## Provided images`，"不用外部素材"那句换成"只用提供的图片"。Codex 自己打开素材看的动作不还原成 `view_images`（图已经在消息里了） |

`samples_by_video.jsonl` 里带图的视频多一个 `assets` 字段。

### 9.3 推理

- 智能体框架：`python3 -m harness.run --tasks tasks.jsonl …`（题目带 `assets` 即可），单条用 `--assets '<JSON 列表>'`；图片根目录 `--assets-root`，默认 `seed_sources/prompt_pool`。
- 分阶段流水线：`python3 -m pipeline.run_v2 … --assets '<JSON 列表>' [--assets-root …]`。
- 两边发给模型的输入和上面的样本格式一致。

### 9.4 代码

图片相关的公共函数在 `video_pipeline/pipeline/contract.py`：`task_media`（题目 `assets` → 规划条目）、`install_media`（拷图）、`workspace_media`（读 `contract.json`）、`media_lines`（列表文字）。任务说明只有 `harness/task.py` 的 `task_text` 一份，造数据脚本直接导入。造数据时图片根目录用环境变量 `ASSETS_ROOT` 指定（默认 `seed_sources/prompt_pool`）。
