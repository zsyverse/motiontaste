# 种子来源清单（seed_sources）

给强模型造数据用的原料：从 GitHub 和 Hugging Face 收集的、许可允许使用的动画代码和版式代码，逐文件登记并分类。
整理日期 2026-11-22。**这里的代码都没有渲染过，也不是成品种子**；成品种子仍然要由强模型按 `seeds/GUIDE.md` 改写，并通过 `python3 -m pipeline.check`。

## 文件

| 文件 | 内容 |
|---|---|
| `sources.json` | 127 个来源：仓库、许可证、用途（`seed` 已下载 90 个 / `reference_only` 25 个 / `eval_only` 6 个 / `prompt_ideas` 6 个） |
| `units.jsonl` | 12,727 行，每行一个文件（种子单元）及其分类标签 |
| `stats.json` | 各分类的计数 |
| `fetch.py` | 按 `sources.json` 下载到 `work/refs/<id>/`（只留文本代码；连同两个数据集共约 520MB），并记录提交号 |
| `catalog.py` | 扫描 `work/refs/`，生成 `units.jsonl` 和 `stats.json` |

重新生成：`python3 seed_sources/fetch.py && python3 seed_sources/catalog.py`。

## 总数

12,727 行里，141 行是内容完全相同的重复文件（`dup_of` 非空），695 行是带示例代码的说明文档（`scope: "doc"`），其余 11,891 个是可用单元。

| 来源类型（`channel`） | 来源数 | 单元数 | 第 1 档 | 第 2 档 | 第 3 档 | 第 4 档 |
|---|---|---|---|---|---|---|
| `remotion`：已经是 Remotion 代码 | 37 | 3,395 | 2,942 | 0 | 0 | 453 |
| `html_video`：HTML + GSAP 写的视频（HyperFrames 等） | 10 | 807 | 31 | 484 | 72 | 220 |
| `react_component`：React 动效组件库 | 16 | 1,951 | 0 | 957 | 255 | 739 |
| `web_animation`：其他网页动画代码（CSS、Motion Canvas 等） | 13 | 4,253 | 0 | 0 | 525 | 3,728 |
| `static_layout`：没有动画的版式块 | 6 | 1,485 | 0 | 0 | 640 | 845 |
| 合计 | 82 | 11,891 | 2,973 | 1,441 | 1,492 | 5,985 |

另有 6 个已下载的来源只有说明文档、没有代码单元，以及 2 个现成数据集（见下文），所以"已下载 90 个"比表里的 82 个多。

## 分档（`tier`）：先用哪些

| 档 | 条件 | 改写工作量 |
|---|---|---|
| 1 | Remotion 代码，不依赖 WebGL，不是库自己的网站代码，不少于 15 行 | 最小：技术栈相同，主要是改成我们的单文件约定 |
| 2 | HTML 视频或 React 动效组件，本身会自己动（时间轴、自动播放、滚动入场），且不是按钮、加载图标这类小控件 | 把时间轴或 CSS 动画改成按帧计算 |
| 3 | 与视频相关的静态版式（首屏、功能、定价、图表等），以及其他能自己动的网页动画 | 版式要从零加动画 |
| 4 | 其余：只有悬停或拖拽才动的、依赖 WebGL 的、按钮和输入框等小控件、辅助文件、归不了类的 | 只能借用想法，建议先不用 |

第 1 档的 2,973 个里，2,118 个是完整场景（用了 `AbsoluteFill`），855 个是可复用组件；2,495 个不引用任何图片、视频或音频，365 个引用了图片。
只有 351 个不依赖同仓库的其他文件，其余要连同依赖一起给模型看（按 `group` 字段取同目录文件）。

## 内容分类（`role`）

| `role` | 含义 | 合计 | 1 档 | 2 档 | 3 档 | 4 档 |
|---|---|---|---|---|---|---|
| `promo_scene` | 完整的宣传或讲解场景（产品发布、演示、片头片尾） | 742 | 583 | 59 | 66 | 34 |
| `text` | 文字动效、标题、打字机 | 771 | 364 | 181 | 61 | 165 |
| `ui_mock` | 界面演示：浏览器、手机、终端、聊天、光标 | 889 | 340 | 258 | 84 | 207 |
| `shape_fx` | 图形与特效：线条、形状、三维、镜头 | 600 | 351 | 62 | 53 | 134 |
| `chart_data` | 图表、数字滚动、进度、时间线、地图 | 741 | 265 | 114 | 238 | 124 |
| `card_list` | 卡片、列表、定价、评价、首屏等版式块 | 1,872 | 142 | 321 | 726 | 683 |
| `transition` | 转场 | 248 | 140 | 30 | 30 | 48 |
| `background` | 背景：渐变、网格、粒子、光效 | 449 | 137 | 68 | 119 | 125 |
| `media` | 图片、视频、音频相关（相册、波形） | 244 | 133 | 26 | 40 | 45 |
| `motion_primitive` | 通用入场出场动作：淡入、弹出、滑入 | 375 | 115 | 125 | 68 | 67 |
| `logo_brand` | Logo 演绎、品牌片头 | 97 | 68 | 3 | 6 | 20 |
| `illustration` | 角色、吉祥物、像素画 | 73 | 60 | 5 | 0 | 8 |
| `caption` | 字幕、人名条 | 133 | 59 | 31 | 0 | 43 |
| `style_sample` | 单一视觉风格的示例动画 | 177 | 33 | 75 | 1 | 68 |
| `icon_loader` | 图标、加载动画 | 905 | 80 | 0 | 0 | 825 |
| `control` | 按钮、开关、输入框等控件 | 2,888 | 5 | 0 | 0 | 2,883 |
| `other` | 归不了类 | 687 | 98 | 83 | 0 | 506 |

分类依据写在 `role_from`：`category` 表示用了库自带的分类目录或文档栏目，`name` 表示按文件名关键词，`project` 表示它是某个完整视频工程里的场景。

**准确率**：只在第 1、2 档上抽查过。改完规则后随机抽 60 个人工核对，明显分错 3 到 4 个（约 5% 到 7%），另有约 4% 标为 `other`。第 3、4 档没有抽查。

## `units.jsonl` 字段

| 字段 | 含义 |
|---|---|
| `uid` | `<来源 id>:<文件路径>`；文件在 `work/refs/<来源 id>/<文件路径>` |
| `source` / `channel` / `license` | 来源 id、来源类型、许可证 |
| `url` | 固定到提交号的 GitHub 链接，用于署名和追溯 |
| `group` | 所在目录；多文件组件的其他文件在同一目录 |
| `title` / `description` / `category` | 库自己文档里的标题、描述、分类（有就填） |
| `scope` | `scene` 完整画面，`component` 可复用部件，`helper` 辅助代码，`doc` 说明文档 |
| `role` / `role_from` | 内容分类及其依据 |
| `stack` | 用到的技术：`remotion`、`motion`、`gsap`、`css-animation`、`canvas/webgl`、`charts`、`tailwind` 等 |
| `triggers` | 动画由什么驱动：`frame` 帧号，`timeline` 时间轴，`autoplay` 自动播放，`scroll` 滚动，`state` 点击切换，`hover` 悬停，`pointer` 鼠标移动 |
| `fit` | `direct` 只用了我们沙箱允许的包；`inline_deps` 是 Remotion 但用了别的包，要内联；`rewrite_timing` 要改成按帧计算；`add_motion` 静态，要加动画；`redesign` 依赖 WebGL 或交互，只能重新设计 |
| `tier` | 见上 |
| `media` | 引用了 `image` / `video` / `audio` 的哪些 |
| `packages` / `local_imports` | 用到的 npm 包；引用同仓库文件的个数 |
| `lines` / `chars` | 文件大小 |
| `site_code` | 是否是库自己官网的代码 |
| `dup_of` | 与哪个单元内容完全相同 |
| `used_by` | 已经由它改写出的现有种子（目前只有 Magic UI 的 61 个文件） |

取第 1 档完整宣传场景的例子：

```python
import json
units = [json.loads(l) for l in open("seed_sources/units.jsonl")]
picked = [u for u in units if u["tier"] == 1 and u["role"] == "promo_scene" and not u["dup_of"] and not u["used_by"]]
```

## 主要来源

单元数最多的来源（完整列表在 `stats.json` 的 `by_source`）：

| 类型 | 来源 | 许可证 | 单元数 | 说明 |
|---|---|---|---|---|
| remotion | Remocn/remocn | MIT | 1,008 | 约 790 个组件，文档里有分类、描述、适用场景 |
| remotion | GovinduSasanka/opus-motion-library | MIT | 675 | 20 个分类目录 |
| remotion | riaz37/remotion-ui | MIT | 303 | 基础动作、场景、完整合成三层 |
| remotion | Vincentwei1021/video-shotcraft | Apache-2.0 | 232 | 产品宣传片的镜头示例 |
| remotion | lifeprompt-team/remotion-scenes | MIT | 218 | 16 类单场景 |
| remotion | digitalsamba/claude-code-video-toolkit、Leonxlnx/cinetic、degueba/onda | MIT | 133 / 129 / 126 | 完整视频模板和组件 |
| html_video | heygen-com/hyperframes | Apache-2.0 | 517 | 官方组件 238 个、区块 210 个，带标签和描述 |
| html_video | delexw/motion-graphics-agent | MIT | 143 | 143 种视觉风格各一个示例 |
| react_component | smoothui、uilayouts、animata、beui、cult-ui 等 16 个库 | MIT / Apache-2.0 | 1,951 | Magic UI 也在其中（80 个，已用 61 个） |
| web_animation | uiverse-io/galaxy | MIT | 3,802 | 大多是按钮、卡片、加载动画，3,401 个在第 4 档 |
| static_layout | hyperui、tremor-blocks、merakiui、tailark、shadcn/ui | MIT | 1,485 | 首屏、定价、数据卡片、图表等版式 |

## 现成的 Remotion 数据集

下载在 `work/refs/_hf/`，没有并入 `units.jsonl`。

| 数据集 | 许可证 | 规模 | 实际情况 |
|---|---|---|---|
| Bhoidy/charon-remotion-dataset | Apache-2.0 | 11,602 条"题目 → JSX 片段" | 去掉完全重复剩 5,801 条；再把颜色和数字抹掉后只剩 441 种写法，即约 440 个设计换色扩出来的。风格偏科幻界面 |
| Knowlify/fablify-remotion-refine1-sft | Apache-2.0 | 701 条"题目 → 单文件 TSX" | 讲解类场景，每条 12 秒左右，1920x1080。由微调过的 27B 模型生成，经"评审 → 修改"循环后只留高分样本。代码依赖它自己的 `./interactive` 包装组件 |

## 没有下载的来源

`sources.json` 里 `fetch: false` 的 37 个，原因写在各自的 `note`：

- **许可受限，只能参考**（25 个）：React Bits、Animate UI、shadcnblocks（MIT 加 Commons Clause，禁止再分发组件，包括移植版）；Remotion 官方仓库和官方模板（Remotion License 或未声明许可）；animate.css（Hippocratic 许可）；AGPL 或 GPL 的项目；Lottie 大数据集（非商用）。
- **只用于测评**（6 个）：Animation2Code、Code2Video-Compass、MotionGraphicsBench、LH-Bench、video2code-hyperframes、CodeVideoBench。进了训练集就不能再拿来测。
- **只取题目思路**（6 个）：几个提示词合集和索引页，多数没有许可证。

## 局限

- 许可证取自 GitHub 接口和仓库里的 LICENSE 文件，逐个核对过的只有接口识别不出的那 20 来个。正式发布数据前要再核一遍，并按 `url` 字段保留署名。
- 很多 2026 年的 Remotion 仓库本身是模型写的，质量参差。这里没有渲染，也没有看画面，分档只反映"改写难不难"，不反映"好不好看"。
- 分类靠规则，不是逐个读代码判断的。
- 只按完全相同的内容去重，改了几行的近似重复没有处理。
- Gitee 上的 Opus Motion Library 没有单独下载，GitHub 上的 GovinduSasanka/opus-motion-library 看起来是同一个库，未核对两边是否一致。
