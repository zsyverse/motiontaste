# 种子与任务分类 v4

2026-11-25 更新（v3 是 2026-11-24）。v4 新增四组：分镜结构、请求的写法、调性、缺陷类型。先按这份分类给素材打标签、看覆盖，再定向收集种子、生成任务。

每个种子标四组互相独立的标签：**视觉风格**（长什么样）、**视频类型**（讲什么、给谁看）、**运动**（怎么动）、**分镜结构**（整条片子怎么组织），外加调性、题材、输入形式和规格。每个任务另外标**请求的写法**。**缺陷类型**用来组织退化样本和修改轨迹。

依据都在 `taxonomy_refs/`，每条带出处：

| 文件 | 内容 |
|---|---|
| `taxonomy_refs/benchmarks.md` | 现有 benchmark 和设计数据集的分类原文 |
| `taxonomy_refs/video_types.md` | 模板市场、奖项、中文素材站的视频分类（21 个来源） |
| `taxonomy_refs/visual_styles.md` | 每个风格的定义、易混淆的风格、可行性 |
| `taxonomy_refs/motion.md` | 运动属性的术语和从代码判断的规则 |
| `taxonomy_refs/structure.md` | 镜头作用、整体结构、镜头间延续方式的词表，镜头长度和阅读速度的数值 |
| `taxonomy_refs/requests_and_tone.md` | 真实请求的长度和内容统计，调性词表，每种取值的中英文示例请求 |
| `taxonomy_refs/defects.md` | 72 种缺陷的定义、出处、检测方式、怎么用改代码造出来 |

## 0. 和现有 benchmark 的关系

- **没有一个代码生成视频的 benchmark 按风格组织数据。** Code2Video-Compass 只在每个任务的检查清单里放一条自由文本的风格问题；VibeVideoBench、MotionGraphicsBench、HeyGen 的 benchmark 都没有风格或运动标签。按风格和运动组织数据是本数据集的区别。
- **两个大 benchmark 都排除了最短的形式。** VibeVideoBench 删掉了片头和 logo sting（43 条）、没有内容的风格模板（99 条）、循环背景（25 条），目标时长中位数 118 秒。Compass 的子类定义写明单独的 logo reveal、单独的循环不够格，958 条记录里只有 216 条在 30 秒以内。本数据集做 3–30 秒，范围更接近 HeyGen 的单个片段（3.6–7.5 秒，无声）。
- **风格标签有一个可引用的基础：PosterIQ（CVPR 2026，arXiv 2603.24078）的 17 种海报风格**，是查到的唯一一个由人整理的封闭风格词表。下面 20 个风格族里有 9 个能和它按名字对上。

## 1. 视觉风格

### 1.1 做法

每个种子先标可观察的属性（1.2），再归入一个风格族（1.3）。风格族是属性的常见组合。有子变体的风格族再标一个子变体。

### 1.2 属性

| 维度 | 属性 | 取值 |
|---|---|---|
| Typography | 字体类别 | 无衬线（grotesque、geometric）、衬线（含高反差 Didone）、宋体、等宽、展示体、手写体、书法毛笔、像素字体 |
| | 字号对比 | 低、中、极端 |
| Layout | 构图 | 居中对称、网格非对称、满版文字、分栏、散点拼贴、模块网格（bento）、对称装饰框、竖排、图解式（标注加引线） |
| | 留白 | 密、适中、大量留白 |
| | 投影方式 | 正面平视、等距（isometric） |
| Color | 色板类型 | 单色、双色、低饱和、高饱和撞色、粉彩、深色霓虹、专色套印（2–4 色）、三原色加黑、墨色、金属渐变、荧光配黑 |
| | 质感 | 纯平、颗粒或半调、渐变光晕、玻璃拟态、纸张纹理、模糊弥散、金属或镭射、扫描线、水墨晕染、硬投影 |
| | 形状语言 | 几何、有机曲线、像素、手绘线条、纯线条、剪纸或撕纸边、传统纹样 |
| | 描边 | 无、细线、粗黑描边 |

构图单独控制配额。样片 `06`、`07`、`08` 三种风格都做成了"左文字、右城市加书"，说明只限定风格族时构图会趋同。

### 1.3 风格族（20 个）

名称都是在用的术语，出处见 `taxonomy_refs/visual_styles.md` 第 4.2 节。"PosterIQ" 一列是它 17 个标签里对应的那个。

| # | 风格族 | 中文 | 一句话定义 | 子变体 | PosterIQ |
|---|---|---|---|---|---|
| 1 | Swiss / International Typographic Style | 瑞士风格 | 无衬线字体在非对称网格上左对齐，黑白加一个强调色 | | |
| 2 | Editorial | 杂志编辑排版 | 画面像杂志内页：页码、栏目名、导语、细线、分栏 | quiet luxury；news | |
| 3 | Minimal | 极简 | 只留必要元素，大片留白 | 日式极简 | Minimalist Style |
| 4 | Big type / typographic poster | 大字排版 | 文字本身就是画面，占满或裁出画框 | | Typographic Minimalism（部分） |
| 5 | Brutalism / Neo-brutalism | 粗野主义 | 故意粗糙、高对比；新粗野主义是粗黑边框、硬投影、纯色块 | raw brutalism；neo-brutalism；新丑风 | |
| 6 | Flat illustration | 扁平插画 | 纯色矢量形状画成的场景，没有光泽和景深 | Corporate Memphis；isometric；kawaii | Flat Design、Illustrative Style |
| 7 | Hand-drawn | 手绘 / 涂鸦 | 不规则的手绘线条是主体，带箭头、圈注、下划线 | | |
| 8 | Collage / paper cut-out | 拼贴 / 剪纸风 | 画面由剪下或撕下的纸片叠成，有纸边和层间阴影 | 层叠剪纸；手账；punk zine | Papercut Style |
| 9 | Risograph / halftone print | Riso 孔版 / 半调 | 模仿廉价专色印刷：叠印、套印错位、颗粒、网点 | pop art / comic；版画风 | Retro Style、Pop Art |
| 10 | Memphis | 孟菲斯 | 撞色、散落的几何图形和条纹波点图案 | | Memphis Style |
| 11 | Y2K / acid graphics | 千禧风 / 酸性设计 | 千禧年的未来感：Y2K 是光泽、金属、圆润；酸性是深色、荧光、尖锐、杂乱 | Y2K；acid | Acid Graphics |
| 12 | Vaporwave / synthwave | 蒸汽波 / 合成波 | 霓虹网格地平线、旧系统窗口、洋红加青 | | Vaporwave Style、Cyberpunk Style、Glitch Art |
| 13 | Glassmorphism / dark tech | 玻璃拟态 / 深色科技风 | 发光的深色背景上浮着半透明卡片 | | |
| 14 | Diffuse gradient / aurora | 弥散风 | 大块模糊的混色加细颗粒，内容稀疏 | | Diffuse Glow Style |
| 15 | Line art / blueprint | 线描 / 蓝图技术风 | 全部用一两种粗细的线画成，不填色；蓝图式带标注和尺寸线 | | |
| 16 | Bauhaus / Constructivism | 包豪斯 / 构成主义 | 基本几何形、强对角线、粗无衬线字 | | |
| 17 | Art Deco | 装饰艺术 | 1920–30 年代的几何装饰：人字纹、阶梯形、扇形，冷静优雅 | | |
| 18 | Pixel art / 8-bit | 像素艺术 | 整个画面建在粗像素网格上，颜色很少 | | Pixel Art |
| 19 | Guochao | 国潮 | 中国传统纹样和配色用热闹的当代商业手法重做 | 剪纸窗花；版画风 | |
| 20 | New Chinese style / ink wash | 新中式 / 水墨 | 克制的现代版式承载古典审美：宋体或毛笔字、低饱和、留白、水墨 | | New Chinese Aesthetic |

PosterIQ 里没有收的两个：Cinema 4D Style（3D，不做）、Japanese Style（作为 Minimal 的子变体）。

### 1.4 "人机味"的定义和配额

"人机味"指第 13 族的属性组合：深海军蓝底、蓝紫光晕、半透明卡片、居中对称、Inter 字体、所有元素用同一种弹簧入场。它是真实存在的商业风格，保留但限量。

- 第 13 族不超过 8%。
- 第 14 族必须用浅色或暖色底。深色底加蓝紫的弥散渐变算进第 13 族的配额。
- 其余每个风格族不低于 3%。

### 1.5 沙箱的限制

- 第 13 族只能近似：玻璃拟态的定义性特征是背景模糊，沙箱禁用 `backdrop-blur`。
- 第 8 族不做照片拼贴，只做纸片、文字、胶带形式。
- 第 11 族最难：金属质感只能用多段渐变模拟。
- 第 18 族的中文没有像素字体，像素部分用拉丁字母和数字。

### 1.6 现有样片要改的标签

样片在 `harness_runs/style_samples_v0/`，按 v1 的 12 族做的：

- `10_y2k` 实际是 Vaporwave / synthwave。
- `03_brutalism` 是 neo-brutalism 子变体。
- `07_hand_drawn` 混了手绘线条和剪纸色块。
- 还没有样片的：Y2K / acid、raw brutalism、第 14–20 族。

## 2. 视频类型

### 2.1 类型（11 个）

合并两个 benchmark 和行业分类后自定。子类取自 `taxonomy_refs/video_types.md` 的分析 3，都是有来源的常见需求。

| # | 视频类型 | 子类 | 行业依据 | benchmark 对应 |
|---|---|---|---|---|
| 1 | 品牌营销 | 新品发布、促销、卖点清单、用户评价卡、企业宣传、公告（招聘、版本更新）、6 秒 bumper、口号加行动号召的结尾卡 | VideoHive "Product Promo"、"Ads" | Compass 2；Vibe C01 |
| 2 | 产品与界面演示 | 设备样机展示、应用商店预览、功能走查、通知和聊天气泡、AI 输入到结果的演示、代码动画、前后对比 | Motion Awards "UI / UX"；Remotion、HyperFrames 模板 | Compass 4；Vibe C02 |
| 3 | 概念讲解 | 流程步骤、流程图和决策树、机制与因果链、公益科普（交通、垃圾分类、消防）、金融讲解、代码教程片段 | 51miz 的 8 个 MG 子类都是公益科普 | Compass 1；Vibe C04、C09、C11、C12 |
| 4 | 数据叙事 | 柱线饼图揭示、排名、大数字计数、大事记时间轴、地图路线、数据报告、个人年度回顾 | VideoHive "Infographics" | Compass 5；Vibe C05 |
| 5 | 动态文字 | 金句引语、口号、快闪、文字揭示效果、用文字做的卖点清单、逐词字幕、文字海报 | 素材站"文案展示""快闪" | Compass 3；Vibe S26 |
| 6 | 片头、标题与 logo 演绎 | logo reveal、片头、标题卡、片尾 | VideoHive "Openers"、"Logo Stings"、"Titles" | Compass 6（要求更长）；Vibe 已排除 |
| 7 | 屏幕元素与包装 | 字幕条、地点标签、角标、倒计时、订阅和行动号召浮层、新闻和综艺包装的单个元素 | VideoHive "Elements"、"Broadcast Packages" | Compass 7 |
| 8 | 活动与节日 | 活动邀请、节日祝福、生日婚礼纪念日、年会颁奖启动仪式、年度回顾、图文相册（有图片素材时） | VideoHive "Special Events" 加 "Holidays" 占片头的 28% | Compass 2.3；Vibe C03 |
| 9 | 赛事与游戏图形 | 比赛日图形、比分和数据卡、首发阵容、体育宣传、电竞和游戏界面 | VideoHive "Sports" | Compass 7.1；Vibe C07 |
| 10 | 故事与角色 | 聊天消息小故事、角色循环动画、卡通公益短片、像素角色、白板手绘 | 模板市场少见（"Cartoons" 占 VideoHive 片头 1.3%），奖项和短片里有 | Compass 8；Vibe C08 |
| 11 | 视觉艺术与背景循环 | 背景循环、无缝循环、屏幕效果实验（故障、CRT、半调）、隧道和万花筒、形变 | VideoHive "Backgrounds" 是 Elements 里最大的子类 | Compass 9；Vibe C06 |

### 2.2 边界规则

- **5 和 6、7**：文字本身就是信息（金句、口号、快闪）归 5；文字是在标注别的东西（标题、字幕条、片尾名单）归 6 或 7。
- **6 和 7**：能独立成片的归 6；要叠在别的画面上用的归 7。倒计时也照此：占满全屏、独立播放的倒计时归 6，叠在画面一角的倒计时归 7（2026-11-28，v72 审稿发现 2.1 与本条冲突）。
- **1 和 2**：屏幕或界面是主体的归 2，否则归 1。
- **9**：行业里"体育"是题材而不是用途（VideoHive 把它和 Corporate、Technology 并列）。保留成一类是因为比分牌、数据卡、阵容图有固定的表现形式；只是题材是体育的宣传片归 1，题材标"体育"。

### 2.3 不做的

- 音乐驱动（可视化、歌词视频）：不支持音频。
- 3D 动效：沙箱不支持 three.js。
- 幻灯片式照片墙：只在任务带图片素材包时归入 8。
- 转场：不是独立的片子，放在运动属性里。

## 3. 运动

7 个属性，取值都是已有术语。前 5 个和第 7 个可以从代码判断，规则见 `taxonomy_refs/motion.md`。

| # | 属性 | 取值 | 从代码怎么判断 |
|---|---|---|---|
| 1 | 缓动（easing） | linear、ease-in-out、ease-out、overshoot、elastic / bounce、step | 弹簧算阻尼比 ζ = damping / (2·√(stiffness·mass))：ζ ≥ 0.9 是 ease-out，0.5–0.9 是 overshoot，< 0.5 是 elastic / bounce；`Easing.*` 按包裹后的形式判断 |
| 2 | 入场方式（entrance） | appear、fade、slide、scale、rotate、wipe | 首次出现时动的属性：只动透明度是 fade，位移是 slide，裁剪路径或遮罩是 wipe |
| 3 | 编排（choreography） | all at once、sequence、stagger、stagger by word / by character | 比较同级元素的起始帧：相同是 all at once，重叠且等间隔是 stagger，不重叠是 sequence |
| 4 | 持续运动（continuous motion） | none、loop、oscillation、wiggle | `frame % N` 或 `<Loop>` 是 loop，`Math.sin(frame)` 是 oscillation，噪声是 wiggle |
| 5 | 镜头转场（transition） | hard cut、fade、slide、wipe、zoom、morph；单镜头为 none | 按 `@remotion/transitions` 的 presentation 名字 |
| 6 | 节奏（pacing） | 不分档，记两个数：入场时长的中位数（毫秒）、平均镜头长度（秒） | 从时间轴读 |
| 7 | 帧步进（frame stepping） | on ones、on twos、on threes or more | `Math.floor(frame / n) * n` 或 `interpolate` 的 `posterize` |

说明：

- v2 的"硬切"拆成两处：属性直接跳变是缓动里的 step，镜头之间直接切是转场里的 hard cut。"逐帧"是降低帧率，单独成第 7 项。
- 第 1 项里 0.5 这个分界是自定的，没有出处；0.9 来自 Material 的弹簧参数。
- 第 6 项没有查到公开的快慢分档标准，所以只记数值，等有了数据再看分布。
- 这套判断规则还没有在现有种子上跑过。

## 4. 分镜结构

依据见 `taxonomy_refs/structure.md`。

### 4.1 四个标签

| 标签 | 取值 | 依据 |
|---|---|---|
| 镜头数 | 记整数，另分档：1、2–4、5–8、9 以上 | 一个镜头是一个 `TransitionSeries.Sequence` 或 `Series.Sequence`。分档边界自定，参考 MNTN 对 15 秒广告"4 个场景"的建议和 Shot2Story（10–40 秒片段 2–8 个镜头） |
| 镜头作用 | 每个镜头一个，词表按视频类型选（4.2） | 广告、讲解、叙事各有出处 |
| 整体结构模式 | description、list、sequence、comparison、cause-effect、problem-solution、reveal、narrative、loop | Meyer 的说明文结构、修辞结构理论、Bach 等 2018、Shu 等 2020 |
| 镜头间的延续方式 | none、consistent visual platform、preserving guide、morph、match cut、camera motion | Tang 等 2020、Segel 和 Heer 2010、MovieCuts |

### 4.2 镜头作用词表

| 视频类型 | 镜头作用 |
|---|---|
| 1 品牌营销、2 产品与界面演示 | Hook、Problem、Product intro、Key feature、Benefits、Social proof、Call to action、Brand outro（HeyGen 的 8 种），加 Demonstration、Promotion（MLLM-VADStory，arXiv 2601.07850） |
| 3 概念讲解 | Hook、Problem、Solution、How it works、Step、Recap、Call to action |
| 4 数据叙事、5 动态文字、8 活动与节日、10 故事与角色 | Establisher、Initial、Peak、Release（Cohn 的四类，Amini 等 2015 用于数据视频），相当于起承转合 |
| 6 片头、标题与 logo 演绎 | 单镜头内分阶段：build、reveal、resolve；多镜头片头用上一行的四类 |
| 7 屏幕元素与包装、9 赛事（单个图形） | 单镜头内分阶段：in、hold、out |
| 9 赛事（多张卡片） | 每个镜头标图形种类：Scorebug、Lineup、Lower third、Standings、Final results |
| 11 视觉艺术与背景循环 | 不标作用，只标循环类型：Loop、Pause、Bounce |

每条片子至少有一个 Peak（或对应的主镜头）。

### 4.3 说明

- 动效领域没有现成的封闭镜头作用词表。电影和多镜头生成的数据集（Shot2Story、MovieCuts、Storyboard20K 等）标的是景别和剪辑类型，作用是自由文本。有封闭词表的只有广告。
- "hold" 作为阶段名没有可引用的定义，沿用行业习惯。
- 镜头数不能直接数 `<Sequence>`：现有 203 个种子有 613 个 `<Sequence>`，73% 只是安排单个元素的出场时间。现有种子实际上全是单镜头，没有一个用 `TransitionSeries`。
- 在轨迹里的用法：计划写成"镜头 1（Hook，0–75 帧）→ slide → 镜头 2（Key feature，60–180 帧）"，并把作用写进每个镜头的 `name` 属性。镜头数、帧范围、是否循环由脚本读，作用靠这个约定加视觉模型核对，结构模式和延续方式要看画面。
- 阅读速度：Netflix 的字幕规范是简体中文每秒 9 个字、英文每秒 20 个字符，每条至少停留 5/6 秒。用于"文字停留太短"的检查（见 7.3）。

## 5. 请求的写法

标在任务上，不标在种子上。同一个种子可以配几种写法的请求。依据见 `taxonomy_refs/requests_and_tone.md`，里面每个取值有中英文各 3 条示例。

### 5.1 详细程度

| 取值 | 含义 | 长度 | 依据 | 初始配额 |
|---|---|---|---|---|
| one_line（一句话） | 主题，最多加用途或时长 | 25 词以内 | VidProM 抽样的中位数是 11 词 | 25% |
| short_brief（简短需求） | 目标、受众、2–4 个具体要求、要出现的文案 | 25–80 词 | HyperFrames 指南对 brief 的定义 | 35% |
| structured_brief（分段需求） | 规格、按顺序的片段、文案、几条观感方向 | 80–250 词 | Remotion prompt gallery 的中位数是 128 词 | 25% |
| full_spec（逐镜头规格） | 每个元素的形状、颜色、位置、时间都写明 | 250 词以上 | HeyGen 的 brief 约 471 token，Compass 中位数 540 词 | 15% |

### 5.2 风格是怎么给的

| 取值 | 含义 | 依据 | 初始配额 |
|---|---|---|---|
| none（不提） | 没有一个字讲观感 | VidProM 抽样里占 68.7% | 30% |
| mood（调性词） | 只有"高级感""活泼"这类词 | HyperFrames 的 "Mood words" | 25% |
| named_style（风格名） | 点名风格、流派、媒介或质感 | Oppenlaender 的 "Style modifier" | 15% |
| reference（参照物） | 提到某个品牌、网站、已有作品，或附参考图 | Remotion gallery 25 条里有 5 条 | 10% |
| tokens（具体参数） | 给出色值、字体或品牌规范 | HeyGen 每条 brief 的开头都有 | 20% |

- `none` 和 `mood` 合计 55%。这两种情况下目标风格按配额指定但不告诉模型，要检查的是：产出能归入一个合适的风格族，而且不是第 13 族的默认样子。
- 现有 benchmark 测的是相反的情况：Compass 的 T2V 提示词 77.6% 点名了风格，VibeVideoBench 核心任务的中位数是 1,638 词。MotionGraphicsBench 自己写明它的提示词"没有覆盖较短或欠说明的请求"。
- 词数阈值和配额是自定的，没有测试过。真实使用更偏向短请求，但短请求难以检查，这里是折中。

## 6. 调性

用户常用调性词而不是风格名。调性和风格是多对多：一个调性词可以由几种不同的风格来回答。标在种子上，不设配额。

| # | 调性 | 中文 | 主要依据 | 最贴合的风格族 | 也说得通的风格族 |
|---|---|---|---|---|---|
| T1 | Premium / refined | 高级感、精致 | Aaker 的 Sophistication；小林重顺的 Elegant、Chic | 2、3、17、20 | 1、4、13、14 |
| T2 | Professional / formal | 专业、稳重 | Aaker 的 Competence；小林重顺的 Formal | 1、2、6、15 | 3、4、13、16 |
| T3 | Tech / futuristic | 科技感、未来感 | 小林重顺的 Modern；素材站的"科技"筛选项 | 13、15、12 | 1、3、4、11、14、18 |
| T4 | Bold / epic | 有冲击力、震撼 | 小林重顺的 Dynamic；Aaker 的 Ruggedness | 4、5、16 | 9、11、12、13、17、19 |
| T5 | Trendy / youthful | 年轻化、潮酷 | Aaker 的 "trendy"、"cool"、"young" | 11、5、19 | 4、7、8、9、10、12、14 |
| T6 | Playful / cheerful | 活泼、欢快、喜庆 | 小林重顺的 Pretty、Casual | 6、7、10 | 5、8、9、18、19 |
| T7 | Warm / healing | 温馨、治愈 | Aaker 的 Sincerity；小林重顺的 Natural | 7、6、8 | 3、9、14、20 |
| T8 | Fresh / clean | 清新、简约 | 小林重顺的 Clear | 3、1、15 | 2、6、14、20 |
| T9 | Retro / nostalgic | 复古、怀旧 | 小林重顺的 Classic | 9、12、18、17 | 8、10、11、16 |
| T10 | Chinese-traditional | 国风、东方韵味 | 中文素材站的"中国风""国潮""水墨"筛选项 | 20、19 | 2、3、4、6、8、9 |

- 调性到风格的对应是判断，没有测试过。风格族编号见 1.3。
- 第 13 族只在 T3（科技感）里是最贴合的。它有 8% 的上限，所以"科技感"的请求大部分要落到第 15、12、1、4、18 族。设计师对"科技感"的描述（深色底、蓝色、光效）正是默认样子，这一条要特别注意。
- 不算调性的三个词："大气"在设计师的解释里分成四种意思，分别落在 T1、T2、T4、T10；"质感""氛围感"要的是材质和光，对应 1.2 的质感属性。

## 7. 缺陷类型

用来组织退化样本和修改轨迹：模型要学会看图发现这些问题并改掉。完整的 72 种在 `taxonomy_refs/defects.md`，每种有定义、出处、检测方式和造法。

### 7.1 分组

| 组 | 数量 | 例子 | 现有退化操作 |
|---|---|---|---|
| 字体 | 11 | 层级太弱、字太小、字体种类太多、字距或行距不对、孤字换行 | `flatten_hierarchy`、`oversize_title` |
| 布局 | 13 | 贴边裁切、拥挤、空得过多、没对齐、意外重叠、失衡、没有焦点 | `zero_spacing` |
| 色彩、质感、形状 | 8 | 文字对比度不够、颜色种类太多、撞色、偏离色板 | `low_contrast_text`、`strip_card_style` |
| 风格一致性 | 7 | 字体、质感、色板、描边或运动不符合所属风格族；退回默认样子；镜头之间风格不统一 | 无 |
| 运动 | 20 | 线性缓动、回弹过头、同时出现、错开太慢、文字停留太短、持续运动抢眼 | `spring_to_linear`、`remove_stagger`、`flash_sequence`、`delay_followups`、`kill_ambient`、`extra_dead` |
| 分镜 | 5 | 开场太慢、结尾没有定格、镜头之间有空白、镜头重叠、镜头顺序不对 | `extra_blank` |
| 素材 | 8 | 拉伸、太小、被裁切、缺失、被遮挡 | `stretch_asset`、`shrink_asset` |

72 种里现有 14 种操作覆盖 13 种，部分覆盖 7 种，52 种没有。

### 7.2 原则

- **两个方向都要有。** 现有操作全是弱化（弹簧改线性、去掉错开、去掉持续运动），没有反方向的（回弹过头、入场拖沓、错开太慢、动得太多）。只有一个方向，模型学到的是"越多越好"。
- **缺陷相对于风格族判断。** 方角无阴影在 Swiss、Line art、Bauhaus、Pixel art 里是正常的，在 Glassmorphism 里才是缺陷。静止的停留在 Minimal、Editorial 里是正常的。
- **小的布局偏差用程序检查，不靠视觉模型。** GDE 报告 GPT-4o 在对齐和留白的小扰动上不如启发式指标。
- **有先例可引用**：UIClip 的 JitterWeb 按对比、重复、对齐、亲密性做了 9 种扰动，PRISM 按连贯、可读、对比、对齐、重叠做扰动。两者都没有运动方面的扰动。

### 7.3 优先补的

1. 文字停留太短（中等程度的），加一项阅读时间检查。
2. 反方向的运动缺陷：回弹过头、入场拖沓、错开太慢、持续运动抢眼。
3. 色彩：颜色种类太多、偏离色板。
4. 字体：种类太多、字距、行距、字太小。
5. 风格一致性：要先有带风格标签的种子。
6. 布局：没对齐、意外重叠，要加基于元素边框的检查。
7. 分镜：结尾没有定格、开场太慢、镜头间空白、镜头重叠。

### 7.4 要改的现有代码（都还没改，改之前需要确认）

| 位置 | 问题 |
|---|---|
| harness 的"超过 1 秒没有运动就失败"检查 | 和第 3 节里"持续运动为 none"是合法取值冲突，Carbon 和 Apple 的规范也反对无意义的持续运动 |
| `zero_spacing`（用了 73 次） | 73 次里有 54 次同时把绝对定位的 `top/left/right/bottom` 归零，挪动了元素，评语只提间距 |
| `spring_to_linear`（71 次） | 评语把"没有回弹"说成缺陷，和 Carbon 的规范相反 |
| `strip_card_style`（29 次） | 假设圆角加阴影才对，对多个风格族不成立 |
| `low_contrast_text` | 只会改 Tailwind 的中性灰 |
| `delay_followups` | 34 次里有 15 次把内容推到了片尾之外，混了两种缺陷 |
| 退化操作的抽样 | 先均匀抽类别再抽操作，导致分布很偏（73 次对 2 次） |
| 评语的格式 | 只有空间和时间两段，没有地方写风格 |

## 8. 其他标签

| 标签 | 取值 | 来源 |
|---|---|---|
| 题材 | 企业、科技、金融、教育、医疗、餐饮、旅行、时尚、体育、游戏、儿童、公益、文化艺术、其他 | VideoHive 的题材标签，Crello 的 industries |
| 知识领域（只用于类型 3、4） | Mathematics、Physics & astronomy、Chemistry & materials、Biology & medicine、Geography & earth science、History & society、Computing & information、Artificial intelligence、Engineering & machines | VibeVideoBench D01–D09 |
| 复杂度 | construction、dynamic animation、state dependency，各 1–3 级 | Compass |
| 输入形式 | T2V、参考图、素材包、参考片段、文档 | harness 目前只支持 T2V 和图片素材包 |
| 时长 | 3–8 秒、8–15 秒、15–30 秒 | |
| 画幅 | 16:9、9:16、1:1 | |
| 语言 | 英文为主，中文不设配额 | 2026-11-25 用户确定以英文为主；第 19、20 族可以用中文 |

## 9. 标签格式

写在每个种子的 `meta.json` 里：

```json
{
  "style": {
    "family": "Risograph / halftone print",
    "variant": null,
    "typeface": ["衬线", "宋体"],
    "scale_contrast": "中",
    "layout": "网格非对称",
    "whitespace": "适中",
    "projection": "正面平视",
    "palette": "专色套印",
    "texture": ["颗粒或半调"],
    "shape": "几何",
    "outline": "无"
  },
  "video_type": {"type": "活动与节日", "subtype": "活动邀请"},
  "motion": {
    "easing": ["step"],
    "entrance": ["slide", "appear"],
    "choreography": "sequence",
    "continuous": "wiggle",
    "transition": "none",
    "entrance_ms": 300,
    "avg_shot_s": 5.0,
    "frame_stepping": "on threes or more"
  },
  "structure": {
    "shots": 1,
    "roles": null,
    "phases": ["build", "reveal", "resolve"],
    "pattern": "reveal",
    "continuity": null
  },
  "tone": ["T9", "T6"],
  "subject": "文化艺术",
  "complexity": {"construction": 2, "dynamic": 2, "state": 1}
}
```

任务上另外标请求的写法：

```json
{"request": {"detail": "short_brief", "style_cue": ["mood"], "style_cue_primary": "mood"}}
```

谁来标：

- 运动、镜头数、帧范围：脚本从代码和时间轴标。
- 镜头作用：计划里写进每个镜头的 `name` 属性，视觉模型核对。
- 整体结构模式、延续方式、调性：视觉模型看关键帧标，人工抽查。
- 请求的写法：生成任务时就定好，不用事后标。
- 风格属性和风格族、视频类型、题材：视觉模型看关键帧标，人工抽查。易混淆的风格对照 `taxonomy_refs/visual_styles.md` 第 4.3 节。
- 复杂度：模型看代码标，人工抽查。

## 10. 配额（初稿）

标签很多，只对五项设配额，其余只当标签，用来事后检查分布：

1. 风格族（1.4）
2. 视频类型（下表）
3. 时长档和镜头数档
4. 构图（同一个风格族里任何一种构图不超过 40%）
5. 风格是怎么给的（5.2）

| 视频类型 | 占比 |
|---|---|
| 品牌营销 | 12% |
| 产品与界面演示 | 12% |
| 概念讲解 | 13% |
| 数据叙事 | 12% |
| 动态文字 | 9% |
| 片头、标题与 logo 演绎 | 10% |
| 屏幕元素与包装 | 7% |
| 活动与节日 | 9% |
| 赛事与游戏图形 | 5% |
| 故事与角色 | 4% |
| 视觉艺术与背景循环 | 7% |

约束：

- 每个风格族至少覆盖 4 个视频类型，每个视频类型至少出现 6 个风格族。
- 任何一种构图在同一个风格族里不超过 40%。
- 类型 10 要用 SVG 画角色，对小模型最难，所以配额最低。
- 这些比例是起点：模板市场的数量反映的是模板供给，会低估讲解和角色这类定制内容。等给现有素材打完标签、看到实际分布后再调。

## 11. 任务来源

沿用 VibeVideoBench 的四路，每路经人工筛选。

| 来源 | 候选数据 | 风格怎么来 |
|---|---|---|
| 真实用户请求的改写 | VidProM（需筛出动效类）；Remotion prompt gallery、HyperFrames 示例 | 用户请求很少写风格，改写时按配额指定风格族 |
| 真实视频的密集描述 | 人类设计师的动效作品；HD-VILA、Shot2Story 等描述数据集 | 视频自带风格：先按属性表标注，再写描述。这一路是风格多样性的主要来源 |
| 真实素材包 | LICA、PD12M、SynthChartNet | 素材本身决定一部分风格 |
| 讲义和论文 | 维基百科、维基教科书、Distill、CC BY 的 arXiv 论文、d2l.ai、Our World in Data（清单见 `crawl_v1/a8_assets_docs.jsonl`）。OpenStax 不能用：每本书都写明未经书面许可不得用于训练大语言模型 | 内容无风格，按配额指定 |

人工筛选标准：任务可检查（VibeVideoBench 的标准），并且风格可辨认，即关键帧能明确归入一个风格族。

## 12. 还没解决的

1. 第 14–20 族和 Y2K / acid 没有渲染过样片，可行性是判断，没有实测。
2. 运动的判断规则没有在种子上跑过。
3. 参考图、参考片段、文档这几种输入要改 harness。
4. `font-sans` 的中文回退到系统字体，本机和服务器不一致。
5. `taxonomy_refs/` 里标了"未核实"的条目（Getty AAT、Canva 2026、Meggs 等）引用前要重新查原文。
6. 第 4–7 节的分档边界、词数阈值、配额、调性到风格的对应都是判断，没有在生成的任务上测试过。
7. 缺陷的可行性评级来自读代码，没有渲染验证；新检查的阈值没有在种子上跑过；中文排版规则没有查。
8. 活动邀请和节日祝福类视频没有查到镜头作用的词表；动态文字的已发表单位是行、词、字，不是作用。
9. 时长档和镜头数档的配额还没定。
