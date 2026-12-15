# 现有素材的首轮标签（labels_v1）

由 `seed_sources/label.py` 只读代码得出：没有渲染，也没有调用模型。风格部分只是信号，不是风格族；风格族要看渲染出来的画面才能定。
`tier1` 是 `units.jsonl` 的第 1 档单元，`seed` 是现有的 203 个种子。同一个单元可以有多个取值，所以多值的表各列相加会超过 100%。

## 风格信号

### 默认样子（深色底、蓝紫色、带光晕或玻璃或渐变）

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| 是 | 426（14%） | 30（15%） |
| 否 | 2547（86%） | 173（85%） |

### 底色

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| 深色 | 1081（36%） | 94（46%） |
| 浅色 | 1097（37%） | 109（54%） |
| 判断不了 | 795（27%） | 0（0%） |

### 字体类别

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| sans | 2755（93%） | 115（57%） |
| mono | 171（6%） | 88（43%） |
| serif | 42（1%） | 0（0%） |
| display | 10（0%） | 0（0%） |
| handwriting | 5（0%） | 0（0%） |
| pixel | 4（0%） | 0（0%） |

### 质感

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| 纯平 | 1341（45%） | 86（42%） |
| gradient | 1262（42%） | 67（33%） |
| glass | 625（21%） | 11（5%） |
| grain | 551（19%） | 1（0%） |
| glow | 334（11%） | 77（38%） |
| blend | 249（8%） | 2（1%） |
| halftone | 71（2%） | 8（4%） |
| hard_shadow | 5（0%） | 5（2%） |

### 居中布局

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| 是 | 901（30%） | 127（63%） |
| 否 | 2072（70%） | 76（37%） |

## 运动（分类表第 3 节）

### 缓动

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| none | 1468（49%） | 0（0%） |
| linear | 1069（36%） | 9（4%） |
| ease-in-out | 860（29%） | 192（95%） |
| ease-out | 412（14%） | 182（90%） |
| overshoot | 380（13%） | 197（97%） |
| elastic / bounce | 71（2%） | 128（63%） |
| step | 17（1%） | 0（0%） |

### 入场方式

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| fade | 2339（79%） | 203（100%） |
| slide | 2205（74%） | 202（100%） |
| scale | 1809（61%） | 187（92%） |
| wipe | 926（31%） | 50（25%） |
| rotate | 806（27%） | 119（59%） |
| appear | 276（9%） | 0（0%） |

### 编排

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| all at once | 1442（49%） | 17（8%） |
| stagger | 1056（36%） | 168（83%） |
| sequence | 295（10%） | 9（4%） |
| stagger by word / by character | 180（6%） | 9（4%） |

### 持续运动

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| none | 1770（60%） | 13（6%） |
| oscillation | 1103（37%） | 182（90%） |
| loop | 66（2%） | 7（3%） |
| wiggle | 34（1%） | 1（0%） |

### 帧步进

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| on ones | 2964（100%） | 203（100%） |
| on threes or more | 5（0%） | 0（0%） |
| on twos | 4（0%） | 0（0%） |

## 分镜（分类表第 4 节）

### 镜头数

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| 1 | 2898（97%） | 202（100%） |
| 2–4 | 48（2%） | 1（0%） |
| 5–8 | 21（1%） | 0（0%） |
| 9 以上 | 6（0%） | 0（0%） |

### 镜头转场

| 取值 | tier1（2973） | seed（203） |
|---|---|---|
| none | 2847（96%） | 202（100%） |
| hard cut | 80（3%） | 1（0%） |
| crossFade | 10（0%） | 0（0%） |
| fade | 9（0%） | 0（0%） |
| zoom | 5（0%） | 0（0%） |
| push | 5（0%） | 0（0%） |
| slide | 4（0%） | 0（0%） |
| morph | 4（0%） | 0（0%） |
| maskWipe | 4（0%） | 0（0%） |
| wipe | 3（0%） | 0（0%） |
| glassWipe | 3（0%） | 0（0%） |
| flashThrough | 3（0%） | 0（0%） |
| whipPan | 3（0%） | 0（0%） |
| presentationFor | 2（0%） | 0（0%） |
| gridPixelate | 2（0%） | 0（0%） |
| flip | 2（0%） | 0（0%） |
| blurDissolve | 2（0%） | 0（0%） |
| zoomPunch | 2（0%） | 0（0%） |
| cameraCraneUp | 1（0%） | 0（0%） |
| spatialPush | 1（0%） | 0（0%） |
| bandOpen | 1（0%） | 0（0%） |
| bloomRing | 1（0%） | 0（0%） |
| cardSwipeCover | 1（0%） | 0（0%） |
| caretCollapse | 1（0%） | 0（0%） |
| hotSlabMorph | 1（0%） | 0（0%） |
| lightBurnToLine | 1（0%） | 0（0%） |
| strobeMontage | 1（0%） | 0（0%） |
| swirlDissolve | 1（0%） | 0（0%） |
| expandMorph | 1（0%） | 0（0%） |
| blur | 1（0%） | 0（0%） |
| depthPush | 1（0%） | 0（0%） |
| dipToColor | 1（0%） | 0（0%） |
| chromaticAberration | 1（0%） | 0（0%） |
| clockWipe | 1（0%） | 0（0%） |
| scaleThrough | 1（0%） | 0（0%） |
| whip | 1（0%） | 0（0%） |

## 视频类型（由 units.jsonl 的 role 推出，只有 tier1）

### 视频类型

| 取值 | tier1（2973） |
|---|---|
| role 定不了类型 | 746（25%） |
| 1/3 宣传或讲解（角色标签不区分） | 583（20%） |
| 11 视觉艺术与背景循环 | 488（16%） |
| 5 动态文字 | 364（12%） |
| 2 产品与界面演示 | 340（11%） |
| 4 数据叙事 | 265（9%） |
| 6 片头、标题与 logo 演绎 | 68（2%） |
| 10 故事与角色 | 60（2%） |
| 7 屏幕元素与包装 | 59（2%） |

## 用 12 个风格样片检验风格信号

| 样片 | 默认样子 | 得分（满分 6） | 底色 | 字体类别 | 质感 |
|---|---|---|---|---|---|
| 01_swiss | 否 | 1 | light | sans | 纯平 |
| 02_editorial | 否 | 0 | light | serif | 纯平 |
| 03_brutalism | 否 | 1 | light | mono、display | gradient |
| 04_minimal | 否 | 2 | light | sans | 纯平 |
| 05_bold_poster | 否 | 2 | light | display | 纯平 |
| 06_flat_illustration | 否 | 1 | light | display | 纯平 |
| 07_hand_drawn | 否 | 1 | light | handwriting | grain、hard_shadow、blend |
| 08_retro_print | 否 | 1 | light | serif | grain、halftone、blend |
| 09_memphis | 否 | 1 | light | display | gradient、hard_shadow |
| 10_y2k | 是 | 4 | dark | pixel、display | gradient、glow、hard_shadow |
| 11_collage | 否 | 3 | light | handwriting、mono、serif、display | gradient、grain、hard_shadow、blend |
| 12_dark_tech | 是 | 6 | dark | sans | gradient、glow、glass |
