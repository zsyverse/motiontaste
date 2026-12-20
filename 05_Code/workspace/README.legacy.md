> 归档于 2026-12-19。以下是重构前的历史说明，保留原路径与实验背景。当前入口见同目录的 [README.md](README.md)。

# MotionTaste

用代码生成动态图形与教学视频：基于 **v1.0 两层规划（Planner）+ 全局编译（Compiler）+ 并行隔离编码（Subagent Coder）+ Remotion `<TransitionSeries>` 合流渲染** 的极简架构，支持 15 秒短视频至 60 秒+ 长视频的一镜连贯生成。

> 已彻底移除旧版多轮 5-工具浏览器 Harness 与冗余 DOM/Vision 校验循环，详见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 目录结构

| 路径 | 内容 |
|---|---|
| `video_pipeline/` | **当前主架构实现（v1.0 Planner + Coder）**：含模型路由、两层规划器、确定性编译器、共享组件预生成、并行 Coder（仅 Lint + `tsc` 双检）、Remotion 一次性合流渲染器及已内置的 `node_modules` 渲染依赖。用法见 [video_pipeline/README.md](video_pipeline/README.md) |
| `ARCHITECTURE.md` | 最新 v1.0 Planner + Coder 完整技术方案文档（含数据契约、校验规则、Subagent 隔离接口与 SFT 路线） |
| `dataset/` | **整理好的数据集**：`train/`（SFT、Planner RL、Coder RL、备用任务）、`val/`（验证集）、`benchmark/`（留出测试集）分开存放，说明见 [dataset/README.md](dataset/README.md) |
| `eval/` | **评测**：测试集的评测标准 [eval/EVALUATION.md](eval/EVALUATION.md) 和评分脚本 `run_eval.py`（成片率、核对项成立比例、质量分、成对胜率） |
| `DATA_INVENTORY.md` | **数据清单**：每样数据在哪、怎么恢复、备份在哪（[DATA_INVENTORY.md](DATA_INVENTORY.md)） |
| `backups/` | 任务、划分、审稿和脚本的快照压缩包 |
| `seed_sources/` | 素材来源（各轮 `crawl_v*`）和任务池（`prompt_pool/pool.jsonl`） |
| `paper/` | 论文（ACL 模板，中英各一份，按现行 Planner + Compiler + 逐镜头 Coder 流程写）；每种语言有占位版和填数版，说明见 [paper/README.md](paper/README.md) |
| `work/` | 历史任务池脚本、参考原视频与中间数据（`work/pipeline/`、`work/refs/` 等） |

## 快速开始

```bash
cd video_pipeline
python3 -m pipeline.run_v1 \
  --prompt "用 60 秒讲清 Transformer 架构的核心工作原理" \
  --project-dir project_demo \
  --duration 60 \
  --model MiniMax-M4 \
  --max-attempts 2
```
