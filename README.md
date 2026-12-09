# motiontaste

科研项目工作空间（Research Workspace），用于统一管理文献调研、科研笔记、代码实现、实验记录与论文撰写。

## 目录结构

| 目录 | 说明 |
| --- | --- |
| `01_Literature/` | 文献阅读与管理（文献列表、BibTeX、分类索引） |
| `02_Research_Notes/` | 科研笔记（基础概念、数学推导、技术梳理） |
| `03_Research_Ideas/` | 科研创新想法（Idea 卡片、可行性分析） |
| `04_Paper_Reading/` | 论文精读笔记（结构化精读模板与归档） |
| `05_Code/` | 科研代码（Python + `uv` 工程化管理） |
| `06_Experiments/` | 实验记录（实验设计、超参配置、运行日志与结论） |
| `07_Results/` | 实验结果（汇总表格、最终图表；大体积原始输出由 `.gitignore` 忽略） |
| `08_Paper_Writing/` | 论文撰写（LaTeX/Markdown 稿件、图表素材、投稿材料） |
| `09_Meetings/` | 组会记录（讨论纪要、TODO 追踪） |
| `10_Weekly_Reports/` | 科研周报（按周汇总进展与下周计划） |

## 命名规范建议

- 按时间排序的文档统一使用 `YYYY-MM-DD_主题.md`（如 `2026-12-09_kickoff.md`）。
- 实验记录使用 `exp001_简短描述.md`，与代码配置及结果目录保持一致编号。
- 论文精读笔记使用 `YYYY_会议简称_论文简称.md`（如 `2025_CVPR_MotionTaste.md`）。

## 代码环境快速开始

代码位于 [`05_Code/`](05_Code/)，使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 环境：

```bash
cd 05_Code
uv sync
uv run pytest
```
