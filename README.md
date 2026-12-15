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

## 代码、数据与论文在哪

| 内容 | 位置 |
| --- | --- |
| 视频生成流水线、造数据脚本、评测、任务池脚本和各自的说明 | [`05_Code/workspace/`](05_Code/workspace/)（从本机数据工作区同步，先读其中的 `README.md`、`ARCHITECTURE.md`、`DATA_INVENTORY.md`） |
| 训练代码（ms-swift SFT、verl GRPO） | [`05_Code/`](05_Code/) |
| SFT 训练样本（1,377 条视频、8,188 个样本） | Hugging Face 私有数据集 [`zhoushengyao/motiontaste-sft-20261212`](https://huggingface.co/datasets/zhoushengyao/motiontaste-sft-20261212)；格式见 `05_Code/workspace/sft_data_20261212/DATA_FORMAT.md` |
| 论文源文件（ACL 模板，中英各一份） | [`08_Paper_Writing/motiontaste_acl/`](08_Paper_Writing/motiontaste_acl/) |
| 周报 | [`10_Weekly_Reports/`](10_Weekly_Reports/) |

任务池、数据集划分、审稿记录、各批次工作区和成片体积大，不进 git，只在本机数据工作区和其备份里；清单见 `05_Code/workspace/DATA_INVENTORY.md`。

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
