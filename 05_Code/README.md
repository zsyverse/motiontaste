# 05_Code — 科研代码

本项目代码使用 [`uv`](https://docs.astral.sh/uv/) 进行依赖与虚拟环境管理。

## 目录结构

```text
05_Code/
├── configs/             # 实验配置文件（YAML / JSON / TOML）
├── scripts/             # 数据处理、训练、评估与绘图脚本
├── src/motiontaste/     # 核心源码包
├── tests/               # 单元测试
└── pyproject.toml       # 项目与依赖配置
```

## 常用命令

```bash
# 创建/同步虚拟环境
uv sync

# 添加依赖
uv add numpy torch

# 运行测试与代码检查
uv run pytest
uv run ruff check .
```
