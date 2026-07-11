# AGENTS Notes

## Purpose

本项目用于复刻一个 LangChain ReAct 数据分析 Agent，重点是命令行运行、本地数据分析和工具调用能力。

## Conventions

- 使用 `uv` 管理依赖
- Python 版本锁定在 `3.11`
- 所有路径通过 `pathlib.Path` 基于项目根目录解析
- 默认样例数据位于 `data/sample_netflix_data.csv`
- 图表输出位于 `outputs/plot.png`

## Run Commands

```bash
uv sync
uv run python -m src.main --file data/sample_netflix_data.csv
```

## Tooling Expectations

- `get_column_info`: 返回列名与类型
- `get_statistics`: 返回指定列统计信息
- `filter_data`: 基于 `pandas.DataFrame.query` 进行筛选
- `plot_chart`: 执行绘图代码并保存图片
- `python_repl`: 执行 Python 代码并返回输出
