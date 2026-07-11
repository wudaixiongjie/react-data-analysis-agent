# LangChain ReAct Data Analysis Agent

本项目是一个基于 LangChain ReAct Agent 的命令行数据分析工具，支持对本地 CSV/XLSX 数据集进行列信息查看、统计分析、筛选、绘图和 Python 计算。

## Setup

```bash
uv sync
```

## Run

默认冒烟运行：

```bash
uv run python -m src.main --file data/sample_netflix_data.csv
```

自定义自然语言问题：

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "统计 Movie 和 TV Show 的数量并生成柱状图"
```

强制在线调用远端模型，失败时直接退出：

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "统计 Movie 和 TV Show 的数量并生成柱状图" --require-online
```

## TASK 4 Data

- `data/task4_netflix_data.csv`: TASK 4 使用的 99 行子集
- `data/netflix_titles.csv`: 完整原始数据集
- `data/sample_netflix_data.csv`: 项目自带的轻量示例数据，不会被覆盖

图表默认输出到 [outputs/plot.png](/C:/Users/18475/Documents/my-project/outputs/plot.png)。

## Example Queries

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "统计 Movie 和 TV Show 的数量并生成柱状图"
uv run python -m src.main --file data/task4_netflix_data.csv --query "计算所有电影的总时长"
uv run python -m src.main --file data/task4_netflix_data.csv --query "找出演员人数大于10的电影中上映最早的电影、导演和片名"
uv run python -m src.main --file data/task4_netflix_data.csv --query "找出时长在3到20小时之间的电影"
```
