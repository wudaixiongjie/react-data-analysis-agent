# 可评估、可观测的 ReAct CSV 数据分析 Agent

这是一个面向可信本地环境的 LangChain ReAct CSV 数据分析 Agent。用户可以上传 CSV，或使用项目内置数据集，通过自然语言完成字段分析、统计、筛选、聚合、数据清洗和图表生成，并同时获得结构化运行日志与可重复执行的 Agent 评估结果。

## 项目简介

这个项目的目标不是只做一个“能跑通”的 LLM Demo，而是把 CSV 数据分析 Agent 做成一个具备工程闭环的可交付应用：

- CLI、评估器、Web UI 复用同一条查询执行路径
- 在线模型与离线兜底并存
- observation 优先，尽量避免模型改写工具事实
- 结构化日志、评估报告、图表校验一体化
- 可本地运行、可 Docker 演示、可用于面试展示

## 项目解决的问题

这个项目重点解决了 ReAct 数据分析 Agent 在真实使用中的常见工程问题：

- LLM 工具选择不稳定
- 工具结果被模型改写
- 重复工具调用
- 有答案但达到 iteration limit
- 声称生成图表但实际未调用绘图工具
- 纯白 PNG 和旧图复用
- 远端错误污染准确率
- 在线失败后如何安全兜底

## 核心功能

- 基于 LangChain 的 ReAct Agent 与 AgentExecutor
- 使用 DeepSeek 作为在线模型提供方
- 支持任意 CSV 自然语言查询
- `get_column_info`
- `get_statistics`
- `filter_data`
- `plot_chart`
- `python_repl`
- `--require-online`
- 离线兜底
- Agent 自动评估
- partial 报告与断点续跑
- 结构化运行日志
- Streamlit Web UI
- Docker 部署

## 技术栈

Python 3.11、uv、LangChain、DeepSeek、Pandas、Matplotlib、Streamlit、Pytest、Docker、Pydantic。

## Mermaid 架构图

```mermaid
flowchart LR
    CLI["CLI / src.main"] --> ENTRY["统一查询入口 / run_query"]
    WEB["Streamlit / src.web_app"] --> ENTRY
    EVAL["Eval Runner / src.eval_runner"] --> ENTRY

    ENTRY --> AGENT["ReAct Agent / AgentExecutor"]
    AGENT --> TOOLS["Tools\nget_column_info\nget_statistics\nfilter_data\nplot_chart\npython_repl"]
    TOOLS --> ANSWER["最终答案"]
    TOOLS --> PLOT["outputs/plot.png"]
    ENTRY --> RUNLOG["运行日志\noutputs/runs/<run_id>.json"]
    EVAL --> REPORTS["评估报告\noutputs/evals/*.json / *.md"]
```

## 目录结构

- `src/`：核心执行逻辑、Agent、工具、日志、评估器、Web UI
- `data/`：示例数据、TASK 4 子集数据、完整 Netflix 数据
- `evals/`：评估案例集，包含 `task4`、`paraphrase`、`edge`
- `tests/`：单元测试、稳定性测试、评估测试、Web 辅助测试
- `outputs/`：图表输出、运行日志、评估报告，默认不提交 Git
- `docs/`：预留文档目录

## 快速开始

### 1. 安装 uv

请先确保本机已安装 [uv](https://docs.astral.sh/uv/)。

### 2. 安装依赖

```bash
uv sync
```

### 3. 创建 `.env`

可参考 `.env.example`：

```env
DEEPSEEK_API_KEY=your_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com
MODEL_NAME=deepseek-v4-pro
```

API Key 仅通过环境变量注入，不要写入源码、测试或运行日志。

### 4. CLI 默认运行

```bash
uv run python -m src.main --file data/task4_netflix_data.csv
```

### 5. `--query` 用法

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "统计 Movie 和 TV Show 的数量并生成柱状图"
```

### 6. `--require-online` 用法

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "计算所有电影的总时长" --require-online
```

启用 `--require-online` 时，远端失败会直接以非 0 退出，不会进入离线兜底。

## TASK 4 示例

以下示例均基于 `data/task4_netflix_data.csv` 的真实计算结果，不是硬编码返回值。

### 1. Movie / TV Show 统计与柱状图

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "统计 Movie 和 TV Show 的数量并生成柱状图"
```

已验证参考结果：Movie=56，TV Show=43。

### 2. Movie 总时长

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "计算所有电影的总时长"
```

已验证参考结果：5722 分钟。

### 3. 演员人数大于 10 的最早电影

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "找出演员人数大于10的电影中上映最早的电影、导演和片名"
```

已验证参考结果：Antoine Fuqua / Training Day。

### 4. 3 到 20 小时电影筛选

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "找出时长在3到20小时之间的电影"
```

已验证参考结果：King of Boys / 约 3.033333 小时。

## Web UI

启动命令：

```bash
uv run streamlit run src/web_app.py
```

页面支持：

- 默认使用 `data/task4_netflix_data.csv`
- 上传自定义 CSV
- 输入自然语言问题
- Online / Offline fallback 状态展示
- 工具轨迹
- 图表预览
- latency 展示
- Run ID
- 运行日志路径

## Agent 评估系统

项目包含三套评估集：

- `task4`
- `paraphrase`
- `edge`

评估指标包括：

- Answer accuracy
- Tool selection accuracy
- Plot success rate
- Average latency
- P95 latency
- Fallback rate
- Remote error count

运行全部评估：

```bash
uv run python -m src.eval_runner --file data/task4_netflix_data.csv --suite all
```

只跑 TASK 4：

```bash
uv run python -m src.eval_runner --file data/task4_netflix_data.csv --suite task4
```

断点续跑：

```bash
uv run python -m src.eval_runner --file data/task4_netflix_data.csv --suite task4 --resume-latest --require-online
```

## 结构化运行日志

每次查询默认写入：`outputs/runs/<run_id>.json`。

主要字段包括：

- `run_id`
- `started_at`
- `finished_at`
- `query`
- `data_file`
- `provider`
- `model`
- `require_online`
- `fallback_used`
- `status`
- `latency_ms`
- `tools_called`
- `result`
- `plot_path`
- `error`

日志写入采用原子落盘，并对 `api_key`、`authorization`、`token`、`secret` 做脱敏与截断。`outputs/runs/` 默认不提交 Git。

## 测试结果

截至当前版本，本地测试结果为：

- `58 passed`
- TASK 4 核心在线评估答案准确率 `100%`
- TASK 4 核心在线评估工具准确率 `100%`

未额外声明未完成核验的指标。

## Docker

构建镜像：

```bash
docker build -t react-data-agent .
```

运行容器：

```bash
docker run --rm -p 127.0.0.1:8501:8501 --env-file .env react-data-agent
```

当前版本已完成以下本地验证：

- Docker 镜像构建成功
- 容器成功启动
- Streamlit 页面可访问
- HTTP 200 正常返回
- 在线查询成功执行
- 浏览器中柱状图真实可见

## 可靠性设计

这个项目的稳定性设计重点如下：

- 模型负责规划，工具负责事实计算
- observation 优先，最终结果以工具事实为准
- 每次查询使用独立 DataFrame 副本，避免共享状态污染
- 绘图工具带有后置条件检查，避免空图、纯白图和旧图复用
- 缺少绘图时最多补偿一次，不做无限循环
- 重复工具调用会去重，减少无意义重试
- 当前查询必须生成新图，旧文件不能冒充成功
- `remote_error` 与答案错误分开统计，避免污染准确率
- 日志与评估报告采用原子写入，减少长任务中断损失

## 安全边界

请明确以下安全边界：

- `python_repl` 仅适用于可信本地环境
- 生产环境应增加沙箱、资源限制和网络隔离
- API Key 仅通过环境变量注入
- 上传文件限制为 CSV 且最大 20 MB
- 日志中不会保存明文密钥
- 当前项目不提供用户鉴权

## 数据说明与来源

- `data/task4_netflix_data.csv`：TASK 4 使用的 99 行子集
- `data/netflix_titles.csv`：完整公开数据集副本
- `data/sample_netflix_data.csv`：项目自带轻量示例数据

发布前已核对该完整数据集与公开的 `netflix_titles.csv` 版本在行数与字段结构上匹配。可交叉核对的公开镜像与数据卡均将其指向 Kaggle 上常见的 Netflix titles 数据集，并标注为 `CC0-1.0`，包括：

- Hugging Face 数据集镜像 `hugginglearners/netflix-shows`，标注 `license: cc0-1.0`
- Baselight 对 `shivamb/netflix-shows` 的公开镜像，显示 8807 行并标注 `CC0-1.0`

这是基于公开镜像的发布前核对结论，不构成法律意见；若后续改用其他数据源，建议重新核对上游条款。

## 项目限制与未来改进

- 超大 CSV 的交互式分析能力仍有限
- 多表关联场景尚未作为重点能力系统验证
- `python_repl` 仍需要生产级沙箱才能安全对外开放
- 后续可以继续增加异步任务、模型路由和更大规模评估集

## 面试亮点

这个项目的价值不在于“调通一个 Agent”，而在于把 Agent 做成了一个可评估、可观测、可回归测试、可容错、可部署的工程化系统。它覆盖了从查询执行、事实约束、绘图校验、日志追踪、自动评估到 Web 与 Docker 演示的完整链路，更接近真实 Agent 应用的交付形态，而不是一次性的脚本 Demo。
