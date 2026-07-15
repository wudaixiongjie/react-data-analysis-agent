# LangChain ReAct Data Analysis Agent

A production-ready Python 3.11 project that recreates the TASK 4 LangChain ReAct data analysis agent with one shared execution entry for CLI, evaluation, and Streamlit Web UI.

## Overview

This project supports:
- LangChain ReAct Agent with `AgentExecutor`
- CLI queries against CSV/XLSX data
- TASK 4 dataset parity checks
- Structured run logs in `outputs/runs/`
- Evaluation suites in `evals/` with reports written to `outputs/evals/`
- Streamlit Web UI with tool traces, run metadata, and chart display
- Dockerized Streamlit startup on port `8501`

## Architecture

```mermaid
flowchart LR
    CLI["CLI
src.main"] --> ENTRY["Unified Query Entry
run_query"]
    WEB["Streamlit Web UI
src.web_app"] --> ENTRY
    EVAL["Eval Runner
src.eval_runner"] --> ENTRY
    ENTRY --> AGENT["LangChain ReAct Agent
AgentExecutor"]
    AGENT --> TOOLS["Tools
get_column_info
get_statistics
filter_data
plot_chart
python_repl"]
    TOOLS --> DATA["CSV / DataFrame"]
    ENTRY --> LOGS["Run Logs
outputs/runs"]
    TOOLS --> PLOT["Chart Output
outputs/plot.png"]
    EVAL --> REPORTS["Eval Reports
outputs/evals"]
```

## Setup

Install dependencies:

```bash
uv sync
```

## CLI

Default smoke run:

```bash
uv run python -m src.main --file data/sample_netflix_data.csv
```

Run a custom query:

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "??????????"
```

Require online execution:

```bash
uv run python -m src.main --file data/task4_netflix_data.csv --query "?? Movie ? TV Show ?????????" --require-online
```

## Evaluation

Run TASK 4 evaluation:

```bash
uv run python -m src.eval_runner --file data/task4_netflix_data.csv --suite task4 --require-online
```

## Streamlit Web UI

Start the web app:

```bash
uv run streamlit run src/web_app.py
```

The page supports:
- default TASK 4 dataset execution
- custom CSV upload
- natural-language queries
- online / fallback status display
- tool trace display
- chart rendering from `outputs/plot.png`
- latency, Run ID, and run log path display

## Docker

Build the image:

```bash
docker build -t react-data-agent .
```

Run Streamlit in Docker:

```bash
docker run --rm -p 8501:8501 -e DEEPSEEK_API_KEY=your_key_here react-data-agent
```

## Data Files

- `data/task4_netflix_data.csv`: TASK 4 99-row subset
- `data/netflix_titles.csv`: full original dataset
- `data/sample_netflix_data.csv`: lightweight sample dataset

Charts are saved to:

- `outputs/plot.png`

## Verification Status

Completed local verification:
- `uv run pytest -q`: `58 passed`
- Docker build succeeded
- Docker container startup succeeded
- Streamlit page was manually verified as accessible
- TASK 4 Movie/TV Show chart query was manually verified with `Movie=56` and `TV Show=43`
- Tool trace was manually verified as `python_repl -> plot_chart`
- The chart was manually verified as visible in the browser
- Online / fallback status, latency, Run ID, and log path were manually verified in the UI

## Security Notes

- API keys must be injected through environment variables only
- `.env` must not be committed
- run logs redact sensitive fields automatically
- `python_repl` is only suitable for trusted local environments
- this project is not intended for exposure to untrusted public users without further sandboxing
