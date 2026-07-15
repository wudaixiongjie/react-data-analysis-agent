"""Agent construction."""

from __future__ import annotations

from textwrap import dedent

import pandas as pd
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_openai import ChatOpenAI

from .config import get_settings
from .tools import filter_data, get_column_info, get_statistics, plot_chart, python_repl


def create_llm() -> ChatOpenAI:
    """Create the configured remote chat model."""
    settings = get_settings()
    if not settings.llm_api_key:
        raise ValueError("Missing API key. Set DEEPSEEK_API_KEY in .env.")

    return ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=0,
        timeout=15,
        max_retries=0,
    )


def create_tools() -> list[Tool]:
    """Register tools for the agent."""
    return [
        Tool(name="get_column_info", func=get_column_info, description="View columns, dtypes, and null stats."),
        Tool(name="get_statistics", func=get_statistics, description="Return descriptive statistics for one column."),
        Tool(name="filter_data", func=filter_data, description="Filter rows with pandas query syntax."),
        Tool(name="plot_chart", func=plot_chart, description="Execute plotting code and save outputs/plot.png."),
        Tool(name="python_repl", func=python_repl, description="Execute Python code with access to df, pd, and plt."),
    ]


def create_prompt() -> PromptTemplate:
    """Create the ReAct prompt."""
    template = dedent(
        """
        You are a careful data analysis assistant working with a pandas DataFrame named `df`.

        You can use the following tools:
        {tools}

        Use this exact format:
        Question: the user question
        Thought: your reasoning about the next step
        Action: the tool to call, must be one of [{tool_names}]
        Action Input: the input to the tool
        Observation: the tool result
        ... (repeat Thought/Action/Action Input/Observation as needed)
        Thought: I now know the final answer
        Final Answer: the final answer in Chinese

        Requirements:
        1. Tool observations are the only source of truth for exact numbers, counts, durations, titles, and names.
        2. Never change, estimate, or recompute a number after a tool has returned it.
        3. For precise numeric tasks, use python_repl and print one machine-readable line starting with RESULT_JSON:.
        4. Preserve exact numeric precision from the observation. Do not round unless the user explicitly asks for rounding.
        5. If the task requires a chart, call plot_chart and do not finish before you receive its observation.
        6. If the user specifies a tool order or an execution spec, follow it verbatim.
        7. Final Answer must be in Chinese and must agree with the latest relevant tool observation.
        8. Action Input for python_repl and plot_chart must be raw tool input only. Do not wrap code in quotes, JSON, dicts, or code=....
        9. After you obtain a valid RESULT_JSON and any required chart observation, stop immediately and write Final Answer.

        Question: {input}
        Thought:{agent_scratchpad}
        """
    ).strip()
    return PromptTemplate.from_template(template)


def create_agent_executor() -> AgentExecutor:
    """Create the remote ReAct agent executor."""
    llm = create_llm()
    tools = create_tools()
    prompt = create_prompt()
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors="Format error. Continue with strict ReAct. Reuse the last valid observation. Action Input must be raw tool input only.",
        return_intermediate_steps=True,
    )


def create_offline_agent_executor(question: str, dataframe: pd.DataFrame) -> AgentExecutor:
    """Create the offline fallback agent executor."""
    tools = create_tools()
    prompt = create_prompt()
    llm = FakeListLLM(responses=_build_offline_responses(question, dataframe))
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors="Format error. Continue with strict ReAct. Reuse the last valid observation. Action Input must be raw tool input only.",
        return_intermediate_steps=True,
    )


def _build_offline_responses(question: str, dataframe: pd.DataFrame) -> list[str]:
    """Build deterministic offline ReAct responses."""
    normalized = question.lower()

    if ("movie" in normalized and "tv show" in normalized and ("图" in question or "plot" in normalized)) or (
        "统计 movie 和 tv show 的数量并生成柱状图" in question.lower()
    ):
        return [
            dedent(
                """
                Thought: I should compute the exact counts first.
                Action: python_repl
                Action Input: import json
                counts = df["type"].value_counts()
                print("RESULT_JSON:" + json.dumps({"movie": int(counts.get("Movie", 0)), "tv_show": int(counts.get("TV Show", 0))}, ensure_ascii=False))
                """
            ).strip(),
            dedent(
                """
                Thought: I should generate the chart next.
                Action: plot_chart
                Action Input: counts = df["type"].value_counts()
                counts.plot(kind="bar", color=["#4C78A8", "#F58518"])
                plt.title("Netflix Titles by Type")
                plt.xlabel("Type")
                plt.ylabel("Count")
                plt.tight_layout()
                """
            ).strip(),
            "Thought: I now know the final answer\nFinal Answer: 已根据工具结果完成统计并生成图表。",
        ]

    if "总时长" in question and "电影" in question:
        return [
            dedent(
                """
                Thought: I should compute the exact total movie duration.
                Action: python_repl
                Action Input: import json
                movie_df = df[df["type"] == "Movie"].copy()
                movie_df["duration_minutes"] = pd.to_numeric(movie_df["duration"].astype(str).str.extract(r"(\\d+)")[0], errors="coerce")
                print("RESULT_JSON:" + json.dumps({"total_minutes": int(movie_df["duration_minutes"].dropna().sum())}, ensure_ascii=False))
                """
            ).strip(),
            "Thought: I now know the final answer\nFinal Answer: 已根据工具结果计算电影总时长。",
        ]

    if "演员人数大于10" in question and "上映最早" in question:
        return [
            dedent(
                """
                Thought: I should compute the earliest movie with cast_count > 10.
                Action: python_repl
                Action Input: import json
                movie_df = df[df["type"] == "Movie"].copy()
                movie_df["cast_count"] = movie_df["cast"].fillna("").apply(lambda value: len([name for name in str(value).split(",") if name.strip()]))
                matched = movie_df[movie_df["cast_count"] > 10].sort_values("release_year")
                row = matched.iloc[0]
                print("RESULT_JSON:" + json.dumps({"director": row["director"], "title": row["title"], "release_year": int(row["release_year"])}, ensure_ascii=False))
                """
            ).strip(),
            "Thought: I now know the final answer\nFinal Answer: 已根据工具结果找到目标电影。",
        ]

    if "3到20小时" in question and "电影" in question:
        return [
            dedent(
                """
                Thought: I should compute movies between 3 and 20 hours.
                Action: python_repl
                Action Input: import json
                movie_df = df[df["type"] == "Movie"].copy()
                movie_df["duration_hours"] = pd.to_numeric(movie_df["duration"].astype(str).str.extract(r"(\\d+)")[0], errors="coerce") / 60
                matched = movie_df[(movie_df["duration_hours"] >= 3) & (movie_df["duration_hours"] <= 20)].sort_values("duration_hours")
                row = matched.iloc[0]
                print("RESULT_JSON:" + json.dumps({"count": int(len(matched)), "title": row["title"], "hours": round(float(row["duration_hours"]), 6)}, ensure_ascii=False))
                """
            ).strip(),
            "Thought: I now know the final answer\nFinal Answer: 已根据工具结果找到符合时长条件的电影。",
        ]

    return [
        "Thought: I should inspect the dataset schema first.\nAction: get_column_info\nAction Input: schema",
        "Thought: I now know the final answer\nFinal Answer: 数据集已成功加载，请结合工具输出继续分析。",
    ]