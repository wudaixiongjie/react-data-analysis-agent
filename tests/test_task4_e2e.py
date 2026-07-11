from __future__ import annotations

from src.agent import create_offline_agent_executor
from src.main import run_query


TASK4_FILE = "data/task4_netflix_data.csv"


def _offline_online_factory(query: str, dataframe):
    return create_offline_agent_executor(query, dataframe)


def test_e2e_scenario_a() -> None:
    result = run_query(
        TASK4_FILE,
        "统计 Movie 和 TV Show 的数量并生成柱状图",
        require_online=True,
        emit_logs=False,
        online_executor_factory=_offline_online_factory,
    )
    assert "56" in result["output"]
    assert "43" in result["output"]
    assert "plot.png" in result["output"]


def test_e2e_scenario_b() -> None:
    result = run_query(
        TASK4_FILE,
        "计算所有电影的总时长",
        require_online=True,
        emit_logs=False,
        online_executor_factory=_offline_online_factory,
    )
    assert "5722" in result["output"]


def test_e2e_scenario_c() -> None:
    result = run_query(
        TASK4_FILE,
        "找出演员人数大于10的电影中上映最早的电影、导演和片名",
        require_online=True,
        emit_logs=False,
        online_executor_factory=_offline_online_factory,
    )
    assert "Antoine Fuqua" in result["output"]
    assert "Training Day" in result["output"]


def test_e2e_scenario_d() -> None:
    result = run_query(
        TASK4_FILE,
        "找出时长在3到20小时之间的电影",
        require_online=True,
        emit_logs=False,
        online_executor_factory=_offline_online_factory,
    )
    assert "King of Boys" in result["output"]
    assert "3.033333" in result["output"]
