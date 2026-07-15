from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.eval_runner import evaluate_case
from src.eval_models import EvalCase, EvalExpected
from src.main import _detect_task4_intent, run_query
from src.tools import python_repl, set_dataframe


@dataclass
class FakeAction:
    tool: str
    tool_input: str = ""


class FakeExecutor:
    def __init__(self, result: dict, plot_path: Path | None = None, plot_bytes: bytes | None = None):
        self.result = result
        self.calls = 0
        self.plot_path = plot_path
        self.plot_bytes = plot_bytes

    def invoke(self, payload: dict) -> dict:
        self.calls += 1
        if self.plot_path is not None and self.plot_bytes is not None:
            self.plot_path.parent.mkdir(parents=True, exist_ok=True)
            self.plot_path.write_bytes(self.plot_bytes)
        return self.result


class SequencedFactory:
    def __init__(self, executors: list[FakeExecutor]):
        self.executors = executors
        self.index = 0

    def __call__(self, query: str, dataframe):
        executor = self.executors[min(self.index, len(self.executors) - 1)]
        self.index += 1
        return executor


PNG_BYTES = b"\x89PNG\r\n\x1a\nplot-data"


@dataclass(frozen=True)
class DummySettings:
    project_root: Path
    outputs_dir: Path
    plot_file: Path
    llm_provider: str = "deepseek"
    llm_model: str = "deepseek-v4-pro"
    llm_base_url: str = "https://api.deepseek.com"


TASK4_FILE = "data/task4_netflix_data.csv"
PROJECT_ROOT = Path.cwd()
PARTIAL_CHART_MESSAGE = "\u7edf\u8ba1\u6210\u529f\uff0c\u4f46\u56fe\u8868\u751f\u6210\u5931\u8d25\u3002"


def _settings_for(tmp_path: Path) -> DummySettings:
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    return DummySettings(
        project_root=PROJECT_ROOT,
        outputs_dir=outputs_dir,
        plot_file=outputs_dir / "plot.png",
    )


def test_python_repl_unwraps_wrapped_code_inputs() -> None:
    set_dataframe(pd.DataFrame({"value": [1, 2, 3]}))

    assert python_repl('"print(40 + 2)"').strip() == "42"
    assert python_repl('{"code": "print(41 + 1)"}').strip() == "42"
    assert python_repl("code='print(39 + 3)'").strip() == "42"


def test_run_query_prefers_observation_facts_over_wrong_final_answer() -> None:
    factory = SequencedFactory(
        [
            FakeExecutor(
                {
                    "output": "\u6240\u6709\u7535\u5f71\u7684\u603b\u65f6\u957f\u4e3a 999999 \u5206\u949f\u3002",
                    "intermediate_steps": [
                        (FakeAction("python_repl", "print('x')"), 'RESULT_JSON:{"total_minutes":5722}')
                    ],
                }
            )
        ]
    )

    result = run_query(
        TASK4_FILE,
        "\u8ba1\u7b97\u6240\u6709\u7535\u5f71\u7684\u603b\u65f6\u957f",
        require_online=True,
        emit_logs=False,
        online_executor_factory=factory,
    )

    assert result["output"] == "\u6240\u6709\u7535\u5f71\u7684\u603b\u65f6\u957f\u4e3a 5722 \u5206\u949f\u3002"
    assert result["task4_facts"] == {"total_minutes": 5722}
    assert factory.executors[0].calls == 1


def test_run_query_recovers_iteration_limit_with_complete_observation() -> None:
    factory = SequencedFactory(
        [
            FakeExecutor(
                {
                    "output": "Agent stopped due to iteration limit.",
                    "intermediate_steps": [
                        (FakeAction("python_repl", "print('x')"), 'RESULT_JSON:{"total_minutes":5722}')
                    ],
                }
            )
        ]
    )

    result = run_query(
        TASK4_FILE,
        "\u8bf7\u8ba1\u7b97\u7535\u5f71\u7684\u603b\u65f6\u957f\uff0c\u5e76\u7ed9\u6211\u603b\u5206\u949f\u6570",
        require_online=True,
        emit_logs=False,
        online_executor_factory=factory,
    )

    assert result["output"] == "\u6240\u6709\u7535\u5f71\u7684\u603b\u65f6\u957f\u4e3a 5722 \u5206\u949f\u3002"
    assert factory.executors[0].calls == 1


def test_chart_request_without_plot_chart_triggers_one_compensation(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)

    first = FakeExecutor(
        {
            "output": "\u5df2\u7ecf\u751f\u6210\u67f1\u72b6\u56fe\u3002",
            "intermediate_steps": [
                (
                    FakeAction("python_repl", "counts = df['type'].value_counts()"),
                    'RESULT_JSON:{"movie":56,"tv_show":43}',
                )
            ],
        }
    )
    second = FakeExecutor(
        {
            "output": "\u56fe\u8868\u5df2\u8865\u5145\u3002",
            "intermediate_steps": [
                (
                    FakeAction("plot_chart", "counts.plot(kind='bar')"),
                    f"\u7ed8\u56fe\u6210\u529f\uff0c\u5df2\u4fdd\u5b58\u5230 {settings.plot_file}",
                )
            ],
        },
        plot_path=settings.plot_file,
        plot_bytes=PNG_BYTES,
    )
    factory = SequencedFactory([first, second])

    result = run_query(
        TASK4_FILE,
        "\u7edf\u8ba1 Movie \u548c TV Show \u7684\u6570\u91cf\u5e76\u751f\u6210\u67f1\u72b6\u56fe",
        require_online=True,
        emit_logs=False,
        online_executor_factory=factory,
    )

    assert first.calls == 1
    assert second.calls == 1
    assert result["tool_names"] == ["python_repl", "plot_chart"]
    assert settings.plot_file.exists() and settings.plot_file.stat().st_size > 0
    assert "\u67f1\u72b6\u56fe\u5df2\u751f\u6210" in result["output"]
    assert result["run_status"] == "success"


def test_plot_chart_success_requires_fresh_png(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    settings.plot_file.write_bytes(PNG_BYTES)
    monkeypatch.setattr("src.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)

    stale_result = {
        "output": "\u56fe\u8868\u5df2\u751f\u6210\u3002",
        "intermediate_steps": [
            (FakeAction("python_repl", "counts = df['type'].value_counts()"), 'RESULT_JSON:{"movie":56,"tv_show":43}'),
            (FakeAction("plot_chart", "counts.plot(kind='bar')"), f"\u7ed8\u56fe\u6210\u529f\uff0c\u5df2\u4fdd\u5b58\u5230 {settings.plot_file}"),
        ],
    }
    factory = SequencedFactory([FakeExecutor(stale_result), FakeExecutor(stale_result)])

    result = run_query(
        TASK4_FILE,
        "\u7edf\u8ba1 Movie \u548c TV Show \u7684\u6570\u91cf\u5e76\u751f\u6210\u67f1\u72b6\u56fe",
        require_online=True,
        emit_logs=False,
        online_executor_factory=factory,
    )

    assert result["output"] == PARTIAL_CHART_MESSAGE
    assert result["run_status"] == "partial_success"


def test_compensation_failure_does_not_claim_chart_generated(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)

    repeated = {
        "output": "\u67f1\u72b6\u56fe\u5df2\u751f\u6210\u3002",
        "intermediate_steps": [
            (
                FakeAction("python_repl", "counts = df['type'].value_counts()"),
                'RESULT_JSON:{"movie":56,"tv_show":43}',
            ),
            (
                FakeAction("python_repl", "counts = df['type'].value_counts()"),
                'RESULT_JSON:{"movie":56,"tv_show":43}',
            ),
        ],
    }
    factory = SequencedFactory([FakeExecutor(repeated), FakeExecutor(repeated)])

    result = run_query(
        TASK4_FILE,
        "\u8bf7\u753b\u4e00\u4e2a Movie \u548c TV Show \u6570\u91cf\u7684 chart",
        require_online=True,
        emit_logs=False,
        online_executor_factory=factory,
    )

    assert result["output"] == PARTIAL_CHART_MESSAGE
    assert result["run_status"] == "partial_success"
    assert result["tool_names"] == ["python_repl"]
    assert result["output"] != "\u67f1\u72b6\u56fe\u5df2\u751f\u6210\u3002"


def test_duplicate_tool_calls_are_deduplicated(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)

    executor = FakeExecutor(
        {
            "output": "\u56fe\u8868\u5df2\u751f\u6210\u3002",
            "intermediate_steps": [
                (FakeAction("python_repl", "counts = df['type'].value_counts()"), 'RESULT_JSON:{"movie":56,"tv_show":43}'),
                (FakeAction("python_repl", "counts = df['type'].value_counts()"), 'RESULT_JSON:{"movie":56,"tv_show":43}'),
                (FakeAction("plot_chart", "counts.plot(kind='bar')"), f"\u7ed8\u56fe\u6210\u529f\uff0c\u5df2\u4fdd\u5b58\u5230 {settings.plot_file}"),
            ],
        },
        plot_path=settings.plot_file,
        plot_bytes=PNG_BYTES,
    )
    factory = SequencedFactory([executor])

    result = run_query(
        TASK4_FILE,
        "\u7edf\u8ba1 Movie \u548c TV Show \u7684\u6570\u91cf\u5e76\u751f\u6210\u67f1\u72b6\u56fe",
        require_online=True,
        emit_logs=False,
        online_executor_factory=factory,
    )

    assert result["tool_names"] == ["python_repl", "plot_chart"]
    assert len(result["intermediate_steps"]) == 2


def test_non_chart_request_does_not_force_plot_chart() -> None:
    executor = FakeExecutor(
        {
            "output": "\u6240\u6709\u7535\u5f71\u7684\u603b\u65f6\u957f\u4e3a 5722 \u5206\u949f\u3002",
            "intermediate_steps": [
                (FakeAction("python_repl", "print('minutes')"), 'RESULT_JSON:{"total_minutes":5722}')
            ],
        }
    )
    factory = SequencedFactory([executor])

    result = run_query(
        TASK4_FILE,
        "\u8ba1\u7b97\u6240\u6709\u7535\u5f71\u7684\u603b\u65f6\u957f",
        require_online=True,
        emit_logs=False,
        online_executor_factory=factory,
    )

    assert result["output"] == "\u6240\u6709\u7535\u5f71\u7684\u603b\u65f6\u957f\u4e3a 5722 \u5206\u949f\u3002"
    assert result["run_status"] == "success"
    assert executor.calls == 1


def test_evaluate_case_treats_recovered_observation_as_success() -> None:
    case = EvalCase(
        id="task4_d_recovered",
        category="task4",
        query="\u627e\u51fa\u65f6\u957f\u57283\u523020\u5c0f\u65f6\u4e4b\u95f4\u7684\u7535\u5f71",
        expected=EvalExpected(
            required_values={"count": 1, "title": "King of Boys", "hours": 3.033333},
            numeric_tolerance=1e-6,
            required_tools=["python_repl"],
            allowed_tools=["get_column_info", "python_repl", "filter_data"],
            expected_status="success",
        ),
    )

    def fake_run_query(*args, **kwargs):
        return {
            "output": "\u65f6\u957f\u5728 3 \u5230 20 \u5c0f\u65f6\u4e4b\u95f4\u7684\u7535\u5f71\u5171\u6709 1 \u90e8\uff0c\u7b26\u5408\u6761\u4ef6\u7684\u662f\u300aKing of Boys\u300b\uff0c\u7ea6 3.033333 \u5c0f\u65f6\u3002",
            "tool_names": ["python_repl"],
            "task4_facts": {"count": 1, "title": "King of Boys", "hours": 3.033333},
            "normalized_from_observation": True,
            "intermediate_steps": [
                (FakeAction("python_repl", "bad()"), "Python \u6267\u884c\u5931\u8d25: invalid syntax"),
                (FakeAction("python_repl", "ok()"), 'RESULT_JSON:{"count":1,"title":"King of Boys","hours":3.033333}'),
            ],
            "used_fallback": False,
        }

    result = evaluate_case(case, TASK4_FILE, run_query_fn=fake_run_query)
    assert result.passed
    assert result.actual_status == "success"


def test_evaluate_case_rejects_stale_plot_file(tmp_path: Path, monkeypatch) -> None:
    plot_path = tmp_path / "plot.png"
    plot_path.write_text("old-plot", encoding="utf-8")

    class DummyEvalSettings:
        plot_file = plot_path

    monkeypatch.setattr("src.eval_runner.get_settings", lambda: DummyEvalSettings())

    case = EvalCase(
        id="task4_a_stale",
        category="task4",
        query="\u7edf\u8ba1 Movie \u548c TV Show \u7684\u6570\u91cf\u5e76\u751f\u6210\u67f1\u72b6\u56fe",
        expected=EvalExpected(
            required_values={"Movie": 56, "TV Show": 43},
            required_tools=["python_repl", "plot_chart"],
            allowed_tools=["python_repl", "plot_chart"],
            should_create_plot=True,
            expected_status="success",
        ),
    )

    def fake_run_query(*args, **kwargs):
        return {
            "output": "Movie \u6570\u91cf\u4e3a 56\uff0cTV Show \u6570\u91cf\u4e3a 43\uff0c\u67f1\u72b6\u56fe\u5df2\u751f\u6210\u5e76\u4fdd\u5b58\u81f3 outputs/plot.png\u3002",
            "tool_names": ["python_repl", "plot_chart"],
            "task4_facts": {"movie": 56, "tv_show": 43},
            "normalized_from_observation": True,
            "intermediate_steps": [
                (FakeAction("python_repl", "counts = df['type'].value_counts()"), 'RESULT_JSON:{"movie":56,"tv_show":43}'),
                (FakeAction("plot_chart", "counts.plot(kind='bar')"), "\u7ed8\u56fe\u6210\u529f\uff0c\u5df2\u4fdd\u5b58\u5230 outputs/plot.png"),
            ],
            "used_fallback": False,
        }

    result = evaluate_case(case, TASK4_FILE, run_query_fn=fake_run_query)
    assert not result.plot_ok
    assert "plot_not_updated" in result.failure_reasons


def test_detect_task4_intent_handles_chinese_and_english_variants() -> None:
    assert _detect_task4_intent("\u7edf\u8ba1 Movie \u548c TV Show \u7684\u6570\u91cf\u5e76\u751f\u6210\u67f1\u72b6\u56fe") == "a"
    assert _detect_task4_intent("What is the total runtime of all movies in minutes?") == "b"
    assert _detect_task4_intent("Among movies with more than 10 cast members, which one was released first?") == "c"
    assert _detect_task4_intent("Which movie lasts between 3 and 20 hours?") == "d"
