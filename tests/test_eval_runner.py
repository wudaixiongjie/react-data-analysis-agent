from __future__ import annotations

import json
from pathlib import Path

from src.eval_runner import (
    evaluate_case,
    evaluate_required_values,
    evaluate_tools,
    execute_suite,
    load_case_file,
    summarize_results,
)
from src.eval_models import EvalCase, EvalCaseResult, EvalExpected


class FakeRateLimitError(Exception):
    status_code = 429

    def __init__(self, message: str = "rate limited", retry_after: str | None = None) -> None:
        super().__init__(message)
        self.headers = {"Retry-After": retry_after} if retry_after is not None else {}


def _success_payload(**facts):
    return {
        "output": "ok",
        "tool_names": ["python_repl"],
        "used_fallback": False,
        "task4_facts": facts,
        "intermediate_steps": [],
    }


def test_load_case_file() -> None:
    cases = load_case_file(Path("evals/task4_cases.json"))
    assert len(cases) == 8
    assert cases[0].id == "task4_a_01"


def test_numeric_tolerance() -> None:
    case = EvalCase(
        id="tol",
        category="task4",
        query="q",
        expected=EvalExpected(required_values={"hours": 3.033333}, numeric_tolerance=1e-4),
    )
    ok, reasons = evaluate_required_values(case, {"hours": 3.03339}, "", [])
    assert ok
    assert reasons == []


def test_text_value_match() -> None:
    case = EvalCase(
        id="text",
        category="task4",
        query="q",
        expected=EvalExpected(required_values={"title": "Training Day"}),
    )
    ok, reasons = evaluate_required_values(case, {"title": "Training Day"}, "", [])
    assert ok
    assert reasons == []


def test_required_tools_check() -> None:
    case = EvalCase(
        id="tools",
        category="task4",
        query="q",
        expected=EvalExpected(required_tools=["python_repl"], allowed_tools=["python_repl", "plot_chart"]),
    )
    ok, reasons = evaluate_tools(case, ["python_repl", "plot_chart"])
    assert ok
    assert reasons == []


def test_plot_presence_check(tmp_path: Path, monkeypatch) -> None:
    plot_path = tmp_path / "plot.png"
    plot_path.write_text("plot", encoding="utf-8")

    class DummySettings:
        plot_file = plot_path

    monkeypatch.setattr("src.eval_runner.get_settings", lambda: DummySettings())

    case = EvalCase(
        id="plot",
        category="task4",
        query="q",
        expected=EvalExpected(should_create_plot=True),
    )

    def fake_run_query(*args, **kwargs):
        plot_path.write_text("plot2", encoding="utf-8")
        return {"output": "ok", "tool_names": ["plot_chart"], "intermediate_steps": [], "used_fallback": False}

    result = evaluate_case(case, "data/task4_netflix_data.csv", run_query_fn=fake_run_query)
    assert result.plot_ok


def test_case_exception_does_not_stop_suite(tmp_path: Path) -> None:
    case = EvalCase(
        id="boom",
        category="edge",
        query="q",
        expected=EvalExpected(expected_status="graceful_error"),
    )

    def fake_run_query(*args, **kwargs):
        raise RuntimeError("boom")

    result = evaluate_case(case, "data/task4_netflix_data.csv", run_query_fn=fake_run_query)
    assert not result.passed
    assert result.actual_status == "graceful_error"


def test_summary_metrics() -> None:
    results = [
        EvalCaseResult(
            id="1",
            category="task4",
            query="q1",
            passed=True,
            status_ok=True,
            answer_ok=True,
            tools_ok=True,
            plot_ok=True,
            actual_status="success",
            latency_sec=1.0,
            used_fallback=False,
        ),
        EvalCaseResult(
            id="2",
            category="task4",
            query="q2",
            passed=False,
            status_ok=False,
            answer_ok=False,
            tools_ok=True,
            plot_ok=False,
            actual_status="graceful_error",
            latency_sec=3.0,
            used_fallback=True,
        ),
    ]
    summary = summarize_results(results)
    assert summary.total_cases == 2
    assert summary.evaluable_cases == 2
    assert summary.successful_cases == 1
    assert summary.answer_accuracy == 0.5
    assert summary.tool_selection_accuracy == 1.0
    assert summary.average_latency == 2.0
    assert summary.fallback_rate == 0.5


def test_report_files_generated(tmp_path: Path) -> None:
    def fake_run_query(file_path: str, query: str, require_online: bool = False, emit_logs: bool = False):
        return _success_payload(movie=56, tv_show=43)

    report, json_path, md_path = execute_suite(
        file_path="data/task4_netflix_data.csv",
        suite="task4",
        max_cases=1,
        output_dir=tmp_path,
        run_query_fn=fake_run_query,
    )
    assert report.summary.total_cases == 1
    assert json_path.exists()
    assert md_path.exists()
    assert (tmp_path / "latest.json").exists()
    assert (tmp_path / "latest.md").exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["summary"]["total_cases"] == 1


def test_429_retries_with_exponential_backoff() -> None:
    case = EvalCase(id="rate", category="task4", query="q", expected=EvalExpected())
    calls = {"count": 0}
    waits: list[float] = []

    def fake_run_query(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] <= 2:
            raise FakeRateLimitError()
        return _success_payload()

    result = evaluate_case(case, "data/task4_netflix_data.csv", run_query_fn=fake_run_query, sleep_fn=waits.append)
    assert result.passed
    assert result.rate_limited
    assert calls["count"] == 3
    assert waits == [10.0, 20.0]


def test_429_retry_after_header_is_used() -> None:
    case = EvalCase(id="retry_after", category="task4", query="q", expected=EvalExpected())
    calls = {"count": 0}
    waits: list[float] = []

    def fake_run_query(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise FakeRateLimitError(retry_after="7")
        return _success_payload()

    result = evaluate_case(case, "data/task4_netflix_data.csv", run_query_fn=fake_run_query, sleep_fn=waits.append)
    assert result.passed
    assert waits == [7.0]


def test_retry_exhaustion_records_remote_error_and_suite_continues(tmp_path: Path, monkeypatch) -> None:
    cases = [
        EvalCase(id="rate", category="task4", query="rate", expected=EvalExpected()),
        EvalCase(id="ok", category="task4", query="ok", expected=EvalExpected()),
    ]
    monkeypatch.setattr("src.eval_runner.load_cases", lambda suite, max_cases=None: cases)

    def fake_run_query(file_path: str, query: str, **kwargs):
        if query == "rate":
            raise FakeRateLimitError()
        return _success_payload()

    report, _json_path, _md_path = execute_suite(
        file_path="data/task4_netflix_data.csv",
        suite="task4",
        output_dir=tmp_path,
        run_query_fn=fake_run_query,
        sleep_fn=lambda _seconds: None,
    )
    assert report.summary.total_cases == 2
    assert report.summary.successful_cases == 1
    assert report.summary.remote_error_count == 1
    assert report.summary.rate_limited_count == 1
    assert report.cases[0].actual_status == "remote_error"
    assert report.cases[1].passed


def test_partial_report_written_after_each_case(tmp_path: Path, monkeypatch) -> None:
    cases = [
        EvalCase(id="first", category="task4", query="first", expected=EvalExpected()),
        EvalCase(id="second", category="task4", query="second", expected=EvalExpected()),
    ]
    monkeypatch.setattr("src.eval_runner.load_cases", lambda suite, max_cases=None: cases)

    def fake_run_query(file_path: str, query: str, **kwargs):
        if query == "second":
            payload = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
            assert [case["id"] for case in payload["cases"]] == ["first"]
        return _success_payload()

    execute_suite(
        file_path="data/task4_netflix_data.csv",
        suite="task4",
        output_dir=tmp_path,
        run_query_fn=fake_run_query,
    )
    final_payload = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert [case["id"] for case in final_payload["cases"]] == ["first", "second"]


def test_resume_latest_skips_passed_cases(tmp_path: Path, monkeypatch) -> None:
    first_case = EvalCase(id="first", category="task4", query="first", expected=EvalExpected())
    second_case = EvalCase(id="second", category="task4", query="second", expected=EvalExpected())
    monkeypatch.setattr("src.eval_runner.load_cases", lambda suite, max_cases=None: [first_case] if max_cases == 1 else [first_case, second_case])

    called_queries: list[str] = []

    def fake_run_query(file_path: str, query: str, **kwargs):
        called_queries.append(query)
        return _success_payload()

    execute_suite(
        file_path="data/task4_netflix_data.csv",
        suite="task4",
        max_cases=1,
        output_dir=tmp_path,
        run_query_fn=fake_run_query,
    )
    execute_suite(
        file_path="data/task4_netflix_data.csv",
        suite="task4",
        output_dir=tmp_path,
        run_query_fn=fake_run_query,
        resume_latest=True,
    )
    assert called_queries == ["first", "second"]


def test_remote_error_excluded_from_answer_accuracy_denominator() -> None:
    results = [
        EvalCaseResult(
            id="remote",
            category="task4",
            query="q1",
            passed=False,
            status_ok=False,
            answer_ok=False,
            tools_ok=False,
            plot_ok=False,
            actual_status="remote_error",
            latency_sec=1.0,
            used_fallback=False,
            is_evaluable=False,
            remote_error=True,
            rate_limited=True,
        ),
        EvalCaseResult(
            id="ok",
            category="task4",
            query="q2",
            passed=True,
            status_ok=True,
            answer_ok=True,
            tools_ok=True,
            plot_ok=True,
            actual_status="success",
            latency_sec=1.0,
            used_fallback=False,
        ),
    ]
    summary = summarize_results(results)
    assert summary.total_cases == 2
    assert summary.evaluable_cases == 1
    assert summary.answer_accuracy == 1.0
    assert summary.remote_error_count == 1
    assert summary.rate_limited_count == 1
