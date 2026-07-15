"""Evaluation runner for the ReAct data analysis agent."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from time import perf_counter, sleep
from typing import Any, Callable

from .config import get_settings
from .eval_models import EvalCase, EvalCaseResult, EvalExpected, EvalReport, EvalSummary
from .main import run_query


CASE_DIR = Path(__file__).resolve().parent.parent / "evals"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "evals"
CASE_FILES = {
    "task4": CASE_DIR / "task4_cases.json",
    "paraphrase": CASE_DIR / "paraphrase_cases.json",
    "edge": CASE_DIR / "edge_cases.json",
}
OUTPUT_TRUNCATE = 500
OBSERVATION_TRUNCATE = 400
NO_MATCH_MARKERS = ("NO_MATCH", "没有匹配", "没有找到符合条件", "结果为空", "空结果")
ERROR_MARKERS = ("失败", "error", "Error", "unsupported", "不支持", "未找到数据文件", "FileNotFoundError")
REMOTE_EXCEPTION_NAMES = {
    "APIConnectionError",
    "APIError",
    "APITimeoutError",
    "AuthenticationError",
    "PermissionDeniedError",
    "RateLimitError",
    "APIStatusError",
}
DEFAULT_429_BACKOFFS = (10.0, 20.0, 40.0)


class RemoteEvalError(Exception):
    """Remote model failure captured by the eval runner."""

    def __init__(self, message: str, status_code: int | None = None, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.rate_limited = rate_limited


def build_parser() -> argparse.ArgumentParser:
    """Build CLI arguments."""
    parser = argparse.ArgumentParser(description="Run evaluation suites for the data analysis agent.")
    parser.add_argument("--file", required=True, help="CSV/XLSX file used by the evaluation suite.")
    parser.add_argument("--suite", choices=["task4", "paraphrase", "edge", "all"], default="all")
    parser.add_argument("--require-online", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--delay-seconds", type=float, default=3.0, help="Delay between online eval cases.")
    parser.add_argument("--resume-latest", action="store_true", help="Resume from outputs/evals/latest.json.")
    return parser


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _normalize_key(value: str) -> str:
    return value.lower().replace(" ", "").replace("_", "")


def load_case_file(path: Path) -> list[EvalCase]:
    """Load one JSON case file."""
    raw_cases = json.loads(path.read_text(encoding="utf-8"))
    cases: list[EvalCase] = []
    for raw in raw_cases:
        expected = EvalExpected(**raw["expected"])
        cases.append(
            EvalCase(
                id=raw["id"],
                category=raw["category"],
                query=raw["query"],
                expected=expected,
                file=raw.get("file"),
            )
        )
    return cases


def load_cases(suite: str, max_cases: int | None = None) -> list[EvalCase]:
    """Load requested suites."""
    suites = list(CASE_FILES) if suite == "all" else [suite]
    cases: list[EvalCase] = []
    for suite_name in suites:
        cases.extend(load_case_file(CASE_FILES[suite_name]))
    if max_cases is not None:
        return cases[:max_cases]
    return cases


def _classify_status(
    output: str,
    observations: list[str],
    facts: dict[str, Any] | None = None,
    normalized_from_observation: bool = False,
    exception: Exception | None = None,
) -> str:
    if isinstance(exception, RemoteEvalError):
        return "remote_error"
    if exception is not None:
        return "graceful_error"
    if normalized_from_observation and facts:
        return "success"
    combined = "\n".join([output, *observations])
    if any(marker in combined for marker in ERROR_MARKERS):
        return "graceful_error"
    if any(marker in combined for marker in NO_MATCH_MARKERS):
        return "no_match"
    return "success"


def _match_value(expected_key: str, expected_value: Any, facts: dict[str, Any], text: str, tolerance: float) -> bool:
    normalized_facts = {_normalize_key(key): value for key, value in facts.items()}
    normalized_key = _normalize_key(expected_key)
    if normalized_key in normalized_facts:
        actual_value = normalized_facts[normalized_key]
        if isinstance(expected_value, (int, float)) and isinstance(actual_value, (int, float)):
            return math.isclose(float(actual_value), float(expected_value), rel_tol=0.0, abs_tol=tolerance)
        return str(expected_value) == str(actual_value)
    if isinstance(expected_value, (int, float)):
        return str(expected_value) in text
    return str(expected_value) in text


def evaluate_required_values(case: EvalCase, facts: dict[str, Any], output: str, observations: list[str]) -> tuple[bool, list[str]]:
    """Check answer values."""
    reasons: list[str] = []
    combined = "\n".join([output, *observations])
    for key, expected_value in case.expected.required_values.items():
        if not _match_value(key, expected_value, facts, combined, case.expected.numeric_tolerance):
            reasons.append(f"missing_or_incorrect_value:{key}")
    return (not reasons), reasons


def evaluate_tools(case: EvalCase, tool_names: list[str]) -> tuple[bool, list[str]]:
    """Check tool usage."""
    reasons: list[str] = []
    tool_names = [tool for tool in tool_names if not tool.startswith("_")]
    missing = [tool for tool in case.expected.required_tools if tool not in tool_names]
    if missing:
        reasons.append("missing_tools:" + ",".join(missing))
    if case.expected.allowed_tools is not None:
        disallowed = [tool for tool in tool_names if tool not in case.expected.allowed_tools]
        if disallowed:
            reasons.append("disallowed_tools:" + ",".join(disallowed))
    return (not reasons), reasons


def evaluate_plot(case: EvalCase, before_state: tuple[bool, int, int], plot_path: Path) -> tuple[bool, list[str]]:
    """Check plot output."""
    if not case.expected.should_create_plot:
        return True, []
    _existed_before, size_before, mtime_before = before_state
    if not plot_path.exists():
        return False, ["plot_missing"]
    if plot_path.stat().st_size <= 0:
        return False, ["plot_empty"]
    changed = plot_path.stat().st_size != size_before or plot_path.stat().st_mtime_ns != mtime_before
    if not changed:
        return False, ["plot_not_updated"]
    return True, []


def _observations_from_result(result: dict[str, Any]) -> list[str]:
    observations: list[str] = []
    for _action, observation in result.get("intermediate_steps", []):
        observations.append(_truncate(str(observation), OBSERVATION_TRUNCATE))
    return observations


def _facts_from_result(result: dict[str, Any]) -> dict[str, Any]:
    facts = result.get("task4_facts")
    if isinstance(facts, dict):
        return facts
    return {}


def _unwrap_exception(exc: BaseException) -> BaseException:
    cause = getattr(exc, "__cause__", None)
    return cause if cause is not None else exc


def _status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is not None:
        try:
            return int(status)
        except (TypeError, ValueError):
            return None
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is not None:
        try:
            return int(status)
        except (TypeError, ValueError):
            return None
    return None


def _get_header(exc: BaseException, name: str) -> str | None:
    headers = getattr(exc, "headers", None)
    response = getattr(exc, "response", None)
    if headers is None and response is not None:
        headers = getattr(response, "headers", None)
    if headers is None:
        return None
    if hasattr(headers, "get"):
        return headers.get(name) or headers.get(name.lower()) or headers.get(name.title())
    return None


def _retry_after_seconds(exc: BaseException) -> float | None:
    value = _get_header(exc, "Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


def _is_remote_exception(exc: BaseException) -> bool:
    if _status_code(exc) is not None:
        return True
    return type(exc).__name__ in REMOTE_EXCEPTION_NAMES


def _format_remote_error(exc: BaseException) -> str:
    status = _status_code(exc)
    message = _truncate(str(exc).replace("\n", " "), 220)
    if status is not None:
        return f"status={status} error={message}"
    return f"error={type(exc).__name__}: {message}"


def evaluate_case(
    case: EvalCase,
    default_file: str,
    require_online: bool = False,
    run_query_fn: Callable[..., dict[str, Any]] = run_query,
    max_remote_retries: int = 3,
    sleep_fn: Callable[[float], None] = sleep,
) -> EvalCaseResult:
    """Run one case and score it."""
    plot_path = get_settings().plot_file
    before_state = (
        plot_path.exists(),
        plot_path.stat().st_size if plot_path.exists() else -1,
        plot_path.stat().st_mtime_ns if plot_path.exists() else -1,
    )
    start = perf_counter()
    exception: Exception | None = None
    result: dict[str, Any] = {}
    retries = 0
    saw_rate_limit = False

    while True:
        try:
            result = run_query_fn(case.file or default_file, case.query, require_online=require_online, emit_logs=False)
            exception = None
            break
        except BaseException as exc:  # noqa: BLE001
            unwrapped = _unwrap_exception(exc)
            status = _status_code(unwrapped)
            if status == 429:
                saw_rate_limit = True
                if retries < max_remote_retries:
                    wait_seconds = _retry_after_seconds(unwrapped) or DEFAULT_429_BACKOFFS[min(retries, len(DEFAULT_429_BACKOFFS) - 1)]
                    sleep_fn(wait_seconds)
                    retries += 1
                    continue
                exception = RemoteEvalError(_format_remote_error(unwrapped), status_code=429, rate_limited=True)
                break
            if _is_remote_exception(unwrapped):
                exception = RemoteEvalError(_format_remote_error(unwrapped), status_code=status, rate_limited=False)
                break
            exception = RuntimeError(str(exc)) if isinstance(exc, SystemExit) else exc
            break

    latency = perf_counter() - start
    remote_error = isinstance(exception, RemoteEvalError)
    rate_limited = bool(saw_rate_limit or (remote_error and exception.rate_limited))

    output = _truncate("" if exception else str(result.get("output", "")), OUTPUT_TRUNCATE)
    tool_names = [] if exception else list(result.get("tool_names", []))
    observations = [] if exception else _observations_from_result(result)
    facts = {} if exception else _facts_from_result(result)
    actual_status = _classify_status(output, observations, facts=facts, normalized_from_observation=bool(result.get("normalized_from_observation", False)) if not exception else False, exception=exception)

    status_ok = actual_status == case.expected.expected_status
    answer_ok, answer_reasons = evaluate_required_values(case, facts, output, observations)
    tools_ok, tool_reasons = evaluate_tools(case, tool_names)
    plot_ok, plot_reasons = evaluate_plot(case, before_state, plot_path)
    failure_reasons = answer_reasons + tool_reasons + plot_reasons
    if not status_ok:
        failure_reasons.append(f"unexpected_status:{actual_status}")
    if exception is not None:
        prefix = "remote_error:" if remote_error else "exception:"
        failure_reasons.append(prefix + _truncate(str(exception), 180))

    is_evaluable = not remote_error
    passed = status_ok and answer_ok and tools_ok and plot_ok and exception is None
    return EvalCaseResult(
        id=case.id,
        category=case.category,
        query=case.query,
        passed=passed,
        status_ok=status_ok,
        answer_ok=answer_ok and status_ok and is_evaluable,
        tools_ok=tools_ok and is_evaluable,
        plot_ok=plot_ok and is_evaluable,
        actual_status=actual_status,
        latency_sec=latency,
        used_fallback=bool(result.get("used_fallback", False)) if not exception else False,
        is_evaluable=is_evaluable,
        remote_error=remote_error,
        rate_limited=rate_limited,
        tool_names=tool_names,
        failure_reasons=failure_reasons,
        output_excerpt=output,
        expected={
            "required_values": case.expected.required_values,
            "numeric_tolerance": case.expected.numeric_tolerance,
            "required_tools": case.expected.required_tools,
            "allowed_tools": case.expected.allowed_tools,
            "should_create_plot": case.expected.should_create_plot,
            "expected_status": case.expected.expected_status,
        },
        facts=facts,
        observations=observations,
    )


def summarize_results(results: list[EvalCaseResult]) -> EvalSummary:
    """Build aggregate metrics."""
    total = len(results)
    evaluable_results = [item for item in results if item.is_evaluable]
    evaluable_total = len(evaluable_results)
    successful = sum(1 for item in results if item.passed)
    answer_accuracy = (sum(1 for item in evaluable_results if item.answer_ok) / evaluable_total) if evaluable_total else 0.0
    tool_accuracy = (sum(1 for item in evaluable_results if item.tools_ok) / evaluable_total) if evaluable_total else 0.0
    plot_cases = [item for item in evaluable_results if item.expected.get("should_create_plot")]
    plot_success_rate = (sum(1 for item in plot_cases if item.plot_ok) / len(plot_cases)) if plot_cases else 1.0
    latencies = sorted(item.latency_sec for item in results)
    average_latency = sum(latencies) / total if total else 0.0
    p95_index = max(0, math.ceil(0.95 * total) - 1) if total else 0
    p95_latency = latencies[p95_index] if total else 0.0
    fallback_rate = sum(1 for item in evaluable_results if item.used_fallback) / evaluable_total if evaluable_total else 0.0
    failed_ids = [item.id for item in results if not item.passed]
    return EvalSummary(
        total_cases=total,
        evaluable_cases=evaluable_total,
        successful_cases=successful,
        answer_accuracy=answer_accuracy,
        tool_selection_accuracy=tool_accuracy,
        plot_success_rate=plot_success_rate,
        average_latency=average_latency,
        p95_latency=p95_latency,
        fallback_rate=fallback_rate,
        remote_error_count=sum(1 for item in results if item.remote_error),
        rate_limited_count=sum(1 for item in results if item.rate_limited),
        failed_case_ids=failed_ids,
    )


def _report_markdown(report: EvalReport) -> str:
    lines = [
        f"# Eval Report: {report.run_id}",
        "",
        f"- Suite: `{report.suite}`",
        f"- File: `{report.file}`",
        f"- Require online: `{report.require_online}`",
        f"- Total cases: `{report.summary.total_cases}`",
        f"- Evaluable cases: `{report.summary.evaluable_cases}`",
        f"- Successful cases: `{report.summary.successful_cases}`",
        f"- Answer accuracy: `{report.summary.answer_accuracy:.2%}`",
        f"- Tool selection accuracy: `{report.summary.tool_selection_accuracy:.2%}`",
        f"- Plot success rate: `{report.summary.plot_success_rate:.2%}`",
        f"- Average latency: `{report.summary.average_latency:.3f}s`",
        f"- P95 latency: `{report.summary.p95_latency:.3f}s`",
        f"- Fallback rate: `{report.summary.fallback_rate:.2%}`",
        f"- Remote error count: `{report.summary.remote_error_count}`",
        f"- Rate limited count: `{report.summary.rate_limited_count}`",
        f"- Failed case IDs: `{', '.join(report.summary.failed_case_ids) if report.summary.failed_case_ids else 'NONE'}`",
        "",
        "## Cases",
    ]
    for case in report.cases:
        lines.extend(
            [
                f"### {case.id}",
                f"- Query: {case.query}",
                f"- Passed: `{case.passed}`",
                f"- Status: `{case.actual_status}`",
                f"- Evaluable: `{case.is_evaluable}`",
                f"- Tools: `{', '.join(case.tool_names) if case.tool_names else 'NONE'}`",
                f"- Output: `{case.output_excerpt}`",
                f"- Failure reasons: `{'; '.join(case.failure_reasons) if case.failure_reasons else 'NONE'}`",
                "",
            ]
        )
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(text, encoding="utf-8")
    temp_path.replace(path)


def write_reports(report: EvalReport, output_dir: Path) -> tuple[Path, Path]:
    """Write JSON/Markdown reports and latest copies."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{report.run_id}.json"
    md_path = output_dir / f"{report.run_id}.md"
    latest_json = output_dir / "latest.json"
    latest_md = output_dir / "latest.md"

    json_text = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    md_text = _report_markdown(report)
    _atomic_write_text(json_path, json_text)
    _atomic_write_text(md_path, md_text)
    shutil.copyfile(json_path, latest_json)
    shutil.copyfile(md_path, latest_md)
    return json_path, md_path


def _case_result_from_dict(raw: dict[str, Any]) -> EvalCaseResult:
    defaults = {
        "is_evaluable": not raw.get("remote_error", False),
        "remote_error": False,
        "rate_limited": False,
        "tool_names": [],
        "failure_reasons": [],
        "output_excerpt": "",
        "expected": {},
        "facts": {},
        "observations": [],
    }
    payload = {**defaults, **raw}
    return EvalCaseResult(**payload)


def _load_resume_results(output_dir: Path, suite: str, file_path: str, require_online: bool) -> tuple[str | None, dict[str, EvalCaseResult]]:
    latest_json = output_dir / "latest.json"
    if not latest_json.exists():
        return None, {}
    try:
        payload = json.loads(latest_json.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None, {}
    if payload.get("suite") != suite or payload.get("file") != file_path or payload.get("require_online") != require_online:
        return None, {}
    reusable: dict[str, EvalCaseResult] = {}
    for raw_case in payload.get("cases", []):
        result = _case_result_from_dict(raw_case)
        if result.passed:
            reusable[result.id] = result
    return payload.get("run_id"), reusable


def _build_report(run_id: str, suite: str, file_path: str, require_online: bool, results: list[EvalCaseResult]) -> EvalReport:
    return EvalReport(
        run_id=run_id,
        suite=suite,
        file=file_path,
        require_online=require_online,
        summary=summarize_results(results),
        cases=results,
    )


def execute_suite(
    file_path: str,
    suite: str,
    require_online: bool = False,
    max_cases: int | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    run_query_fn: Callable[..., dict[str, Any]] = run_query,
    delay_seconds: float = 0.0,
    resume_latest: bool = False,
    sleep_fn: Callable[[float], None] = sleep,
) -> tuple[EvalReport, Path, Path]:
    """Execute one suite and write reports."""
    cases = load_cases(suite, max_cases=max_cases)
    resume_run_id: str | None = None
    reusable_results: dict[str, EvalCaseResult] = {}
    if resume_latest:
        resume_run_id, reusable_results = _load_resume_results(output_dir, suite, file_path, require_online)

    run_id = resume_run_id or datetime.now().strftime("eval_%Y%m%d_%H%M%S")
    results_by_id: dict[str, EvalCaseResult] = {}
    json_path = output_dir / f"{run_id}.json"
    md_path = output_dir / f"{run_id}.md"

    for index, case in enumerate(cases):
        if case.id in reusable_results:
            results_by_id[case.id] = reusable_results[case.id]
        else:
            results_by_id[case.id] = evaluate_case(
                case,
                file_path,
                require_online=require_online,
                run_query_fn=run_query_fn,
                sleep_fn=sleep_fn,
            )
            ordered_results = [results_by_id[item.id] for item in cases if item.id in results_by_id]
            report = _build_report(run_id, suite, file_path, require_online, ordered_results)
            json_path, md_path = write_reports(report, output_dir)
            remaining_cases = any(item.id not in results_by_id for item in cases[index + 1 :])
            if delay_seconds > 0 and remaining_cases:
                sleep_fn(delay_seconds)

    ordered_results = [results_by_id[item.id] for item in cases if item.id in results_by_id]
    report = _build_report(run_id, suite, file_path, require_online, ordered_results)
    json_path, md_path = write_reports(report, output_dir)
    return report, json_path, md_path


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    report, json_path, md_path = execute_suite(
        file_path=args.file,
        suite=args.suite,
        require_online=args.require_online,
        max_cases=args.max_cases,
        output_dir=Path(args.output_dir),
        delay_seconds=args.delay_seconds,
        resume_latest=args.resume_latest,
    )
    print(f"Total cases: {report.summary.total_cases}")
    print(f"Evaluable cases: {report.summary.evaluable_cases}")
    print(f"Successful cases: {report.summary.successful_cases}")
    print(f"Answer accuracy: {report.summary.answer_accuracy:.2%}")
    print(f"Tool selection accuracy: {report.summary.tool_selection_accuracy:.2%}")
    print(f"Remote error count: {report.summary.remote_error_count}")
    print(f"Rate limited count: {report.summary.rate_limited_count}")
    print(f"Fallback rate: {report.summary.fallback_rate:.2%}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")


if __name__ == "__main__":
    main()
