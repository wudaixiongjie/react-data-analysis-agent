"""CLI entry point."""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from openai import APIConnectionError, APIError, APITimeoutError, AuthenticationError, PermissionDeniedError

from .agent import create_agent_executor, create_offline_agent_executor
from .config import Settings, get_settings
from .data_loader import load_data, resolve_data_path
from .run_logging import (
    activate_run,
    classify_tool_status,
    deactivate_run,
    finalize_run,
    has_tool_error,
    start_run,
    update_run_data_file,
)


DEFAULT_QUERY = (
    "\u8bf7\u4e25\u683c\u6309\u8fd9\u4e2a\u987a\u5e8f\u5b8c\u6210\u4efb\u52a1\uff1a\u5148\u8c03\u7528 get_column_info\uff0c"
    "\u518d\u8c03\u7528 get_statistics\uff08\u7edf\u8ba1 type \u5217\uff09\uff0c\u6700\u540e\u751f\u6210\u56fe\u8868\u3002"
    "\u56fe\u8868\u8bf7\u5c55\u793a type \u5217\u4e2d Movie \u548c TV Show \u7684\u6570\u91cf\uff0c\u5e76\u4fdd\u5b58\u5230 outputs/plot.png\u3002"
    "\u6700\u7ec8\u7528\u4e2d\u6587\u603b\u7ed3\u3002"
)
REMOTE_EXCEPTIONS = (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
)
CHART_KEYWORDS_EN = ("chart", "plot", "bar chart", "line chart")
CHART_KEYWORDS_ZH = ("\u56fe\u8868", "\u7ed8\u56fe", "\u67f1\u72b6\u56fe", "\u6298\u7ebf\u56fe")
PARTIAL_CHART_MESSAGE = "\u7edf\u8ba1\u6210\u529f\uff0c\u4f46\u56fe\u8868\u751f\u6210\u5931\u8d25\u3002"
CHART_FAILURE_MESSAGE = "\u56fe\u8868\u751f\u6210\u5931\u8d25\u3002"


@dataclass(frozen=True)
class PlotSnapshot:
    exists: bool
    size: int
    mtime_ns: int


def build_parser() -> argparse.ArgumentParser:
    """Build CLI arguments."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="LangChain ReAct data analysis agent")
    parser.add_argument(
        "--file",
        default=str(Path("data") / settings.default_data_file.name),
        help="CSV or XLSX file path. Defaults to data/sample_netflix_data.csv.",
    )
    parser.add_argument(
        "--query",
        "--question",
        dest="query",
        default=DEFAULT_QUERY,
        help="Natural-language question for the agent.",
    )
    parser.add_argument(
        "--require-online",
        action="store_true",
        help="Exit non-zero if the remote model fails instead of using offline fallback.",
    )
    parser.add_argument(
        "--no-run-log",
        action="store_true",
        help="Disable structured run log output for this query.",
    )
    return parser


def _print_runtime_config(settings: Settings) -> None:
    print(f"provider={settings.llm_provider}")
    print(f"model={settings.llm_model}")
    print(f"base_url={settings.llm_base_url}")


def _format_remote_error(exc: Exception) -> str:
    status_code = getattr(exc, "status_code", None)
    message = str(exc).strip().replace("\n", " ")
    if status_code is not None:
        return f"status={status_code} error={message}"
    return f"error={type(exc).__name__}: {message}"


def _normalize_query_text(query: str) -> str:
    return re.sub(r"\s+", " ", query.lower()).strip()


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(pattern in text for pattern in patterns)


def _is_chart_request(query: str) -> bool:
    normalized = _normalize_query_text(query)
    compact = query.replace(" ", "")
    return _contains_any(normalized, CHART_KEYWORDS_EN) or _contains_any(compact, CHART_KEYWORDS_ZH)


def _detect_task4_intent(query: str) -> str | None:
    normalized = _normalize_query_text(query)
    compact_query = query.replace(" ", "")

    if "movie" in normalized and "tv show" in normalized and _is_chart_request(query):
        return "a"
    if "\u7535\u5f71" in query and _contains_any(query, ("\u603b\u65f6\u957f", "\u603b\u5206\u949f\u6570")):
        return "b"
    if _contains_any(normalized, ("movie", "movies")) and _contains_any(
        normalized,
        ("total runtime", "total duration", "total minutes", "runtime in minutes"),
    ):
        return "b"
    if _contains_any(
        compact_query,
        ("\u6f14\u5458\u4eba\u6570\u5927\u4e8e10", "\u6f14\u5458\u4eba\u6570\u8d85\u8fc710", "\u6f14\u5458\u8d85\u8fc710\u4eba", "\u6f14\u5458\u6570\u5927\u4e8e10"),
    ) and _contains_any(compact_query, ("\u4e0a\u6620\u6700\u65e9", "\u6700\u65e9\u4e0a\u6620")):
        return "c"
    if _contains_any(
        normalized,
        ("more than 10 cast", "over 10 cast", "cast > 10", "cast_count > 10", "more than 10 cast members"),
    ) and _contains_any(normalized, ("released first", "earliest", "first released")):
        return "c"
    if "\u7535\u5f71" in query and _contains_any(compact_query, ("3\u523020\u5c0f\u65f6", "3-20\u5c0f\u65f6", "3~20\u5c0f\u65f6", "3\u81f320\u5c0f\u65f6")):
        return "d"
    if _contains_any(normalized, ("between 3 and 20 hours", "3 to 20 hours", "3-20 hours")) and _contains_any(
        normalized,
        ("movie", "movies"),
    ):
        return "d"
    return None


def _expected_fact_keys(intent: str | None) -> tuple[str, ...]:
    if intent == "a":
        return ("movie", "tv_show")
    if intent == "b":
        return ("total_minutes",)
    if intent == "c":
        return ("director", "title")
    if intent == "d":
        return ("count", "title", "hours")
    return ()


def _has_required_facts(intent: str | None, facts: dict[str, Any] | None) -> bool:
    if intent is None or not isinstance(facts, dict):
        return False
    for key in _expected_fact_keys(intent):
        value = facts.get(key)
        if value is None:
            return False
        if isinstance(value, str) and not value.strip():
            return False
    return True


def _build_result_template(intent: str) -> str:
    if intent == "a":
        return (
            "Reference python_repl code template (Action Input must be raw code, not quoted or wrapped):\n"
            "import json\n"
            "counts = df[\"type\"].value_counts()\n"
            "print(\"RESULT_JSON:\" + json.dumps({\"movie\": int(counts.get(\"Movie\", 0)), \"tv_show\": int(counts.get(\"TV Show\", 0))}, ensure_ascii=False))"
        )
    if intent == "b":
        return (
            "Reference python_repl code template (Action Input must be raw code, not quoted or wrapped):\n"
            "import json\n"
            "movie_df = df[df[\"type\"] == \"Movie\"].copy()\n"
            "movie_df[\"duration_minutes\"] = pd.to_numeric(movie_df[\"duration\"].astype(str).str.extract(r\"(\\d+)\")[0], errors=\"coerce\")\n"
            "print(\"RESULT_JSON:\" + json.dumps({\"total_minutes\": int(movie_df[\"duration_minutes\"].dropna().sum())}, ensure_ascii=False))"
        )
    if intent == "c":
        return (
            "Reference python_repl code template (Action Input must be raw code, not quoted or wrapped):\n"
            "import json\n"
            "movie_df = df[df[\"type\"] == \"Movie\"].copy()\n"
            "movie_df[\"cast_count\"] = movie_df[\"cast\"].fillna(\"\").apply(lambda value: len([name for name in str(value).split(\",\") if name.strip()]))\n"
            "matched = movie_df[movie_df[\"cast_count\"] > 10].sort_values(\"release_year\")\n"
            "row = matched.iloc[0]\n"
            "print(\"RESULT_JSON:\" + json.dumps({\"director\": row[\"director\"], \"title\": row[\"title\"], \"release_year\": int(row[\"release_year\"])}, ensure_ascii=False))"
        )
    if intent == "d":
        return (
            "Reference python_repl code template (Action Input must be raw code, not quoted or wrapped):\n"
            "import json\n"
            "movie_df = df[df[\"type\"] == \"Movie\"].copy()\n"
            "movie_df[\"duration_hours\"] = pd.to_numeric(movie_df[\"duration\"].astype(str).str.extract(r\"(\\d+)\")[0], errors=\"coerce\") / 60\n"
            "matched = movie_df[(movie_df[\"duration_hours\"] >= 3) & (movie_df[\"duration_hours\"] <= 20)].sort_values(\"duration_hours\")\n"
            "row = matched.iloc[0]\n"
            "print(\"RESULT_JSON:\" + json.dumps({\"count\": int(len(matched)), \"title\": row[\"title\"], \"hours\": round(float(row[\"duration_hours\"]), 6)}, ensure_ascii=False))"
        )
    return ""


def _augment_query(query: str, intent: str | None) -> str:
    if intent == "a":
        return (
            f"{query}\n\n"
            "Execution rules:\n"
            "1. First use python_repl to compute df['type'].value_counts() and print one RESULT_JSON line with movie and tv_show.\n"
            "2. Then call plot_chart to generate the requested chart and save outputs/plot.png.\n"
            "3. Do not wrap Action Input in quotes, JSON, dicts, or code=.\n"
            "4. After you have RESULT_JSON and a successful plot observation, stop immediately and give the final answer in Chinese.\n"
            f"{_build_result_template(intent)}"
        )
    if intent == "b":
        return (
            f"{query}\n\n"
            "Execution rules:\n"
            "1. Use python_repl to filter Movie rows, strip the min suffix from duration, convert to numeric, and sum minutes.\n"
            "2. Print one RESULT_JSON line with total_minutes.\n"
            "3. Do not wrap Action Input in quotes, JSON, dicts, or code=.\n"
            "4. Final Answer must repeat the latest valid observation only.\n"
            f"{_build_result_template(intent)}"
        )
    if intent == "c":
        return (
            f"{query}\n\n"
            "Execution rules:\n"
            "1. Use python_repl to filter Movie rows, split cast by commas into cast_count, keep cast_count > 10, and sort by release_year ascending.\n"
            "2. Print one RESULT_JSON line with director, title, and release_year.\n"
            "3. Do not wrap Action Input in quotes, JSON, dicts, or code=.\n"
            "4. After you obtain RESULT_JSON, stop immediately and answer in Chinese.\n"
            f"{_build_result_template(intent)}"
        )
    if intent == "d":
        return (
            f"{query}\n\n"
            "Execution rules:\n"
            "1. Use python_repl to filter Movie rows, convert duration to minutes and then to hours, and keep 3 <= hours <= 20.\n"
            "2. Print one RESULT_JSON line with count, title, and hours rounded to 6 decimals.\n"
            "3. Do not wrap Action Input in quotes, JSON, dicts, or code=.\n"
            "4. Final Answer must repeat the latest valid observation only.\n"
            f"{_build_result_template(intent)}"
        )
    return query


def _snapshot_plot_file(plot_file: Path) -> PlotSnapshot:
    if not plot_file.exists():
        return PlotSnapshot(exists=False, size=0, mtime_ns=0)
    stat = plot_file.stat()
    return PlotSnapshot(exists=True, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _plot_updated_since(plot_file: Path, previous: PlotSnapshot) -> bool:
    if not plot_file.exists() or plot_file.stat().st_size <= 0:
        return False
    stat = plot_file.stat()
    if not previous.exists:
        return True
    return stat.st_size != previous.size or stat.st_mtime_ns != previous.mtime_ns


def _extract_result_json(result: dict[str, Any]) -> dict[str, Any] | None:
    for _action, observation in reversed(result.get("intermediate_steps", [])):
        if not isinstance(observation, str):
            continue
        for line in observation.splitlines():
            if "RESULT_JSON:" not in line:
                continue
            payload = line.split("RESULT_JSON:", 1)[1].strip()
            try:
                return json.loads(payload)
            except json.JSONDecodeError:
                try:
                    parsed = ast.literal_eval(payload)
                except (SyntaxError, ValueError):
                    continue
                if isinstance(parsed, dict):
                    return parsed
    return None


def _extract_tool_names(result: dict[str, Any]) -> list[str]:
    return [getattr(action, "tool", "") for action, _observation in result.get("intermediate_steps", [])]


def _extract_action_input(action: Any) -> str:
    value = getattr(action, "tool_input", "")
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return ""
    return str(value).strip()


def _observation_succeeded(observation: Any) -> bool:
    return classify_tool_status(observation) == "success"


def _dedupe_intermediate_steps(steps: list[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
    deduped: list[tuple[Any, Any]] = []
    seen_indices: dict[tuple[str, str], int] = {}
    for action, observation in steps:
        tool_name = getattr(action, "tool", "")
        tool_input = _extract_action_input(action)
        if tool_name and tool_input:
            key = (tool_name, tool_input)
            if key in seen_indices:
                previous_index = seen_indices[key]
                previous_observation = deduped[previous_index][1]
                if _observation_succeeded(observation) and not _observation_succeeded(previous_observation):
                    deduped[previous_index] = (action, observation)
                continue
            seen_indices[key] = len(deduped)
        deduped.append((action, observation))
    return deduped


def _dedupe_result_steps(result: dict[str, Any]) -> dict[str, Any]:
    steps = result.get("intermediate_steps", [])
    if isinstance(steps, list):
        result["intermediate_steps"] = _dedupe_intermediate_steps(steps)
    return result


def _dedupe_session_tools(session: Any) -> None:
    if session is None:
        return
    deduped = []
    seen_indices: dict[tuple[str, str], int] = {}
    for tool_call in session.tool_calls:
        key = (tool_call.name, tool_call.arguments_preview)
        if key[0] and key[1]:
            if key in seen_indices:
                previous_index = seen_indices[key]
                previous_call = deduped[previous_index]
                if tool_call.status == "success" and previous_call.status != "success":
                    deduped[previous_index] = tool_call
                continue
            seen_indices[key] = len(deduped)
        deduped.append(tool_call)
    session.tool_calls = deduped


def _has_successful_tool_call(result: dict[str, Any], tool_name: str) -> bool:
    for action, observation in result.get("intermediate_steps", []):
        if getattr(action, "tool", "") == tool_name and _observation_succeeded(observation):
            return True
    return False


def _has_complete_chart_result(result: dict[str, Any], settings: Settings, previous_plot: PlotSnapshot) -> bool:
    return _has_successful_tool_call(result, "plot_chart") and _plot_updated_since(settings.plot_file, previous_plot)


def _normalize_task4_output(
    intent: str | None,
    result: dict[str, Any],
    settings: Settings,
    previous_plot: PlotSnapshot,
) -> dict[str, Any]:
    if intent is None:
        return result

    facts = _extract_result_json(result)
    if not _has_required_facts(intent, facts):
        return result

    if intent == "a":
        if not _has_complete_chart_result(result, settings, previous_plot):
            return result
        movie = int(facts["movie"])
        tv_show = int(facts["tv_show"])
        result["output"] = f"Movie \u6570\u91cf\u4e3a {movie}\uff0cTV Show \u6570\u91cf\u4e3a {tv_show}\uff0c\u67f1\u72b6\u56fe\u5df2\u751f\u6210\u5e76\u4fdd\u5b58\u81f3 outputs/plot.png\u3002"
        result["validated_plot_path"] = str(settings.plot_file)
    elif intent == "b":
        result["output"] = f"\u6240\u6709\u7535\u5f71\u7684\u603b\u65f6\u957f\u4e3a {int(facts['total_minutes'])} \u5206\u949f\u3002"
    elif intent == "c":
        result["output"] = f"\u6f14\u5458\u4eba\u6570\u5927\u4e8e10\u7684\u7535\u5f71\u4e2d\uff0c\u4e0a\u6620\u6700\u65e9\u7684\u662f\u300a{facts['title']}\u300b\uff0c\u5bfc\u6f14\u662f {facts['director']}\u3002"
    elif intent == "d":
        result["output"] = (
            f"\u65f6\u957f\u5728 3 \u5230 20 \u5c0f\u65f6\u4e4b\u95f4\u7684\u7535\u5f71\u5171\u6709 {int(facts['count'])} \u90e8\uff0c"
            f"\u7b26\u5408\u6761\u4ef6\u7684\u662f\u300a{facts['title']}\u300b\uff0c\u7ea6 {round(float(facts['hours']), 6):.6f} \u5c0f\u65f6\u3002"
        )
    result["normalized_from_observation"] = True
    result["task4_facts"] = facts
    return result


def _has_complete_task4_result(
    intent: str | None,
    result: dict[str, Any],
    settings: Settings,
    previous_plot: PlotSnapshot,
) -> bool:
    facts = _extract_result_json(result)
    if not _has_required_facts(intent, facts):
        return False
    if intent == "a":
        return _has_complete_chart_result(result, settings, previous_plot)
    return True


def _build_retry_query(agent_query: str, intent: str | None, chart_required: bool) -> str:
    lines = [agent_query, "", "Correction requirement:"]
    lines.append("1. Reuse the latest valid observation as the only source of truth.")
    lines.append("2. Do not repeat the same successful tool with the same Action Input.")
    lines.append("3. Action Input must be raw tool input only, never quoted or wrapped.")
    if chart_required:
        lines.append(
            "4. This request requires a chart. Before finishing, you must call plot_chart successfully and create a new non-empty outputs/plot.png in this run."
        )
        lines.append("5. If the statistics are already available, do not recompute them. Call plot_chart next and then stop.")
        lines.append(f"6. If plotting still fails, say in Chinese: {PARTIAL_CHART_MESSAGE}")
    elif intent is not None:
        lines.append("4. Stop immediately after you obtain a valid RESULT_JSON for this task.")
    return "\n".join(lines)


def _merge_results(primary: dict[str, Any], follow_up: dict[str, Any]) -> dict[str, Any]:
    merged = dict(primary)
    merged_steps = list(primary.get("intermediate_steps", [])) + list(follow_up.get("intermediate_steps", []))
    merged.update({key: value for key, value in follow_up.items() if key not in {"intermediate_steps", "used_fallback", "output"}})
    merged["intermediate_steps"] = merged_steps
    merged["output"] = follow_up.get("output") or primary.get("output", "")
    merged["used_fallback"] = bool(primary.get("used_fallback", follow_up.get("used_fallback", False)))
    return _dedupe_result_steps(merged)


def _has_successful_non_plot_tool(result: dict[str, Any]) -> bool:
    for action, observation in result.get("intermediate_steps", []):
        if getattr(action, "tool", "") != "plot_chart" and _observation_succeeded(observation):
            return True
    return False


def _enforce_chart_result(
    result: dict[str, Any],
    settings: Settings,
    previous_plot: PlotSnapshot,
) -> tuple[dict[str, Any], str | None, str | None]:
    if not _has_complete_chart_result(result, settings, previous_plot):
        if _has_successful_non_plot_tool(result) or _extract_result_json(result):
            result["output"] = PARTIAL_CHART_MESSAGE
            result["validated_plot_path"] = None
            result["chart_generation_failed"] = True
            return result, "partial_success", PARTIAL_CHART_MESSAGE
        result["output"] = CHART_FAILURE_MESSAGE
        result["validated_plot_path"] = None
        result["chart_generation_failed"] = True
        return result, "validation_error", CHART_FAILURE_MESSAGE

    result["validated_plot_path"] = str(settings.plot_file)
    return result, None, None


def _resolve_final_status(result: dict[str, Any], tool_error_present: bool, status_override: str | None = None) -> str:
    if status_override:
        return status_override
    output = str(result.get("output", "")).strip()
    if output:
        return "success"
    if tool_error_present:
        return "tool_error"
    return "agent_error"


def run_query(
    file_path: str,
    query: str,
    require_online: bool = False,
    emit_logs: bool = True,
    online_executor_factory: Callable[[str, pd.DataFrame], Any] | None = None,
    offline_executor_factory: Callable[[str, pd.DataFrame], Any] | None = None,
    write_run_log: bool = True,
) -> dict[str, Any]:
    """Run one query through the same execution path used by the CLI."""
    settings = get_settings()
    session = start_run(
        query=query,
        data_file=file_path,
        provider=settings.llm_provider,
        model=settings.llm_model,
        require_online=require_online,
        output_dir=settings.outputs_dir / "runs",
        enabled=write_run_log,
    )
    token = activate_run(session)

    result: dict[str, Any] = {}
    final_status = "agent_error"
    final_error: str | None = None
    pending_exception: BaseException | None = None
    fallback_used = False
    plot_before_run = _snapshot_plot_file(settings.plot_file)

    try:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if emit_logs:
            _print_runtime_config(settings)

        resolved_path = resolve_data_path(file_path)
        update_run_data_file(session, str(resolved_path))
        dataframe = load_data(file_path)
        if emit_logs:
            print(f"Loaded data file: {resolved_path}")

        intent = _detect_task4_intent(query)
        chart_required = _is_chart_request(query)
        agent_query = _augment_query(query, intent)

        online_factory = online_executor_factory or (lambda _query, _dataframe: create_agent_executor())
        offline_factory = offline_executor_factory or (lambda current_query, current_df: create_offline_agent_executor(current_query, current_df))
        active_factory: Callable[[str, pd.DataFrame], Any] = online_factory

        try:
            agent_executor = online_factory(agent_query, dataframe)
        except ValueError as exc:
            final_status = "validation_error"
            final_error = str(exc)
            if require_online:
                if emit_logs:
                    print(f"\u5728\u7ebf\u9a8c\u6536\u5931\u8d25: model config error={exc}")
                pending_exception = SystemExit(1)
            else:
                if emit_logs:
                    print(f"\u6a21\u578b\u914d\u7f6e\u9519\u8bef\uff0c\u5207\u6362\u5230\u79bb\u7ebf\u515c\u5e95\u6a21\u5f0f: {exc}")
                active_factory = offline_factory
                result = active_factory(agent_query, dataframe).invoke({"input": agent_query})
                result["used_fallback"] = True
                fallback_used = True
        else:
            try:
                result = agent_executor.invoke({"input": agent_query})
                result["used_fallback"] = False
            except REMOTE_EXCEPTIONS as exc:
                final_status = "remote_error"
                final_error = _format_remote_error(exc)
                if require_online:
                    if emit_logs:
                        print(f"\u5728\u7ebf\u9a8c\u6536\u5931\u8d25: {final_error}")
                    pending_exception = SystemExit(1)
                else:
                    if emit_logs:
                        print(f"\u8fdc\u7aef\u6a21\u578b\u8c03\u7528\u5931\u8d25\uff0c\u5207\u6362\u5230\u79bb\u7ebf\u515c\u5e95\u6a21\u5f0f: {final_error}")
                    active_factory = offline_factory
                    result = active_factory(agent_query, dataframe).invoke({"input": agent_query})
                    result["used_fallback"] = True
                    fallback_used = True

        if pending_exception is None:
            result = _dedupe_result_steps(result)
            result = _normalize_task4_output(intent, result, settings, plot_before_run)

            needs_retry = False
            if intent and not _has_complete_task4_result(intent, result, settings, plot_before_run):
                needs_retry = True
            if chart_required and not _has_complete_chart_result(result, settings, plot_before_run):
                needs_retry = True

            if needs_retry:
                retry_query = _build_retry_query(agent_query, intent, chart_required)
                retry_executor = active_factory(retry_query, dataframe)
                retry_result = retry_executor.invoke({"input": retry_query})
                retry_result["used_fallback"] = fallback_used
                retry_result = _dedupe_result_steps(retry_result)
                result = _merge_results(result, retry_result)
                result = _normalize_task4_output(intent, result, settings, plot_before_run)

            result["tool_names"] = _extract_tool_names(result)
            fallback_used = bool(result.get("used_fallback", False))

            status_override: str | None = None
            if chart_required:
                result, status_override, chart_error = _enforce_chart_result(result, settings, plot_before_run)
                if chart_error and status_override:
                    final_error = chart_error

            final_status = _resolve_final_status(result, has_tool_error(session), status_override)
            if final_status != "success" and final_error is None:
                final_error = str(result.get("output", "") or "Agent did not produce a usable final answer.")

    except FileNotFoundError as exc:
        final_status = "validation_error"
        final_error = str(exc)
        pending_exception = exc
    except ValueError as exc:
        final_status = "user_input_error" if "query cannot be empty" in str(exc).lower() else "validation_error"
        final_error = str(exc)
        pending_exception = exc
    except Exception as exc:  # noqa: BLE001
        final_status = "tool_error" if has_tool_error(session) else "agent_error"
        final_error = str(exc)
        pending_exception = exc
    finally:
        _dedupe_session_tools(session)
        deactivate_run(token)
        run_id, run_log_path = finalize_run(
            session,
            status=final_status,
            fallback_used=fallback_used,
            result=result.get("output", "") if isinstance(result, dict) else "",
            plot_path=result.get("validated_plot_path") if isinstance(result, dict) else None,
            error=final_error,
        )
        if isinstance(result, dict):
            result["run_id"] = run_id
            result["run_log_path"] = run_log_path
            result["run_status"] = final_status

    if pending_exception is not None:
        raise pending_exception
    return result


def main() -> None:
    """Run the CLI agent."""
    parser = build_parser()
    args = parser.parse_args()
    result = run_query(
        args.file,
        args.query,
        require_online=args.require_online,
        emit_logs=True,
        write_run_log=not args.no_run_log,
    )
    print("\n=== Agent \u8f93\u51fa ===")
    print(result.get("output", "\u672a\u83b7\u53d6\u5230\u6700\u7ec8\u8f93\u51fa\u3002"))
    if result.get("run_id"):
        print(f"Run ID: {result['run_id']}")
        print(f"Run Log: {result.get('run_log_path') or 'disabled'}")


if __name__ == "__main__":
    main()
