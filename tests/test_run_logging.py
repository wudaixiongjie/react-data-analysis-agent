from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from openai import APIConnectionError

from src.agent import create_offline_agent_executor
from src.main import run_query
from src.run_logging import generate_run_id, sanitize_text


TASK4_FILE = "data/task4_netflix_data.csv"
PROJECT_ROOT = Path("D:/Pycharm代码/my-project")


@dataclass(frozen=True)
class DummySettings:
    project_root: Path
    outputs_dir: Path
    plot_file: Path
    llm_provider: str = "deepseek"
    llm_model: str = "deepseek-v4-pro"
    llm_base_url: str = "https://api.deepseek.com"


class RaisingExecutor:
    def __init__(self, exc: Exception):
        self.exc = exc

    def invoke(self, payload: dict) -> dict:
        raise self.exc


class EmptyExecutor:
    def invoke(self, payload: dict) -> dict:
        return {"output": "", "intermediate_steps": []}


def _offline_online_factory(query: str, dataframe):
    return create_offline_agent_executor(query, dataframe)


def _settings_for(tmp_path: Path) -> DummySettings:
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    return DummySettings(
        project_root=PROJECT_ROOT,
        outputs_dir=outputs_dir,
        plot_file=outputs_dir / "plot.png",
    )


def _read_run_log(path: str | None) -> dict:
    assert path
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_run_log_success_and_tool_order(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)

    result = run_query(
        TASK4_FILE,
        "统计 Movie 和 TV Show 的数量并生成柱状图",
        require_online=True,
        emit_logs=False,
        online_executor_factory=_offline_online_factory,
    )

    payload = _read_run_log(result["run_log_path"])
    assert payload["status"] == "success"
    assert payload["fallback_used"] is False
    assert payload["latency_ms"] > 0
    assert [tool["name"] for tool in payload["tools_called"]] == ["python_repl", "plot_chart"]
    assert "56" in payload["result"]
    assert "43" in payload["result"]


def test_run_log_fallback_used(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)

    request = httpx.Request("GET", "https://api.deepseek.com")
    exc = APIConnectionError(message="Connection error.", request=request)

    result = run_query(
        TASK4_FILE,
        "计算所有电影的总时长",
        require_online=False,
        emit_logs=False,
        online_executor_factory=lambda query, dataframe: RaisingExecutor(exc),
        offline_executor_factory=lambda query, dataframe: create_offline_agent_executor(query, dataframe),
    )

    payload = _read_run_log(result["run_log_path"])
    assert payload["status"] == "success"
    assert payload["fallback_used"] is True
    assert payload["tools_called"]
    assert "5722" in payload["result"]


def test_run_log_remote_error_classification(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)

    request = httpx.Request("GET", "https://api.deepseek.com")
    exc = APIConnectionError(message="Connection error.", request=request)

    with pytest.raises(SystemExit):
        run_query(
            TASK4_FILE,
            "计算所有电影的总时长",
            require_online=True,
            emit_logs=False,
            online_executor_factory=lambda query, dataframe: RaisingExecutor(exc),
        )

    log_files = sorted((settings.outputs_dir / "runs").glob("*.json"))
    payload = json.loads(log_files[-1].read_text(encoding="utf-8"))
    assert payload["status"] == "remote_error"
    assert payload["error"]


def test_run_log_validation_error_and_no_env_leak(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)

    with pytest.raises(FileNotFoundError):
        run_query("data/missing.csv", "计算所有电影的总时长", require_online=False, emit_logs=False)

    log_files = sorted((settings.outputs_dir / "runs").glob("*.json"))
    payload = json.loads(log_files[-1].read_text(encoding="utf-8"))
    assert payload["status"] == "validation_error"
    assert ".env" not in json.dumps(payload, ensure_ascii=False)


def test_sanitize_text_redacts_and_truncates() -> None:
    text = "Authorization=Bearer super-secret-token api_key=sk-abc123 token=mytoken secret=value " + ("x" * 400)
    sanitized = sanitize_text(text, limit=120)
    assert "super-secret-token" not in sanitized
    assert "sk-abc123" not in sanitized
    assert "mytoken" not in sanitized
    assert "value" not in sanitized
    assert sanitized.endswith("...")


def test_generate_run_id_is_unique() -> None:
    assert generate_run_id() != generate_run_id()


def test_run_log_write_failure_does_not_break_query(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.main.get_settings", lambda: settings)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)
    monkeypatch.setattr("src.run_logging.write_run_log", lambda log, output_dir: (_ for _ in ()).throw(OSError("disk full")))

    result = run_query(
        TASK4_FILE,
        "计算所有电影的总时长",
        require_online=True,
        emit_logs=False,
        online_executor_factory=_offline_online_factory,
    )

    assert "5722" in result["output"]
    assert result["run_id"]
    assert result["run_log_path"] is None