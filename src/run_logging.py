"""Run logging helpers shared by CLI and eval execution."""

from __future__ import annotations

import json
import re
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from .run_models import RunLog, ToolCallLog


MAX_PREVIEW_LENGTH = 240
MAX_RESULT_LENGTH = 1200
MAX_ERROR_LENGTH = 500
AUTH_HEADER_PATTERN = re.compile(r"(?i)(authorization)\s*[:=]\s*bearer\s+([^\s,'\"}]+)")
SENSITIVE_KEY_PATTERN = re.compile(r"(?i)(api[_-]?key|authorization|token|secret)\s*[:=]\s*([^\s,'\"}]+)")
BEARER_PATTERN = re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]+")
SK_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]+\b")
FAILURE_MARKERS = ("失败", "error", "Error", "Exception")
_ACTIVE_SESSION: ContextVar[RunSession | None] = ContextVar("run_log_session", default=None)


@dataclass
class RunSession:
    """Mutable in-memory state for one query run."""

    run_id: str
    started_at: str
    started_perf: float
    query: str
    data_file: str
    provider: str
    model: str
    require_online: bool
    output_dir: Path
    enabled: bool = True
    tool_calls: list[ToolCallLog] = field(default_factory=list)


def generate_run_id() -> str:
    """Generate a unique run ID."""
    timestamp = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    return f"{timestamp}_{uuid4().hex[:8]}"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def sanitize_text(value: Any, limit: int = MAX_PREVIEW_LENGTH) -> str:
    """Redact secrets and truncate long content before persistence."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False)
        except TypeError:
            text = str(value)
    text = AUTH_HEADER_PATTERN.sub(lambda match: f"{match.group(1)}=Bearer <redacted>", text)
    text = BEARER_PATTERN.sub("Bearer <redacted>", text)
    text = SENSITIVE_KEY_PATTERN.sub(lambda match: f"{match.group(1)}=<redacted>", text)
    text = SK_PATTERN.sub("<redacted>", text)
    return _truncate(text.replace("\r\n", "\n").strip(), limit)


def start_run(
    *,
    query: str,
    data_file: str,
    provider: str,
    model: str,
    require_online: bool,
    output_dir: Path,
    enabled: bool,
) -> RunSession:
    """Create a fresh run session."""
    return RunSession(
        run_id=generate_run_id(),
        started_at=_utc_now_iso(),
        started_perf=perf_counter(),
        query=query,
        data_file=data_file,
        provider=provider,
        model=model,
        require_online=require_online,
        output_dir=output_dir,
        enabled=enabled,
    )


def activate_run(session: RunSession | None) -> Token | None:
    """Attach a run session to the current execution context."""
    if session is None or not session.enabled:
        return None
    return _ACTIVE_SESSION.set(session)


def deactivate_run(token: Token | None) -> None:
    """Detach the current run session."""
    if token is not None:
        _ACTIVE_SESSION.reset(token)


def update_run_data_file(session: RunSession | None, data_file: str) -> None:
    """Update the resolved data file path after validation."""
    if session is not None:
        session.data_file = data_file


def current_run_session() -> RunSession | None:
    """Return the current active run session, if any."""
    return _ACTIVE_SESSION.get()


def record_tool_call(name: str, arguments: Any, observation: Any, latency_ms: int, status: str) -> None:
    """Append one structured tool call to the active session."""
    session = current_run_session()
    if session is None or not session.enabled:
        return
    session.tool_calls.append(
        ToolCallLog(
            name=name,
            arguments_preview=sanitize_text(arguments, MAX_PREVIEW_LENGTH),
            observation_preview=sanitize_text(observation, MAX_PREVIEW_LENGTH),
            latency_ms=max(latency_ms, 0),
            status=status,
        )
    )


def classify_tool_status(observation: Any) -> str:
    """Infer tool status from the tool observation text."""
    text = sanitize_text(observation, MAX_PREVIEW_LENGTH)
    if any(marker in text for marker in FAILURE_MARKERS):
        return "tool_error"
    return "success"


def has_tool_error(session: RunSession | None) -> bool:
    """Whether the current run recorded any tool error."""
    return bool(session and any(tool.status != "success" for tool in session.tool_calls))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(path)


def write_run_log(log: RunLog, output_dir: Path) -> Path:
    """Persist a structured run log atomically."""
    path = output_dir / f"{log.run_id}.json"
    _atomic_write_json(path, log.to_dict())
    return path


def finalize_run(
    session: RunSession | None,
    *,
    status: str,
    fallback_used: bool,
    result: Any,
    plot_path: str | None,
    error: Any = None,
) -> tuple[str | None, str | None]:
    """Build and write the final log, swallowing write failures."""
    if session is None:
        return None, None

    finished_at = _utc_now_iso()
    latency_ms = max(int((perf_counter() - session.started_perf) * 1000), 1)
    run_log = RunLog(
        run_id=session.run_id,
        started_at=session.started_at,
        finished_at=finished_at,
        query=sanitize_text(session.query, MAX_RESULT_LENGTH),
        data_file=sanitize_text(session.data_file, MAX_RESULT_LENGTH),
        provider=sanitize_text(session.provider, 80),
        model=sanitize_text(session.model, 120),
        require_online=session.require_online,
        fallback_used=fallback_used,
        status=status,
        latency_ms=latency_ms,
        tools_called=session.tool_calls,
        result=sanitize_text(result, MAX_RESULT_LENGTH),
        plot_path=sanitize_text(plot_path, MAX_RESULT_LENGTH) if plot_path else None,
        error=sanitize_text(error, MAX_ERROR_LENGTH) if error else None,
    )
    if not session.enabled:
        return session.run_id, None
    try:
        path = write_run_log(run_log, session.output_dir)
    except Exception:
        return session.run_id, None
    return session.run_id, str(path)
