"""Structured models for per-query run logs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolCallLog:
    """One tool invocation captured during a query run."""

    name: str
    arguments_preview: str
    observation_preview: str
    latency_ms: int
    status: str


@dataclass
class RunLog:
    """Structured run log persisted to outputs/runs."""

    run_id: str
    started_at: str
    finished_at: str
    query: str
    data_file: str
    provider: str
    model: str
    require_online: bool
    fallback_used: bool
    status: str
    latency_ms: int
    tools_called: list[ToolCallLog] = field(default_factory=list)
    result: str = ""
    plot_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict."""
        return asdict(self)