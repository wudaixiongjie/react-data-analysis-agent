"""Evaluation models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvalExpected:
    """Expected properties for one eval case."""

    required_values: dict[str, Any] = field(default_factory=dict)
    numeric_tolerance: float = 0.0
    required_tools: list[str] = field(default_factory=list)
    allowed_tools: list[str] | None = None
    should_create_plot: bool = False
    expected_status: str = "success"


@dataclass
class EvalCase:
    """One evaluation case."""

    id: str
    category: str
    query: str
    expected: EvalExpected
    file: str | None = None


@dataclass
class EvalCaseResult:
    """Evaluation result for one case."""

    id: str
    category: str
    query: str
    passed: bool
    status_ok: bool
    answer_ok: bool
    tools_ok: bool
    plot_ok: bool
    actual_status: str
    latency_sec: float
    used_fallback: bool
    is_evaluable: bool = True
    remote_error: bool = False
    rate_limited: bool = False
    tool_names: list[str] = field(default_factory=list)
    failure_reasons: list[str] = field(default_factory=list)
    output_excerpt: str = ""
    expected: dict[str, Any] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)
    observations: list[str] = field(default_factory=list)


@dataclass
class EvalSummary:
    """Aggregate metrics."""

    total_cases: int
    evaluable_cases: int
    successful_cases: int
    answer_accuracy: float
    tool_selection_accuracy: float
    plot_success_rate: float
    average_latency: float
    p95_latency: float
    fallback_rate: float
    remote_error_count: int = 0
    rate_limited_count: int = 0
    failed_case_ids: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    """Full report payload."""

    run_id: str
    suite: str
    file: str
    require_online: bool
    summary: EvalSummary
    cases: list[EvalCaseResult]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain dict."""
        return asdict(self)

