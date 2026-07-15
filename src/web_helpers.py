"""Helpers for the Streamlit web UI."""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.run_logging import sanitize_text


MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024
UPLOAD_DIR_NAME = "web_uploads"
CSV_MIME_TYPES = {
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
    "text/plain",
    "",
}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TASK4_EXAMPLES = [
    "统计 Movie 和 TV Show 的数量并生成柱状图",
    "计算所有电影的总时长",
    "找出演员人数大于10的电影中上映最早的电影、导演和片名",
    "找出时长在3到20小时之间的电影",
]


class UploadedFileLike(Protocol):
    name: str
    type: str | None
    size: int | None

    def getvalue(self) -> bytes:
        """Return the uploaded file bytes."""


@dataclass(frozen=True)
class PlotSnapshot:
    """Pre-run snapshot for freshness checks."""

    exists: bool
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class PlotDisplay:
    """Validated plot data for the UI."""

    image_bytes: bytes | None
    resolved_path: str | None
    message: str | None


def is_allowed_csv(filename: str, mime_type: str | None) -> bool:
    """Whether the upload looks like a CSV file."""
    return filename.lower().endswith(".csv") and (mime_type or "") in CSV_MIME_TYPES


def validate_uploaded_csv(uploaded_file: UploadedFileLike | None) -> bytes:
    """Validate one uploaded CSV and return its bytes."""
    if uploaded_file is None:
        raise ValueError("请先上传一个 CSV 文件。")
    if not is_allowed_csv(uploaded_file.name, uploaded_file.type):
        raise ValueError("只支持上传 CSV 文件。")
    file_bytes = uploaded_file.getvalue()
    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError("上传文件不能超过 20 MB。")
    if not file_bytes:
        raise ValueError("上传文件为空，请重新选择。")
    return file_bytes


def generate_safe_upload_name() -> str:
    """Generate a random safe filename for one uploaded CSV."""
    return f"upload_{secrets.token_hex(12)}.csv"


def save_uploaded_csv(uploaded_file: UploadedFileLike | None, base_dir: Path) -> Path:
    """Persist an uploaded CSV into the controlled temp directory."""
    file_bytes = validate_uploaded_csv(uploaded_file)
    upload_dir = base_dir / UPLOAD_DIR_NAME
    upload_dir.mkdir(parents=True, exist_ok=True)
    target_path = upload_dir / generate_safe_upload_name()
    temp_path = target_path.with_suffix(".tmp")
    temp_path.write_bytes(file_bytes)
    temp_path.replace(target_path)
    return target_path


def load_run_log(run_log_path: str | None) -> dict[str, Any] | None:
    """Load one structured run log if it exists."""
    if not run_log_path:
        return None
    path = Path(run_log_path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def coerce_error_message(error: Any) -> str:
    """Return a user-safe error message."""
    if error is None:
        return ""
    return sanitize_text(error, limit=300)


def snapshot_plot_file(plot_file: Path) -> PlotSnapshot:
    """Capture plot file state before a run."""
    if not plot_file.exists():
        return PlotSnapshot(exists=False, size=0, mtime_ns=0)
    stat = plot_file.stat()
    return PlotSnapshot(exists=True, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def resolve_plot_path(plot_path: str | None, project_root: Path) -> Path | None:
    """Resolve absolute or project-relative plot paths."""
    if not plot_path:
        return None
    candidate = Path(plot_path)
    if candidate.is_absolute():
        return candidate
    return (project_root / candidate).resolve()


def _is_new_plot(resolved_path: Path, previous_plot: PlotSnapshot | None) -> bool:
    if previous_plot is None:
        return True
    stat = resolved_path.stat()
    if not previous_plot.exists:
        return True
    return stat.st_size != previous_plot.size or stat.st_mtime_ns != previous_plot.mtime_ns


def read_valid_plot_image(
    plot_path: str | None,
    project_root: Path,
    previous_plot: PlotSnapshot | None = None,
) -> PlotDisplay:
    """Validate and read a PNG plot for Streamlit rendering."""
    resolved_path = resolve_plot_path(plot_path, project_root)
    if resolved_path is None:
        return PlotDisplay(image_bytes=None, resolved_path=None, message=None)
    if not resolved_path.exists():
        return PlotDisplay(image_bytes=None, resolved_path=str(resolved_path), message="本次运行没有可展示的图表文件。")
    if resolved_path.stat().st_size <= 0:
        return PlotDisplay(image_bytes=None, resolved_path=str(resolved_path), message="图表文件为空，无法展示。")
    if not _is_new_plot(resolved_path, previous_plot):
        return PlotDisplay(image_bytes=None, resolved_path=str(resolved_path), message="当前查询未生成新的图表，已跳过旧图展示。")

    image_bytes = resolved_path.read_bytes()
    if len(image_bytes) < len(PNG_SIGNATURE) or not image_bytes.startswith(PNG_SIGNATURE):
        return PlotDisplay(image_bytes=None, resolved_path=str(resolved_path), message="图表文件损坏或不是有效的 PNG 图片。")
    return PlotDisplay(image_bytes=image_bytes, resolved_path=str(resolved_path), message=None)


def build_display_result(
    result: dict[str, Any],
    project_root: Path | None = None,
    previous_plot: PlotSnapshot | None = None,
) -> dict[str, Any]:
    """Convert a raw run result into UI-friendly display data."""
    run_log = load_run_log(result.get("run_log_path"))
    run_status = (run_log or {}).get("status") or result.get("run_status") or "agent_error"
    fallback_used = bool((run_log or {}).get("fallback_used", result.get("used_fallback", False)))
    if run_status == "success":
        status_label = "Offline fallback" if fallback_used else "Online"
    else:
        status_label = "Failed"

    project_root = project_root or Path.cwd()
    plot_display = read_valid_plot_image((run_log or {}).get("plot_path"), project_root, previous_plot)
    tools_called = list((run_log or {}).get("tools_called", []))
    return {
        "status_label": status_label,
        "status": run_status,
        "answer": result.get("output") or (run_log or {}).get("result") or "",
        "fallback_used": fallback_used,
        "latency_ms": (run_log or {}).get("latency_ms"),
        "run_id": result.get("run_id") or (run_log or {}).get("run_id"),
        "run_log_path": result.get("run_log_path"),
        "plot_path": plot_display.resolved_path,
        "plot_image_bytes": plot_display.image_bytes,
        "plot_message": plot_display.message,
        "error": (run_log or {}).get("error") or coerce_error_message(result.get("error")),
        "tools_called": tools_called,
    }