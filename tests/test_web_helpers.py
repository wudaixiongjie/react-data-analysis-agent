from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.web_helpers import (
    MAX_UPLOAD_SIZE_BYTES,
    PNG_SIGNATURE,
    UPLOAD_DIR_NAME,
    build_display_result,
    coerce_error_message,
    generate_safe_upload_name,
    is_allowed_csv,
    read_valid_plot_image,
    resolve_plot_path,
    save_uploaded_csv,
    snapshot_plot_file,
)


MINIMAL_PNG = PNG_SIGNATURE + b"rest-of-png"


@dataclass
class FakeUpload:
    name: str
    data: bytes
    type: str | None = "text/csv"

    @property
    def size(self) -> int:
        return len(self.data)

    def getvalue(self) -> bytes:
        return self.data


def test_csv_type_validation() -> None:
    assert is_allowed_csv("demo.csv", "text/csv")
    assert not is_allowed_csv("demo.txt", "text/plain")


def test_size_limit() -> None:
    upload = FakeUpload("big.csv", b"a" * (MAX_UPLOAD_SIZE_BYTES + 1))
    try:
        save_uploaded_csv(upload, Path("test-temp"))
    except ValueError as exc:
        assert "20 MB" in str(exc)
    else:
        raise AssertionError("expected ValueError for oversized upload")


def test_safe_filename_generation() -> None:
    name = generate_safe_upload_name()
    assert name.startswith("upload_")
    assert name.endswith(".csv")
    assert "/" not in name
    assert "\\" not in name


def test_temp_save_uses_controlled_directory(tmp_path: Path) -> None:
    upload = FakeUpload("report.csv", b"col\n1\n")
    saved_path = save_uploaded_csv(upload, tmp_path)
    assert saved_path.parent == tmp_path / UPLOAD_DIR_NAME
    assert saved_path.read_bytes() == b"col\n1\n"


def test_resolve_plot_path_accepts_absolute_path(tmp_path: Path) -> None:
    plot_path = tmp_path / "plot.png"
    assert resolve_plot_path(str(plot_path), Path("/app")) == plot_path


def test_resolve_plot_path_uses_project_root_for_relative_path(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    expected = (project_root / "outputs" / "plot.png").resolve()
    assert resolve_plot_path("outputs/plot.png", project_root) == expected


def test_read_valid_plot_image_reads_png_bytes(tmp_path: Path) -> None:
    plot_path = tmp_path / "plot.png"
    plot_path.write_bytes(MINIMAL_PNG)
    display = read_valid_plot_image(str(plot_path), tmp_path, previous_plot=None)
    assert display.image_bytes == MINIMAL_PNG
    assert display.message is None


def test_read_valid_plot_image_rejects_empty_or_invalid_png(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.png"
    empty_path.write_bytes(b"")
    empty_display = read_valid_plot_image(str(empty_path), tmp_path, previous_plot=None)
    assert empty_display.image_bytes is None
    assert "为空" in empty_display.message

    invalid_path = tmp_path / "invalid.png"
    invalid_path.write_bytes(b"not-a-png")
    invalid_display = read_valid_plot_image(str(invalid_path), tmp_path, previous_plot=None)
    assert invalid_display.image_bytes is None
    assert "PNG" in invalid_display.message


def test_old_plot_does_not_pass_as_new(tmp_path: Path) -> None:
    plot_path = tmp_path / "plot.png"
    plot_path.write_bytes(MINIMAL_PNG)
    previous_plot = snapshot_plot_file(plot_path)
    display = read_valid_plot_image(str(plot_path), tmp_path, previous_plot=previous_plot)
    assert display.image_bytes is None
    assert "未生成新的图表" in display.message


def test_build_display_result_from_run_log(tmp_path: Path) -> None:
    plot_path = tmp_path / "plot.png"
    plot_path.write_bytes(MINIMAL_PNG)
    log_path = tmp_path / "run.json"
    log_path.write_text(
        '{"run_id":"run_1","status":"success","fallback_used":false,"latency_ms":123,"result":"5722","plot_path":"' + str(plot_path).replace('\\', '\\\\') + '","tools_called":[{"name":"python_repl","arguments_preview":"x","observation_preview":"y","latency_ms":12,"status":"success"}]}',
        encoding="utf-8",
    )
    display = build_display_result(
        {"output": "所有电影的总时长为 5722 分钟。", "run_log_path": str(log_path), "run_status": "success"},
        project_root=tmp_path,
    )
    assert display["status_label"] == "Online"
    assert display["latency_ms"] == 123
    assert display["tools_called"][0]["name"] == "python_repl"
    assert display["plot_image_bytes"] == MINIMAL_PNG


def test_error_message_is_sanitized() -> None:
    message = coerce_error_message("Authorization=Bearer secret-token api_key=sk-123456")
    assert "secret-token" not in message
    assert "sk-123456" not in message
    assert "<redacted>" in message