"""Data analysis tools."""

from __future__ import annotations

import ast
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import matplotlib
import matplotlib.image as mpimg
import numpy as np
import pandas as pd

from .config import get_settings
from .run_logging import classify_tool_status, record_tool_call


matplotlib.use("Agg")
import matplotlib.pyplot as plt


_DATAFRAME: pd.DataFrame | None = None
_WHITE_PIXEL_THRESHOLD = 0.995
_MIN_NONWHITE_PIXELS = 25


def set_dataframe(dataframe: pd.DataFrame) -> None:
    """Store the source dataframe for later tool calls."""
    global _DATAFRAME
    _DATAFRAME = dataframe.copy(deep=True)


def _get_dataframe() -> pd.DataFrame:
    if _DATAFRAME is None:
        raise ValueError("No dataframe is loaded. Please provide a CSV or XLSX file first.")
    return _DATAFRAME.copy(deep=True)


def _clean_code_block(code: str) -> str:
    cleaned = code.strip()
    if cleaned.startswith("```python"):
        cleaned = cleaned[len("```python") :]
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```") :]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def _unwrap_tool_input(code: str) -> str:
    candidate = _clean_code_block(code)

    while True:
        updated = candidate.strip()

        if updated.startswith("code="):
            updated = updated.split("=", 1)[1].strip()

        parsed_value: Any | None = None
        if updated.startswith("{") and updated.endswith("}"):
            try:
                parsed_value = json.loads(updated)
            except json.JSONDecodeError:
                try:
                    parsed_value = ast.literal_eval(updated)
                except (SyntaxError, ValueError):
                    parsed_value = None
            if isinstance(parsed_value, dict) and isinstance(parsed_value.get("code"), str):
                candidate = parsed_value["code"]
                continue

        if updated.startswith(("\"\"\"", "'''", "\"", "'")):
            try:
                literal = ast.literal_eval(updated)
            except (SyntaxError, ValueError):
                literal = None
            if isinstance(literal, str):
                candidate = literal
                continue

        return _clean_code_block(updated)


def _run_logged_tool(name: str, raw_input: str, failure_prefix: str, operation: Callable[[], str]) -> str:
    started = perf_counter()
    observation = ""
    try:
        observation = operation()
        return observation
    except Exception as exc:  # noqa: BLE001
        observation = f"{failure_prefix}: {exc}"
        return observation
    finally:
        latency_ms = max(int((perf_counter() - started) * 1000), 0)
        record_tool_call(name, raw_input, observation, latency_ms, classify_tool_status(observation))


def get_column_info(arguments: str = "") -> str:
    """Return columns, dtypes, and null summary."""

    def _operation() -> str:
        dataframe = _get_dataframe()
        summary = pd.DataFrame(
            {
                "column": dataframe.columns,
                "dtype": dataframe.dtypes.astype(str).values,
                "non_null_count": dataframe.notna().sum().values,
                "null_count": dataframe.isna().sum().values,
            }
        )
        return summary.to_string(index=False)

    return _run_logged_tool("get_column_info", arguments, "获取列信息失败", _operation)


def get_statistics(column_name: str) -> str:
    """Return descriptive statistics for one column."""

    def _operation() -> str:
        dataframe = _get_dataframe()
        normalized_name = column_name.strip()
        if normalized_name not in dataframe.columns:
            return f"统计失败: 列不存在: {normalized_name}"
        return dataframe[normalized_name].describe(include="all").to_string()

    return _run_logged_tool("get_statistics", column_name, "统计失败", _operation)


def filter_data(query: str) -> str:
    """Filter dataframe with pandas query syntax."""

    def _operation() -> str:
        dataframe = _get_dataframe()
        filtered = dataframe.query(query)
        preview = filtered.head(5)
        if preview.empty:
            return "筛选成功，但没有匹配到任何记录。"
        return (
            f"筛选成功，共 {len(filtered)} 条记录。\n"
            f"前 5 行如下:\n{preview.to_string(index=False)}"
        )

    return _run_logged_tool("filter_data", query, "筛选失败", _operation)


def _strip_plot_side_effect_calls(code: str) -> str:
    tree = ast.parse(code, mode="exec")

    class _PlotCallStripper(ast.NodeTransformer):
        def visit_Expr(self, node: ast.Expr) -> ast.Expr | None:
            value = node.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
                if value.func.attr in {"show", "close", "savefig"}:
                    return None
            return self.generic_visit(node)

    sanitized = _PlotCallStripper().visit(tree)
    ast.fix_missing_locations(sanitized)
    return ast.unparse(sanitized).strip()


def _count_nonwhite_pixels(image: np.ndarray) -> int:
    if image.ndim == 2:
        rgb = np.stack([image] * 3, axis=-1)
    elif image.ndim == 3 and image.shape[-1] >= 3:
        rgb = image[..., :3]
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    return int(np.count_nonzero(np.any(rgb < _WHITE_PIXEL_THRESHOLD, axis=-1)))


def _validate_saved_plot(output_path: Path) -> int:
    if not output_path.exists() or output_path.stat().st_size <= 0:
        raise ValueError("Saved plot file is missing or empty.")

    image = np.asarray(mpimg.imread(output_path))
    if image.size == 0:
        raise ValueError("Saved plot image is empty.")

    if image.ndim == 3 and image.shape[-1] >= 4:
        alpha = image[..., 3]
        if np.all(alpha <= 0):
            raise ValueError("Saved plot image is fully transparent.")

    nonwhite_pixels = _count_nonwhite_pixels(image)
    if nonwhite_pixels <= _MIN_NONWHITE_PIXELS:
        raise ValueError(f"Saved plot image appears blank: nonwhite_pixels={nonwhite_pixels}")
    return nonwhite_pixels


def plot_chart(code: str) -> str:
    """Execute plotting code and save outputs/plot.png."""
    settings = get_settings()
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)

    def _operation() -> str:
        dataframe = _get_dataframe()
        cleaned_code = _unwrap_tool_input(code)
        if not cleaned_code:
            raise ValueError("No executable plotting code provided.")

        sanitized_code = _strip_plot_side_effect_calls(cleaned_code)
        plt.close("all")
        if settings.plot_file.exists():
            settings.plot_file.unlink()

        exec_globals: dict[str, Any] = {
            "__builtins__": __builtins__,
            "df": dataframe,
            "pd": pd,
            "plt": plt,
            "Path": Path,
            "output_path": settings.plot_file,
        }

        try:
            exec(sanitized_code, exec_globals, exec_globals)
            fig_nums = plt.get_fignums()
            if not fig_nums:
                raise ValueError("Plotting code did not create a figure.")

            fig = plt.figure(fig_nums[-1])
            fig.canvas.draw()
            fig.savefig(
                settings.plot_file,
                dpi=150,
                bbox_inches="tight",
                facecolor="white",
                transparent=False,
            )
            nonwhite_pixels = _validate_saved_plot(settings.plot_file)
            return f"plot_ok: saved to {settings.plot_file}; nonwhite_pixels={nonwhite_pixels}"
        finally:
            plt.close("all")

    return _run_logged_tool("plot_chart", code, "plot_error", _operation)


def python_repl(code: str) -> str:
    """Execute Python code and return stdout / final expression."""

    def _operation() -> str:
        dataframe = _get_dataframe()
        cleaned_code = _unwrap_tool_input(code)
        if not cleaned_code:
            return "Python 执行失败: 未提供可执行代码。"

        parsed = ast.parse(cleaned_code, mode="exec")
        body = parsed.body
        last_expr = body[-1] if body and isinstance(body[-1], ast.Expr) else None
        statements = body[:-1] if last_expr else body

        stdout_buffer = io.StringIO()
        exec_globals: dict[str, Any] = {
            "__builtins__": __builtins__,
            "df": dataframe,
            "pd": pd,
            "plt": plt,
        }

        with redirect_stdout(stdout_buffer):
            if statements:
                module = ast.Module(body=statements, type_ignores=[])
                exec(compile(module, "<python_repl>", "exec"), exec_globals, exec_globals)
            result: Any | None = None
            if last_expr is not None:
                expression = ast.Expression(last_expr.value)
                result = eval(compile(expression, "<python_repl>", "eval"), exec_globals, exec_globals)

        stdout = stdout_buffer.getvalue().strip()
        evaluated = repr(result) if last_expr is not None and result is not None else ""
        parts = [part for part in [stdout, evaluated] if part]
        return "\n".join(parts) if parts else "代码执行成功，但没有输出。"

    return _run_logged_tool("python_repl", code, "Python 执行失败", _operation)