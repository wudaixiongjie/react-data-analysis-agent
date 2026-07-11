"""Data analysis tools."""

from __future__ import annotations

import ast
import io
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from .config import get_settings


_DATAFRAME: pd.DataFrame | None = None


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


def get_column_info(_: str = "") -> str:
    """Return columns, dtypes, and null summary."""
    try:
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
    except Exception as exc:
        return f"获取列信息失败: {exc}"


def get_statistics(column_name: str) -> str:
    """Return descriptive statistics for one column."""
    try:
        dataframe = _get_dataframe()
        column_name = column_name.strip()
        if column_name not in dataframe.columns:
            return f"统计失败: 列不存在: {column_name}"
        return dataframe[column_name].describe(include="all").to_string()
    except Exception as exc:
        return f"统计失败: {exc}"


def filter_data(query: str) -> str:
    """Filter dataframe with pandas query syntax."""
    try:
        dataframe = _get_dataframe()
        filtered = dataframe.query(query)
        preview = filtered.head(5)
        if preview.empty:
            return "筛选成功，但没有匹配到任何记录。"
        return (
            f"筛选成功，共 {len(filtered)} 条记录。\n"
            f"前 5 行如下:\n{preview.to_string(index=False)}"
        )
    except Exception as exc:
        return f"筛选失败: {exc}"


def plot_chart(code: str) -> str:
    """Execute plotting code and save outputs/plot.png."""
    settings = get_settings()
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)

    try:
        dataframe = _get_dataframe()
        cleaned_code = _clean_code_block(code)
        if not cleaned_code:
            return "绘图失败: 未提供可执行的绘图代码。"

        plt.close("all")
        plt.figure(figsize=(10, 6))
        exec_globals: dict[str, Any] = {
            "__builtins__": __builtins__,
            "df": dataframe,
            "pd": pd,
            "plt": plt,
            "Path": Path,
            "output_path": settings.plot_file,
        }
        exec(cleaned_code, exec_globals, exec_globals)
        plt.savefig(settings.plot_file, dpi=150, bbox_inches="tight")
        plt.close("all")
        return f"绘图成功，已保存到: {settings.plot_file}"
    except Exception as exc:
        plt.close("all")
        return f"绘图失败: {exc}"


def python_repl(code: str) -> str:
    """Execute Python code and return stdout / final expression."""
    try:
        dataframe = _get_dataframe()
        cleaned_code = _clean_code_block(code)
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
    except Exception as exc:
        return f"Python 执行失败: {exc}"
