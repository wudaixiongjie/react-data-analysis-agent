"""数据加载模块。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import get_settings
from .tools import set_dataframe


def resolve_data_path(file_path: str | None) -> Path:
    """解析用户传入的数据文件路径。"""
    settings = get_settings()
    if not file_path:
        return settings.default_data_file

    candidate = Path(file_path)
    if candidate.is_absolute():
        return candidate
    return settings.project_root / candidate


def load_data(file_path: str | None = None) -> pd.DataFrame:
    """加载 CSV 或 XLSX 文件，并同步到工具上下文。"""
    path = resolve_data_path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"未找到数据文件: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        dataframe = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        dataframe = pd.read_excel(path)
    else:
        raise ValueError(f"暂不支持的文件格式: {suffix}")

    if dataframe.empty and len(dataframe.columns) == 0:
        raise ValueError(f"数据文件为空: {path}")

    set_dataframe(dataframe)
    return dataframe
