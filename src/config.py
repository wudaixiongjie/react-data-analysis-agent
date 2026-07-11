"""Project configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)


def _first_non_empty(*values: str | None) -> str | None:
    for value in values:
        if value and value.strip():
            return value.strip()
    return None


@dataclass(frozen=True)
class Settings:
    """Runtime settings."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    docs_dir: Path = PROJECT_ROOT / "docs"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    default_data_file: Path = PROJECT_ROOT / "data" / "sample_netflix_data.csv"
    plot_file: Path = PROJECT_ROOT / "outputs" / "plot.png"
    llm_provider: str = _first_non_empty(
        os.getenv("LLM_PROVIDER"),
        "deepseek" if os.getenv("DEEPSEEK_API_KEY") else None,
        "dashscope" if os.getenv("DASHSCOPE_API_KEY") else None,
        "openai-compatible" if os.getenv("OPENAI_API_KEY") else None,
        "deepseek",
    ) or "deepseek"
    llm_api_key: str | None = _first_non_empty(
        os.getenv("DEEPSEEK_API_KEY"),
        os.getenv("DASHSCOPE_API_KEY"),
        os.getenv("OPENAI_API_KEY"),
    )
    llm_base_url: str = _first_non_empty(
        os.getenv("DEEPSEEK_BASE_URL"),
        os.getenv("DASHSCOPE_BASE_URL"),
        os.getenv("OPENAI_API_BASE"),
        os.getenv("OPENAI_BASE_URL"),
        "https://api.deepseek.com",
    ) or "https://api.deepseek.com"
    llm_model: str = _first_non_empty(
        os.getenv("MODEL_NAME"),
        os.getenv("DEEPSEEK_MODEL"),
        os.getenv("DASHSCOPE_MODEL"),
        "deepseek-v4-pro",
    ) or "deepseek-v4-pro"


def get_settings() -> Settings:
    """Return settings."""
    return Settings()
