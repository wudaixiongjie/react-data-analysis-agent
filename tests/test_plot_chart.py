from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.tools import plot_chart, set_dataframe


@dataclass(frozen=True)
class DummySettings:
    outputs_dir: Path
    plot_file: Path


def _settings_for(tmp_path: Path) -> DummySettings:
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    return DummySettings(outputs_dir=outputs_dir, plot_file=outputs_dir / "plot.png")


def _sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "type": ["Movie", "TV Show", "Movie", "Movie", "TV Show"],
            "value": [3, 1, 4, 1, 5],
        }
    )


def _extract_nonwhite_pixels(result: str) -> int:
    match = re.search(r"nonwhite_pixels=(\d+)", result)
    assert match, result
    return int(match.group(1))


def test_plot_chart_bar_chart_has_nonwhite_pixels(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)
    set_dataframe(_sample_dataframe())

    result = plot_chart(
        """
counts = df["type"].value_counts()
counts.plot(kind="bar", color=["#4C78A8", "#F58518"])
plt.title("Type Counts")
plt.tight_layout()
"""
    )

    assert result.startswith("plot_ok:")
    assert settings.plot_file.exists()
    assert settings.plot_file.stat().st_size > 0
    assert _extract_nonwhite_pixels(result) > 0


def test_plot_chart_ignores_agent_show_and_savefig(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)
    set_dataframe(_sample_dataframe())

    result = plot_chart(
        """
counts = df["type"].value_counts()
counts.plot(kind="bar")
plt.show()
plt.savefig("should_not_win.png")
"""
    )

    assert result.startswith("plot_ok:")
    assert _extract_nonwhite_pixels(result) > 0
    assert not Path("should_not_win.png").exists()


def test_plot_chart_close_only_is_not_misclassified_as_success(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)
    set_dataframe(_sample_dataframe())

    result = plot_chart('plt.close("all")')

    assert result.startswith("plot_error:")
    assert not settings.plot_file.exists()


def test_plot_chart_empty_figure_returns_error(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)
    set_dataframe(_sample_dataframe())

    result = plot_chart("pass")

    assert result.startswith("plot_error:")
    assert "did not create a figure" in result


def test_plot_chart_closes_figures_after_success(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)
    set_dataframe(_sample_dataframe())

    result = plot_chart(
        """
plt.plot(df["value"].tolist())
plt.title("Values")
"""
    )

    assert result.startswith("plot_ok:")
    assert plt.get_fignums() == []


def test_plot_chart_rejects_blank_white_output(tmp_path: Path, monkeypatch) -> None:
    settings = _settings_for(tmp_path)
    monkeypatch.setattr("src.tools.get_settings", lambda: settings)
    set_dataframe(_sample_dataframe())

    result = plot_chart(
        """
fig = plt.figure(figsize=(2, 2))
fig.patch.set_facecolor("white")
"""
    )

    assert result.startswith("plot_error:")
    assert "nonwhite_pixels=0" in result
