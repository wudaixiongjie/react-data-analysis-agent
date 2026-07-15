from __future__ import annotations

import re

import pandas as pd

from src.config import get_settings
from src.data_loader import load_data
from src.tools import filter_data, get_column_info, get_statistics, plot_chart, python_repl


REFERENCE_ANSWERS = {
    "a_movie": 56,
    "a_tv_show": 43,
    "b_total_minutes": 5722,
    "c_director": "Antoine Fuqua",
    "c_title": "Training Day",
    "d_count": 1,
    "d_title": "King of Boys",
    "d_hours": 3.033333,
}


def _load_task4_dataframe() -> pd.DataFrame:
    return load_data("data/task4_netflix_data.csv")


def _parse_count(output: str) -> int:
    match = re.search(r"共\s*(\d+)\s*条记录", output)
    assert match, output
    return int(match.group(1))


def test_task4_dataset_shape_and_header() -> None:
    df = _load_task4_dataframe()

    assert len(df) == 99
    assert df.iloc[0]["title"] == "Dick Johnson Is Dead"

    column_info = get_column_info()
    assert "show_id" in column_info
    assert "duration" in column_info


def test_task4_scenario_a_counts_and_plot() -> None:
    df = _load_task4_dataframe()
    settings = get_settings()

    type_stats = get_statistics("type")
    assert "count" in type_stats
    assert "unique" in type_stats
    assert "top" in type_stats
    assert "freq" in type_stats

    result = plot_chart(
        """
counts = df["type"].value_counts()
counts.plot(kind="bar", color=["#4C78A8", "#F58518"])
plt.title("Movie vs TV Show")
plt.xlabel("Type")
plt.ylabel("Count")
plt.tight_layout()
"""
    )
    assert result.startswith("plot_ok:")
    assert "nonwhite_pixels=" in result
    assert settings.plot_file.exists()
    assert settings.plot_file.stat().st_size > 0

    counts = df["type"].value_counts().to_dict()
    assert counts["Movie"] == REFERENCE_ANSWERS["a_movie"]
    assert counts["TV Show"] == REFERENCE_ANSWERS["a_tv_show"]


def test_task4_scenario_b_movie_total_minutes() -> None:
    _load_task4_dataframe()

    filtered = filter_data("type == 'Movie'")
    assert _parse_count(filtered) == REFERENCE_ANSWERS["a_movie"]

    result = python_repl(
        """
movie_df = df[df["type"] == "Movie"].copy()
movie_df["duration_minutes"] = pd.to_numeric(movie_df["duration"].astype(str).str.extract(r"(\\d+)")[0], errors="coerce")
print(int(movie_df["duration_minutes"].dropna().sum()))
"""
    )
    assert int(result.strip()) == REFERENCE_ANSWERS["b_total_minutes"]


def test_task4_scenario_c_earliest_movie_with_large_cast() -> None:
    _load_task4_dataframe()

    result = python_repl(
        """
movie_df = df[df["type"] == "Movie"].copy()
movie_df["cast_count"] = movie_df["cast"].fillna("").apply(lambda value: len([name for name in str(value).split(",") if name.strip()]))
matched = movie_df[movie_df["cast_count"] > 10].sort_values("release_year")
row = matched.iloc[0]
print(f"{row['director']}|{row['title']}")
"""
    )
    director, title = result.strip().split("|", maxsplit=1)
    assert director == REFERENCE_ANSWERS["c_director"]
    assert title == REFERENCE_ANSWERS["c_title"]


def test_task4_scenario_d_movies_between_3_and_20_hours() -> None:
    _load_task4_dataframe()

    result = python_repl(
        """
movie_df = df[df["type"] == "Movie"].copy()
movie_df["duration_hours"] = pd.to_numeric(movie_df["duration"].astype(str).str.extract(r"(\\d+)")[0], errors="coerce") / 60
matched = movie_df[(movie_df["duration_hours"] >= 3) & (movie_df["duration_hours"] <= 20)].sort_values("duration_hours")
row = matched.iloc[0]
print(f"{len(matched)}|{row['title']}|{row['duration_hours']:.6f}")
"""
    )
    count, title, hours = result.strip().split("|", maxsplit=2)
    assert int(count) == REFERENCE_ANSWERS["d_count"]
    assert title == REFERENCE_ANSWERS["d_title"]
    assert abs(float(hours) - REFERENCE_ANSWERS["d_hours"]) < 1e-6
