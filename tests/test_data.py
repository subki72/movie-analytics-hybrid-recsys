"""Unit tests for configuration loading and offline movie catalog ingestion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from movie_recsys.config import RecsysSettings, load_settings
from movie_recsys.data import (
    clean_genre_format,
    compute_eda_summary,
    extract_release_year,
    get_builtin_movie_catalog,
    load_catalog,
    prepare_movie_features,
)


def test_load_settings_defaults_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify settings load from .env overrides and validate numeric bounds."""
    # Arrange
    env_file = tmp_path / ".env.test"
    env_file.write_text(
        "APP_ENV=staging\nHYBRID_ALPHA=0.8\nMAX_MOVIES=120\n"
        "PREFER_DISK_DATA=true\nCORS_ORIGINS=http://a.local,http://b.local\n",
        encoding="utf-8",
    )
    for key in ("APP_ENV", "HYBRID_ALPHA", "MAX_MOVIES", "PREFER_DISK_DATA", "CORS_ORIGINS"):
        monkeypatch.delenv(key, raising=False)

    # Act
    settings = load_settings(env_file=env_file)

    # Assert
    assert settings.app_env == "staging"
    assert settings.hybrid_alpha == pytest.approx(0.8)
    assert settings.max_movies == 120
    assert settings.prefer_disk_data is True
    assert settings.cors_origins == ("http://a.local", "http://b.local")


def test_settings_validation_rejects_out_of_range_values() -> None:
    """Verify invalid configuration bounds raise descriptive ValueError."""
    # Arrange & Act & Assert
    with pytest.raises(ValueError, match="hybrid_alpha"):
        RecsysSettings(hybrid_alpha=1.5)
    with pytest.raises(ValueError, match="max_movies"):
        RecsysSettings(max_movies=2)
    with pytest.raises(ValueError, match="api_port"):
        RecsysSettings(api_port=70000)


def test_clean_genre_format_handles_valid_and_malformed_inputs() -> None:
    """Verify TMDB genre AST parsing handles valid strings, lists, and corrupt input."""
    # Arrange
    raw_ast = "[{'id': 16, 'name': 'Animation'}, {'id': 35, 'name': 'Comedy'}]"
    raw_list = [{"id": 18, "name": "Drama"}]

    # Act & Assert
    assert clean_genre_format(raw_ast) == "Animation, Comedy"
    assert clean_genre_format(raw_list) == "Drama"
    assert clean_genre_format(None) == "Unknown"
    assert clean_genre_format("[]") == "Unknown"
    assert clean_genre_format("{not valid python") == "Unknown"


def test_extract_release_year_parses_dates_and_rejects_invalid() -> None:
    """Verify four-digit year parsing handles valid ISO dates and invalid strings."""
    # Arrange & Act & Assert
    assert extract_release_year("1995-10-30") == 1995
    assert extract_release_year(None) is None
    assert extract_release_year("unknown") is None


def test_builtin_catalog_and_feature_engineering() -> None:
    """Verify feature engineering generates profit, runtime hours, and rating joins."""
    # Arrange
    raw_movies, raw_ratings = get_builtin_movie_catalog()

    # Act
    prepared = prepare_movie_features(raw_movies, raw_ratings)

    # Assert
    assert len(prepared) == 30
    assert {"genre_text", "profit", "duration_hours", "title_len", "is_english", "favorite_movie"}.issubset(
        prepared.columns
    )
    toy_story = prepared[prepared["original_title"] == "Toy Story"].iloc[0]
    assert toy_story["genre_text"] == "Animation, Comedy, Family"
    assert toy_story["profit"] == pytest.approx(343_554_033.0)
    assert toy_story["rating_count"] >= 1


def test_prepare_movie_features_error_paths() -> None:
    """Verify prepare_movie_features rejects missing columns and empty inputs."""
    # Arrange
    bad_df = pd.DataFrame([{"id": 1, "original_title": "Missing Fields"}])
    empty_df = pd.DataFrame(columns=["id", "original_title", "genres", "overview"])

    # Act & Assert
    with pytest.raises(ValueError, match="Missing required"):
        prepare_movie_features(bad_df)
    with pytest.raises(ValueError, match="empty"):
        prepare_movie_features(empty_df)


def test_load_catalog_bounded_disk_and_builtin_fallback(tmp_path: Path) -> None:
    """Verify disk loading respects max_movies cap and falls back cleanly when CSVs absent."""
    # Arrange
    movies_raw, ratings_raw = get_builtin_movie_catalog()
    disk_dir = tmp_path / "disk_data"
    disk_dir.mkdir()
    movies_raw.head(10).to_csv(disk_dir / "movies_metadata.csv", index=False)
    ratings_raw.to_csv(disk_dir / "ratings_small.csv", index=False)

    # Act
    disk_movies, disk_ratings, disk_src = load_catalog(data_dir=disk_dir, max_movies=5, prefer_disk=True)
    fallback_movies, _, fallback_src = load_catalog(data_dir=tmp_path / "missing", max_movies=10, prefer_disk=True)

    # Assert
    assert disk_src == "disk"
    assert len(disk_movies) == 5
    assert len(disk_ratings) > 0
    assert fallback_src == "builtin"
    assert len(fallback_movies) == 30

    with pytest.raises(ValueError, match="max_movies"):
        load_catalog(data_dir=disk_dir, max_movies=2, prefer_disk=False)


def test_compute_eda_summary_returns_metrics_and_rejects_empty() -> None:
    """Verify EDA summary calculates expected aggregations and fails on empty DataFrame."""
    # Arrange
    movies_df, ratings_df, _ = load_catalog(prefer_disk=False)

    # Act
    summary = compute_eda_summary(movies_df, ratings_df)

    # Assert
    assert summary["total_movies"] == 30
    assert summary["total_ratings"] == len(ratings_df)
    assert summary["profitable_movies_count"] == 30
    assert len(summary["top_genres"]) == 5

    with pytest.raises(ValueError, match="empty"):
        compute_eda_summary(movies_df.iloc[0:0], ratings_df)
