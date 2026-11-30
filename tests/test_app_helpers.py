"""Offline unit tests for Streamlit app helper functions without live UI or network."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import app


class _OkTranslator:
    """Stub translator returning deterministic translated output."""

    def translate(self, text: str) -> str:
        return f"[ID] {text}"


class _FailingTranslator:
    """Stub translator simulating network failure."""

    def translate(self, _text: str) -> str:
        raise RuntimeError("network unreachable")


class _SlowTranslator:
    """Stub translator simulating timeout."""

    def translate(self, text: str) -> str:
        time.sleep(0.2)
        return text


def test_app_import_is_lazy_and_clean_genre_format() -> None:
    """Verify clean_genre_format parses TMDB genre lists and falls back on bad input."""
    # Arrange & Act & Assert
    assert app.clean_genre_format("[{'id': 28, 'name': 'Action'}, {'id': 18, 'name': 'Drama'}]") == "Action, Drama"
    assert app.clean_genre_format([{"name": "Comedy"}]) == "Comedy"
    assert app.clean_genre_format(None) == "Unknown"
    assert app.clean_genre_format("corrupt{payload") == "Unknown"


def test_compute_content_recommendations_ranks_similar_movies() -> None:
    """Verify content similarity ranking excludes seed movie and validates inputs."""
    # Arrange
    movies_df = pd.DataFrame(
        [
            {"original_title": "Movie A", "genres": "[]", "overview": "A", "vote_average": 7.0},
            {"original_title": "Movie B", "genres": "[]", "overview": "B", "vote_average": 8.0},
            {"original_title": "Movie C", "genres": "[]", "overview": "C", "vote_average": 6.5},
            {"original_title": "Movie D", "genres": "[]", "overview": "D", "vote_average": 7.5},
        ]
    )
    cosine_sim = np.array(
        [
            [1.0, 0.9, 0.2, 0.7],
            [0.9, 1.0, 0.1, 0.4],
            [0.2, 0.1, 1.0, 0.3],
            [0.7, 0.4, 0.3, 1.0],
        ]
    )
    indices = pd.Series([0, 1, 2, 3], index=movies_df["original_title"])

    # Act
    recs = app.compute_content_recommendations("Movie A", movies_df, cosine_sim, indices, top_k=2)

    # Assert
    assert recs["original_title"].tolist() == ["Movie B", "Movie D"]
    with pytest.raises(ValueError, match="not found"):
        app.compute_content_recommendations("Missing Movie", movies_df, cosine_sim, indices)
    with pytest.raises(ValueError, match="positive integer"):
        app.compute_content_recommendations("Movie A", movies_df, cosine_sim, indices, top_k=0)


def test_safe_translate_overview_uses_translator_and_falls_back_on_error() -> None:
    """Verify overview translation succeeds with stub and falls back safely on errors/timeouts."""
    # Arrange
    sample = "Toys come alive when humans leave."

    # Act & Assert
    assert app.safe_translate_overview(sample, translator=_OkTranslator()) == f"[ID] {sample}"
    assert app.safe_translate_overview(sample, translator=_FailingTranslator()) == sample
    assert app.safe_translate_overview(sample, timeout_seconds=0.02, translator=_SlowTranslator()) == sample
    assert app.safe_translate_overview("") == "Sinopsis tidak tersedia."


def test_load_data_raises_when_artifacts_missing(tmp_path: Path) -> None:
    """Verify lazy load_data raises clear FileNotFoundError when pkl files do not exist."""
    # Arrange & Act & Assert
    with pytest.raises(FileNotFoundError, match="Missing required model artifact"):
        app.load_data(models_dir=tmp_path)
