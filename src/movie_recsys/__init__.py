"""Movie Analytics & Hybrid Recommendation System package."""

from __future__ import annotations

from movie_recsys.config import RecsysSettings, configure_logging, load_settings
from movie_recsys.data import (
    clean_genre_format,
    compute_eda_summary,
    get_builtin_movie_catalog,
    load_catalog,
    prepare_movie_features,
)
from movie_recsys.recommender import HybridMetrics, HybridRecommendationEngine, RecommendationItemData

__version__ = "1.0.0"

__all__ = [
    "HybridMetrics",
    "HybridRecommendationEngine",
    "RecommendationItemData",
    "RecsysSettings",
    "__version__",
    "clean_genre_format",
    "compute_eda_summary",
    "configure_logging",
    "get_builtin_movie_catalog",
    "load_catalog",
    "load_settings",
    "prepare_movie_features",
]
