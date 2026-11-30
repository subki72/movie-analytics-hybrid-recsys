"""Unit tests for the scikit-learn TF-IDF + TruncatedSVD HybridRecommendationEngine."""

from __future__ import annotations

import pytest

from movie_recsys.data import load_catalog
from movie_recsys.recommender import HybridRecommendationEngine


def test_engine_init_validation_rejects_invalid_params() -> None:
    """Verify constructor enforces valid hybrid alpha, SVD components, and cache limits."""
    # Arrange & Act & Assert
    with pytest.raises(ValueError, match="alpha"):
        HybridRecommendationEngine(alpha=-0.1)
    with pytest.raises(ValueError, match="svd_components"):
        HybridRecommendationEngine(svd_components=0)
    with pytest.raises(ValueError, match="cache_ttl_seconds"):
        HybridRecommendationEngine(cache_ttl_seconds=-1)


def test_engine_fit_and_metrics_with_builtin_catalog() -> None:
    """Verify hybrid engine fits TF-IDF and TruncatedSVD offline and reports valid metrics."""
    # Arrange
    movies_df, ratings_df, _ = load_catalog(prefer_disk=False)
    engine = HybridRecommendationEngine(alpha=0.65, svd_components=8)

    # Act
    engine.fit(movies_df, ratings_df)

    # Assert
    assert engine.is_fitted is True
    assert engine.metrics is not None
    assert engine.metrics.catalog_size == 30
    assert engine.metrics.users_count == 12
    assert engine.metrics.svd_components_used == 8
    assert engine.metrics.svd_explained_variance > 0.8
    assert engine.metrics.reconstruction_rmse < 0.5


def test_recommend_content_collaborative_and_alpha_sensitivity() -> None:
    """Verify recommendations exclude seed title and respond to hybrid alpha weighting."""
    # Arrange
    movies_df, ratings_df, _ = load_catalog(prefer_disk=False)
    engine = HybridRecommendationEngine(alpha=0.65, svd_components=8).fit(movies_df, ratings_df)

    # Act
    content_only = engine.recommend("Toy Story", user_id=1, top_k=5, alpha=1.0)
    collab_only = engine.recommend("Toy Story", user_id=1, top_k=5, alpha=0.0)
    blended = engine.recommend("Toy Story", user_id=1, top_k=5, alpha=0.65)

    # Assert
    assert len(blended) == 5
    assert all(item.title != "Toy Story" for item in blended)
    assert any(item.title == "Toy Story 2" for item in content_only[:2])
    assert content_only[0].hybrid_score == pytest.approx(content_only[0].content_score)
    assert collab_only[0].hybrid_score == pytest.approx(collab_only[0].collaborative_score)


def test_recommend_cold_start_and_case_insensitive_title() -> None:
    """Verify case-insensitive title matching and cold-start fallback for unknown users."""
    # Arrange
    movies_df, ratings_df, _ = load_catalog(prefer_disk=False)
    engine = HybridRecommendationEngine().fit(movies_df, ratings_df)

    # Act
    recs_anon = engine.recommend("inception", user_id=None, top_k=4)
    recs_unknown_user = engine.recommend("INCEPTION", user_id=99999, top_k=4)

    # Assert
    assert len(recs_anon) == 4
    assert [item.title for item in recs_anon] == [item.title for item in recs_unknown_user]


def test_recommend_cache_hit_and_eviction() -> None:
    """Verify TTL+LRU cache hits on repeated queries and bounded size eviction."""
    # Arrange
    movies_df, ratings_df, _ = load_catalog(prefer_disk=False)
    engine = HybridRecommendationEngine(cache_ttl_seconds=60, cache_max_size=1).fit(movies_df, ratings_df)

    # Act
    _ = engine.recommend("Inception", user_id=4, top_k=3)
    _ = engine.recommend("Inception", user_id=4, top_k=3)
    hits_after_repeat = engine.cache_hits
    _ = engine.recommend("Toy Story", user_id=1, top_k=3)

    # Assert
    assert hits_after_repeat == 1
    assert engine.cache_misses == 2
    assert len(engine._cache) == 1

    engine.clear_cache()
    assert engine.cache_hits == 0
    assert engine.cache_misses == 0


def test_recommend_and_analytics_error_paths() -> None:
    """Verify unfitted calls, unknown titles, and content-only fallback behavior."""
    # Arrange
    movies_df, _, _ = load_catalog(prefer_disk=False)
    unfitted = HybridRecommendationEngine()

    # Act & Assert (unfitted guards)
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.recommend("Toy Story")
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.list_movies()
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.analytics_summary()

    # Fit without ratings (pure content fallback)
    content_engine = HybridRecommendationEngine().fit(movies_df, None)
    assert content_engine.metrics is not None
    assert content_engine.metrics.svd_components_used == 0
    assert len(content_engine.recommend("The Matrix", top_k=3)) == 3

    # Invalid recommend / analytics inputs
    with pytest.raises(ValueError, match="empty"):
        content_engine.recommend("   ")
    with pytest.raises(ValueError, match="not found"):
        content_engine.recommend("Does Not Exist Movie")
    with pytest.raises(ValueError, match="top_k"):
        content_engine.recommend("The Matrix", top_k=0)
    with pytest.raises(ValueError, match="alpha"):
        content_engine.recommend("The Matrix", alpha=1.2)
    with pytest.raises(ValueError, match="No movies matched"):
        content_engine.analytics_summary(genre="NoSuchGenreXYZ")

    items, total = content_engine.list_movies(limit=5, offset=0, search="Toy")
    assert total == 2
    assert len(items) == 2
