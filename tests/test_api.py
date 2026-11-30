"""Integration tests for the FastAPI recommendation and analytics service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from movie_recsys.api import create_app
from movie_recsys.config import RecsysSettings


def _test_settings(**overrides: float | bool | str) -> RecsysSettings:
    """Build deterministic offline RecsysSettings for FastAPI TestClient."""
    defaults = {
        "app_env": "test",
        "prefer_disk_data": False,
        "rate_limit_requests": 20,
        "rate_limit_window_seconds": 60,
        "cache_ttl_seconds": 60,
    }
    defaults.update(overrides)
    return RecsysSettings(**defaults)  # type: ignore[arg-type]


def test_health_endpoint_returns_ready_metrics() -> None:
    """Verify GET /health returns service readiness and fitted model metrics."""
    # Arrange
    app = create_app(settings=_test_settings())

    # Act
    with TestClient(app) as client:
        response = client.get("/health")

    # Assert
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["catalog_source"] == "builtin"
    assert payload["catalog_size"] == 30
    assert payload["svd_components"] == 8


def test_movies_endpoint_pagination_and_search() -> None:
    """Verify GET /movies supports search filtering and pagination."""
    # Arrange
    app = create_app(settings=_test_settings())

    # Act
    with TestClient(app) as client:
        response = client.get("/movies", params={"search": "Toy", "limit": 5, "offset": 0})

    # Assert
    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 2
    titles = [movie["title"] for movie in payload["movies"]]
    assert "Toy Story" in titles
    assert "Toy Story 2" in titles


def test_recommend_endpoint_happy_path_and_user_id() -> None:
    """Verify POST /recommend returns scored hybrid recommendations for a valid movie."""
    # Arrange
    app = create_app(settings=_test_settings())

    # Act
    with TestClient(app) as client:
        response = client.post(
            "/recommend",
            json={"title": "Inception", "user_id": 4, "top_k": 3, "alpha": 0.6},
        )

    # Assert
    assert response.status_code == 200
    payload = response.json()
    assert payload["seed_title"] == "Inception"
    assert payload["count"] == 3
    assert payload["alpha_used"] == 0.6
    for rec in payload["recommendations"]:
        assert 0.0 <= rec["hybrid_score"] <= 1.0
        assert rec["title"] != "Inception"


def test_recommend_endpoint_validation_and_not_found() -> None:
    """Verify POST /recommend enforces schema bounds (422) and handles missing titles (404)."""
    # Arrange
    app = create_app(settings=_test_settings())

    # Act & Assert
    with TestClient(app) as client:
        bad_schema = client.post("/recommend", json={"title": "Inception", "top_k": 0})
        missing_movie = client.post("/recommend", json={"title": "Movie That Does Not Exist"})

    assert bad_schema.status_code == 422
    assert missing_movie.status_code == 404


def test_analyze_endpoint_filtered_and_empty_404() -> None:
    """Verify POST /analyze aggregates filtered metrics and returns 404 on empty subsets."""
    # Arrange
    app = create_app(settings=_test_settings())

    # Act
    with TestClient(app) as client:
        ok_resp = client.post(
            "/analyze",
            json={"genre": "Science Fiction", "min_vote_average": 7.0, "english_only": True},
        )
        empty_resp = client.post("/analyze", json={"genre": "NonExistentGenreXYZ"})

    # Assert
    assert ok_resp.status_code == 200
    assert ok_resp.json()["total_movies"] >= 5
    assert empty_resp.status_code == 404


def test_rate_limiter_returns_429_with_retry_after() -> None:
    """Verify sliding-window rate limiter rejects burst requests with HTTP 429."""
    # Arrange
    app = create_app(settings=_test_settings(rate_limit_requests=2, rate_limit_window_seconds=60))

    # Act
    with TestClient(app) as client:
        first = client.get("/movies")
        second = client.get("/movies")
        third = client.get("/movies")

    # Assert
    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert "Retry-After" in third.headers


def test_global_exception_handler_masks_internal_traceback() -> None:
    """Verify unhandled internal errors return safe 500 JSON without leaking details."""

    # Arrange
    class _FailingEngine:
        is_fitted = True
        alpha = 0.65
        movies_df = ()

        def recommend(self, **_kwargs: object) -> list[object]:
            raise RuntimeError("sensitive internal trace")

    app = create_app(settings=_test_settings(), engine=_FailingEngine())  # type: ignore[arg-type]

    # Act
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/recommend", json={"title": "Toy Story"})

    # Assert
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
