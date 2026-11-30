"""FastAPI REST service for hybrid movie recommendations and catalog analytics."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from movie_recsys import __version__
from movie_recsys.config import RecsysSettings, configure_logging, load_settings
from movie_recsys.data import load_catalog
from movie_recsys.recommender import HybridRecommendationEngine

logger = logging.getLogger(__name__)


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        if max_requests < 1 or window_seconds < 1:
            raise ValueError("max_requests and window_seconds must be >= 1")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def is_allowed(self, client_key: str) -> tuple[bool, int]:
        """Check and record a request attempt for `client_key`.

        Returns:
            Tuple `(allowed, retry_after_seconds)`.
        """
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(bucket[0] + self.window_seconds - now) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class HealthResponse(BaseModel):
    """Service liveness and model readiness payload."""

    status: str
    service: str
    version: str
    catalog_source: str
    catalog_size: int
    svd_components: int
    uptime_seconds: float
    metrics: dict[str, Any]


class RecommendationRequest(BaseModel):
    """Input payload for hybrid recommendation inference."""

    title: str = Field(..., min_length=1, max_length=200)
    user_id: int | None = Field(default=None, ge=1)
    top_k: int = Field(default=5, ge=1, le=25)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)


class RecommendationItem(BaseModel):
    """Single recommended movie with content, collaborative, and hybrid scores."""

    movie_id: int
    title: str
    genres: str
    overview: str
    vote_average: float
    release_year: int | None
    content_score: float
    collaborative_score: float
    hybrid_score: float


class RecommendationResponse(BaseModel):
    """Response wrapper containing ranked hybrid movie recommendations."""

    seed_title: str
    user_id: int | None
    alpha_used: float
    count: int
    recommendations: list[RecommendationItem]


class MovieSummary(BaseModel):
    """Catalog summary row returned by GET /movies."""

    movie_id: int
    title: str
    genres: str
    vote_average: float
    release_year: int | None
    runtime: float


class MoviesListResponse(BaseModel):
    """Paginated movie catalog listing."""

    total: int
    limit: int
    offset: int
    movies: list[MovieSummary]


class AnalyzeRequest(BaseModel):
    """Optional filter criteria for catalog EDA analytics."""

    genre: str | None = Field(default=None, max_length=60)
    min_vote_average: float | None = Field(default=None, ge=0.0, le=10.0)
    english_only: bool = False


class AnalyzeResponse(BaseModel):
    """Exploratory movie analytics response payload."""

    total_movies: int
    total_ratings: int
    english_ratio: float
    avg_runtime_minutes: float
    median_runtime_minutes: float
    avg_vote_average: float
    profitable_movies_count: int
    profitable_ratio: float
    top_genres: list[dict[str, Any]]
    top_profitable_movies: list[dict[str, Any]]
    top_rated_movies: list[dict[str, Any]]


def _build_default_engine(settings: RecsysSettings) -> tuple[HybridRecommendationEngine, str]:
    """Load catalog and fit a fresh HybridRecommendationEngine from settings."""
    movies_df, ratings_df, source_name = load_catalog(
        data_dir=settings.data_dir,
        max_movies=settings.max_movies,
        prefer_disk=settings.prefer_disk_data,
    )
    engine = HybridRecommendationEngine(
        alpha=settings.hybrid_alpha,
        svd_components=settings.svd_components,
        cache_ttl_seconds=settings.cache_ttl_seconds,
        cache_max_size=settings.cache_max_size,
    ).fit(movies_df, ratings_df)
    return engine, source_name


def _ensure_engine(app: FastAPI) -> HybridRecommendationEngine:
    """Return initialized engine from app state, fitting lazily if lifespan has not run."""
    engine: HybridRecommendationEngine | None = getattr(app.state, "engine", None)
    if engine is not None and engine.is_fitted:
        return engine

    settings: RecsysSettings = app.state.settings
    fitted_engine, source_name = _build_default_engine(settings)
    app.state.engine = fitted_engine
    app.state.catalog_source = source_name
    return fitted_engine


def _enforce_rate_limit(request: Request) -> None:
    """Enforce sliding-window rate limiting per client host."""
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = limiter.is_allowed(client_ip)
    if not allowed:
        logger.warning("Rate limit exceeded for client=%s (retry_after=%ds)", client_ip, retry_after)
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )


def create_app(
    settings: RecsysSettings | None = None,
    engine: HybridRecommendationEngine | None = None,
    catalog_source: str = "builtin",
) -> FastAPI:
    """Create and configure the FastAPI application with dependency injection support."""
    active_settings = settings or load_settings()
    configure_logging(active_settings.log_level)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        fastapi_app.state.started_at = time.monotonic()
        _ensure_engine(fastapi_app)
        logger.info("FastAPI hybrid recsys service ready (source=%s)", fastapi_app.state.catalog_source)
        yield
        logger.info("Shutting down FastAPI hybrid recsys service")

    fastapi_app = FastAPI(
        title="Movie Analytics & Hybrid Recommender API",
        version=__version__,
        description="Production hybrid TF-IDF + TruncatedSVD movie recommendation and analytics service.",
        lifespan=lifespan,
    )
    fastapi_app.state.settings = active_settings
    fastapi_app.state.engine = engine
    fastapi_app.state.catalog_source = catalog_source
    fastapi_app.state.started_at = time.monotonic()
    fastapi_app.state.rate_limiter = SlidingWindowRateLimiter(
        max_requests=active_settings.rate_limit_requests,
        window_seconds=active_settings.rate_limit_window_seconds,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @fastapi_app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health(request: Request) -> HealthResponse:
        active_engine = _ensure_engine(request.app)
        metrics_dict = active_engine.metrics.to_dict() if active_engine.metrics else {}
        uptime = round(max(0.0, time.monotonic() - float(request.app.state.started_at)), 2)
        return HealthResponse(
            status="ok",
            service=active_settings.app_name,
            version=__version__,
            catalog_source=str(request.app.state.catalog_source),
            catalog_size=len(active_engine.movies_df),
            svd_components=int(metrics_dict.get("svd_components_used", 0)),
            uptime_seconds=uptime,
            metrics=metrics_dict,
        )

    @fastapi_app.get("/movies", response_model=MoviesListResponse, tags=["catalog"])
    def list_movies(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        search: str | None = Query(default=None, max_length=100),
        _: None = Depends(_enforce_rate_limit),
    ) -> MoviesListResponse:
        active_engine = _ensure_engine(request.app)
        rows, total = active_engine.list_movies(limit=limit, offset=offset, search=search)
        return MoviesListResponse(
            total=total,
            limit=limit,
            offset=offset,
            movies=[MovieSummary(**item) for item in rows],
        )

    @fastapi_app.post("/recommend", response_model=RecommendationResponse, tags=["recommendations"])
    def recommend(
        payload: RecommendationRequest,
        request: Request,
        _: None = Depends(_enforce_rate_limit),
    ) -> RecommendationResponse:
        active_engine = _ensure_engine(request.app)
        try:
            items = active_engine.recommend(
                title=payload.title,
                user_id=payload.user_id,
                top_k=payload.top_k,
                alpha=payload.alpha,
            )
        except ValueError as exc:
            logger.warning("Recommendation request rejected (%s): %s", payload.title, exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        alpha_used = active_engine.alpha if payload.alpha is None else payload.alpha
        return RecommendationResponse(
            seed_title=payload.title,
            user_id=payload.user_id,
            alpha_used=alpha_used,
            count=len(items),
            recommendations=[RecommendationItem(**item.to_dict()) for item in items],
        )

    @fastapi_app.post("/analyze", response_model=AnalyzeResponse, tags=["analytics"])
    def analyze(
        payload: AnalyzeRequest,
        request: Request,
        _: None = Depends(_enforce_rate_limit),
    ) -> AnalyzeResponse:
        active_engine = _ensure_engine(request.app)
        try:
            summary = active_engine.analytics_summary(
                genre=payload.genre,
                min_vote_average=payload.min_vote_average,
                english_only=payload.english_only,
            )
        except ValueError as exc:
            logger.warning("Analytics query returned empty subset: %s", exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return AnalyzeResponse(**summary)

    return fastapi_app


app = create_app()
