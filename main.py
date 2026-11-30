"""CLI entrypoint for health verification, offline hybrid demo, and API serving."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from movie_recsys.config import RecsysSettings
    from movie_recsys.recommender import HybridRecommendationEngine

logger = logging.getLogger(__name__)


def _ensure_src_on_path() -> None:
    """Add `src/` to `sys.path` when running directly from a source checkout."""
    src_dir = Path(__file__).resolve().parent / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Movie Analytics & Hybrid Recommendation Engine CLI",
    )
    parser.add_argument("--health", action="store_true", help="Run readiness check and print JSON status")
    parser.add_argument("--demo", action="store_true", help="Run offline hybrid recommendation and EDA demo")
    parser.add_argument("--title", type=str, default=None, help="Movie title for single CLI recommendation query")
    parser.add_argument("--user-id", type=int, default=None, help="Optional user ID for SVD personalization")
    parser.add_argument("--top-k", type=int, default=5, help="Number of recommendations to display")
    parser.add_argument("--alpha", type=float, default=None, help="Hybrid content weight in [0.0, 1.0]")
    parser.add_argument("--use-disk", action="store_true", help="Prefer bounded CSV datasets from Data/ if present")
    parser.add_argument("--serve", action="store_true", help="Start the FastAPI HTTP server")
    parser.add_argument("--host", type=str, default=None, help="Host bind override for --serve")
    parser.add_argument("--port", type=int, default=None, help="Port override for --serve")
    return parser


def initialize_engine(settings: RecsysSettings, prefer_disk: bool = False) -> tuple[HybridRecommendationEngine, str]:
    """Load catalog and fit the hybrid recommendation engine."""
    _ensure_src_on_path()
    from movie_recsys.data import load_catalog
    from movie_recsys.recommender import HybridRecommendationEngine

    movies_df, ratings_df, source_name = load_catalog(
        data_dir=settings.data_dir,
        max_movies=settings.max_movies,
        prefer_disk=prefer_disk,
    )
    engine = HybridRecommendationEngine(
        alpha=settings.hybrid_alpha,
        svd_components=settings.svd_components,
        cache_ttl_seconds=settings.cache_ttl_seconds,
        cache_max_size=settings.cache_max_size,
    ).fit(movies_df, ratings_df)
    return engine, source_name


def run_health(settings: RecsysSettings, prefer_disk: bool = False) -> dict[str, Any]:
    """Execute readiness verification against settings, data loader, and model fit."""
    engine, source_name = initialize_engine(settings, prefer_disk=prefer_disk)
    metrics_dict = engine.metrics.to_dict() if engine.metrics else {}
    return {
        "status": "ok",
        "service": settings.app_name,
        "catalog_source": source_name,
        "catalog_size": len(engine.movies_df),
        "metrics": metrics_dict,
    }


def run_demo(settings: RecsysSettings, prefer_disk: bool = False, top_k: int = 5) -> dict[str, Any]:
    """Execute end-to-end offline hybrid recommendation and EDA summary demo."""
    _ensure_src_on_path()
    from movie_recsys.data import compute_eda_summary

    engine, source_name = initialize_engine(settings, prefer_disk=prefer_disk)
    eda = compute_eda_summary(engine.movies_df, engine.ratings_df)
    toy_story_recs = [item.to_dict() for item in engine.recommend("Toy Story", user_id=1, top_k=top_k)]
    inception_recs = [item.to_dict() for item in engine.recommend("Inception", user_id=None, top_k=top_k)]
    return {
        "catalog_source": source_name,
        "model_metrics": engine.metrics.to_dict() if engine.metrics else {},
        "eda_summary": eda,
        "sample_recommendations": {
            "Toy Story (user_id=1)": toy_story_recs,
            "Inception (cold_start)": inception_recs,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and execute the requested CLI workflow."""
    _ensure_src_on_path()
    from movie_recsys.config import configure_logging, load_settings

    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()
    configure_logging(settings.log_level)

    prefer_disk = bool(args.use_disk or settings.prefer_disk_data)

    if args.serve:
        import uvicorn

        host = args.host or settings.api_host
        port = args.port or settings.api_port
        logger.info("Starting FastAPI server on %s:%d", host, port)
        uvicorn.run("movie_recsys.api:app", host=host, port=port, reload=False)
        return 0

    try:
        if args.health:
            payload = run_health(settings, prefer_disk=prefer_disk)
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
            return 0

        if args.title:
            engine, source_name = initialize_engine(settings, prefer_disk=prefer_disk)
            items = engine.recommend(
                title=args.title,
                user_id=args.user_id,
                top_k=args.top_k,
                alpha=args.alpha,
            )
            payload = {
                "catalog_source": source_name,
                "seed_title": args.title,
                "user_id": args.user_id,
                "recommendations": [item.to_dict() for item in items],
            }
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
            return 0

        payload = run_demo(settings, prefer_disk=prefer_disk, top_k=args.top_k)
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0
    except ValueError as exc:
        logger.error("Invalid CLI input or request: %s", exc)
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
