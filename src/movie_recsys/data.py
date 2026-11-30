"""Offline catalog ingestion, feature engineering, and EDA summaries."""

from __future__ import annotations

import ast
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from movie_recsys.catalog_data import BUILTIN_MOVIES, BUILTIN_USER_TASTES

logger = logging.getLogger(__name__)

REQUIRED_MOVIE_COLUMNS: tuple[str, ...] = ("id", "original_title", "genres", "overview")


def clean_genre_format(raw_data: Any) -> str:
    """Parse TMDB genre payload into a clean comma-separated string.

    Args:
        raw_data: Stringified Python/JSON list of genre dictionaries or a list.

    Returns:
        Comma-separated genre names, or `"Unknown"` if empty or unparseable.
    """
    if raw_data is None:
        return "Unknown"

    try:
        parsed = ast.literal_eval(raw_data) if isinstance(raw_data, str) else raw_data
        if not isinstance(parsed, list) or not parsed:
            return "Unknown"
        names = [str(item["name"]).strip() for item in parsed if isinstance(item, dict) and item.get("name")]
        return ", ".join(names) if names else "Unknown"
    except (ValueError, SyntaxError, TypeError, KeyError) as exc:
        logger.debug("Unparseable genre value %r: %s", raw_data, exc)
        return "Unknown"


def extract_release_year(release_date: Any) -> int | None:
    """Extract the four-digit release year from a date string."""
    if release_date is None:
        return None
    text = str(release_date).strip()
    if len(text) >= 4 and text[:4].isdigit():
        return int(text[:4])
    return None


def get_builtin_movie_catalog() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the deterministic offline movie metadata and user-rating datasets.

    Returns:
        Tuple of `(movies_df, ratings_df)` ready for feature engineering and training.
    """
    movies_df = pd.DataFrame(BUILTIN_MOVIES)
    rating_rows: list[dict[str, Any]] = []
    timestamp_base = 1_577_836_800
    offset = 0
    for user_id, item_scores in BUILTIN_USER_TASTES.items():
        for movie_id, score in item_scores.items():
            rating_rows.append(
                {
                    "userId": user_id,
                    "movieId": movie_id,
                    "rating": float(score),
                    "timestamp": timestamp_base + offset * 3600,
                }
            )
            offset += 1
    ratings_df = pd.DataFrame(rating_rows)
    return movies_df, ratings_df


def prepare_movie_features(movies_df: pd.DataFrame, ratings_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Clean movie metadata, engineer notebook parity features, and merge rating aggregates.

    Args:
        movies_df: Raw movie metadata DataFrame.
        ratings_df: Optional user ratings DataFrame with `movieId` and `rating`.

    Returns:
        Cleaned, feature-enriched DataFrame indexed cleanly from `0..N-1`.

    Raises:
        ValueError: If required columns are missing or no valid movie rows remain.
    """
    missing_cols = [col for col in REQUIRED_MOVIE_COLUMNS if col not in movies_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required movie columns: {', '.join(missing_cols)}")

    df = movies_df.copy()
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df = df.dropna(subset=["id", "original_title"])
    df["id"] = df["id"].astype(int)
    df["original_title"] = df["original_title"].astype(str).str.strip()
    df = df[df["original_title"] != ""]
    if df.empty:
        raise ValueError("Movie catalog is empty after removing invalid rows.")

    for numeric_col in ("budget", "revenue", "runtime", "popularity", "vote_average", "vote_count"):
        if numeric_col not in df.columns:
            df[numeric_col] = 0.0
        df[numeric_col] = pd.to_numeric(df[numeric_col], errors="coerce").fillna(0.0)

    df = df.sort_values(by=["vote_count", "popularity"], ascending=False)
    df = df.drop_duplicates(subset=["original_title"], keep="first")

    df["title"] = df.get("title", df["original_title"]).fillna(df["original_title"]).astype(str)
    df["overview"] = df["overview"].fillna("No overview available.").astype(str).str.strip()
    df["original_language"] = df.get("original_language", "en").fillna("en").astype(str)
    df["release_date"] = df.get("release_date", "").fillna("").astype(str)
    df["genre_text"] = df["genres"].apply(clean_genre_format)
    df["profit"] = df["revenue"] - df["budget"]
    df["duration_hours"] = (df["runtime"] / 60.0).round(2)
    df["title_len"] = df["original_title"].str.len()
    df["is_english"] = df["original_language"] == "en"
    df["release_year"] = df["release_date"].apply(extract_release_year)
    df["content_soup"] = df["original_title"] + " " + df["genre_text"] + " " + df["overview"]

    if ratings_df is not None and not ratings_df.empty:
        agg = (
            ratings_df.groupby("movieId", as_index=False)["rating"]
            .agg(rating_mean="mean", rating_median="median", rating_count="count")
            .rename(columns={"movieId": "id"})
        )
        df = df.merge(agg, on="id", how="left")
    else:
        df["rating_mean"] = pd.NA
        df["rating_median"] = pd.NA
        df["rating_count"] = 0

    df["rating_count"] = pd.to_numeric(df["rating_count"], errors="coerce").fillna(0).astype(int)
    df["rating_mean"] = pd.to_numeric(df["rating_mean"], errors="coerce")
    df["rating_median"] = pd.to_numeric(df["rating_median"], errors="coerce")
    df["favorite_movie"] = df["rating_median"].fillna(df["vote_average"] / 2.0) >= 3.0

    return df.reset_index(drop=True)


def load_catalog(
    data_dir: Path | str | None = None,
    max_movies: int = 2000,
    prefer_disk: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load bounded movie and rating datasets from disk or fall back to built-in catalog.

    Args:
        data_dir: Directory containing `movies_metadata.csv` and `ratings_small.csv`.
        max_movies: Upper bound on loaded movies to keep memory and fit latency bounded.
        prefer_disk: Whether to read CSV files from disk if available.

    Returns:
        Tuple of `(prepared_movies_df, ratings_df, source_name)` where `source_name`
        is `"disk"` or `"builtin"`.
    """
    if max_movies < 5:
        raise ValueError(f"max_movies must be >= 5, got {max_movies}")

    base_dir = Path(data_dir) if data_dir is not None else Path("Data")
    movies_csv = base_dir / "movies_metadata.csv"
    ratings_csv = base_dir / "ratings_small.csv"

    if prefer_disk and movies_csv.exists() and ratings_csv.exists():
        logger.info("Loading bounded catalog (max_movies=%d) from %s", max_movies, base_dir)
        raw_movies = pd.read_csv(movies_csv, low_memory=False)
        raw_ratings = pd.read_csv(ratings_csv)

        raw_movies["id_num"] = pd.to_numeric(raw_movies["id"], errors="coerce")
        raw_movies = raw_movies.dropna(subset=["id_num", "original_title"])
        raw_movies["id_num"] = raw_movies["id_num"].astype(int)
        raw_movies["vote_count_num"] = pd.to_numeric(raw_movies.get("vote_count"), errors="coerce").fillna(0.0)

        rated_ids = set(pd.to_numeric(raw_ratings["movieId"], errors="coerce").dropna().astype(int).tolist())
        raw_movies["has_ratings"] = raw_movies["id_num"].isin(rated_ids).astype(int)
        bounded_movies = (
            raw_movies.sort_values(by=["has_ratings", "vote_count_num"], ascending=[False, False])
            .head(max_movies)
            .drop(columns=["id_num", "vote_count_num", "has_ratings"])
        )

        prepared_movies = prepare_movie_features(bounded_movies, raw_ratings)
        kept_ids = set(prepared_movies["id"].tolist())
        filtered_ratings = raw_ratings[raw_ratings["movieId"].isin(kept_ids)].copy()
        logger.info("Loaded %d movies and %d ratings from disk", len(prepared_movies), len(filtered_ratings))
        return prepared_movies, filtered_ratings, "disk"

    logger.info("Using curated built-in offline movie catalog")
    builtin_movies, builtin_ratings = get_builtin_movie_catalog()
    prepared_builtin = prepare_movie_features(builtin_movies, builtin_ratings)
    return prepared_builtin, builtin_ratings, "builtin"


def compute_eda_summary(movies_df: pd.DataFrame, ratings_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Compute exploratory data analytics metrics over the active movie catalog.

    Args:
        movies_df: Feature-enriched movies DataFrame.
        ratings_df: Optional ratings DataFrame.

    Returns:
        Dictionary with catalog counts, runtime/profitability stats, and top lists.
    """
    if movies_df.empty:
        raise ValueError("Cannot compute EDA summary on an empty DataFrame.")

    genre_counter: Counter[str] = Counter()
    for raw_genres in movies_df["genre_text"].astype(str):
        for genre in raw_genres.split(","):
            cleaned = genre.strip()
            if cleaned and cleaned != "Unknown":
                genre_counter[cleaned] += 1

    profitable_count = int((movies_df["profit"] > 0).sum())
    total_movies = len(movies_df)
    top_profit_rows = movies_df.sort_values(by="profit", ascending=False).head(5)
    top_rated_rows = movies_df.sort_values(by=["vote_average", "vote_count"], ascending=[False, False]).head(5)

    return {
        "total_movies": total_movies,
        "total_ratings": len(ratings_df) if ratings_df is not None else 0,
        "english_ratio": round(float(movies_df["is_english"].mean()), 4),
        "avg_runtime_minutes": round(float(movies_df["runtime"].mean()), 2),
        "median_runtime_minutes": round(float(movies_df["runtime"].median()), 2),
        "avg_vote_average": round(float(movies_df["vote_average"].mean()), 2),
        "profitable_movies_count": profitable_count,
        "profitable_ratio": round(profitable_count / total_movies, 4),
        "top_genres": [{"genre": name, "count": count} for name, count in genre_counter.most_common(5)],
        "top_profitable_movies": [
            {"title": str(row["original_title"]), "profit": float(row["profit"])}
            for _, row in top_profit_rows.iterrows()
        ],
        "top_rated_movies": [
            {"title": str(row["original_title"]), "vote_average": float(row["vote_average"])}
            for _, row in top_rated_rows.iterrows()
        ],
    }
