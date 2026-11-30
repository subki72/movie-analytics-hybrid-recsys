"""Pure scikit-learn hybrid movie recommender combining TF-IDF and TruncatedSVD."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from movie_recsys.data import compute_eda_summary, prepare_movie_features

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecommendationItemData:
    """Single hybrid movie recommendation with component score breakdown."""

    movie_id: int
    title: str
    genres: str
    overview: str
    vote_average: float
    release_year: int | None
    content_score: float
    collaborative_score: float
    hybrid_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation item to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class HybridMetrics:
    """Training diagnostics and offline reconstruction quality metrics."""

    catalog_size: int
    ratings_count: int
    users_count: int
    svd_components_used: int
    svd_explained_variance: float
    reconstruction_rmse: float
    tfidf_vocabulary_size: int
    fit_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics dataclass to dictionary."""
        return asdict(self)


class HybridRecommendationEngine:
    """Hybrid content + collaborative recommender powered by scikit-learn."""

    def __init__(
        self,
        alpha: float = 0.65,
        svd_components: int = 8,
        max_features: int = 5000,
        cache_ttl_seconds: int = 300,
        cache_max_size: int = 256,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be within [0.0, 1.0], got {alpha}")
        if svd_components < 1:
            raise ValueError(f"svd_components must be >= 1, got {svd_components}")
        if cache_ttl_seconds < 0 or cache_max_size < 1:
            raise ValueError("cache_ttl_seconds must be >= 0 and cache_max_size >= 1")

        self.alpha = alpha
        self.svd_components = svd_components
        self.max_features = max_features
        self.cache_ttl_seconds = cache_ttl_seconds
        self.cache_max_size = cache_max_size

        self.movies_df: pd.DataFrame = pd.DataFrame()
        self.ratings_df: pd.DataFrame = pd.DataFrame()
        self.metrics: HybridMetrics | None = None
        self._content_sim: np.ndarray | None = None
        self._title_to_pos: dict[str, int] = {}
        self._lower_title_to_canonical: dict[str, str] = {}
        self._svd_movie_pos: dict[int, int] = {}
        self._user_pos: dict[int, int] = {}
        self._user_pred_ratings: np.ndarray | None = None
        self._item_latent_sim: np.ndarray | None = None
        self._cache: OrderedDict[tuple[str, int | None, int, float], tuple[float, list[RecommendationItemData]]] = (
            OrderedDict()
        )
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def is_fitted(self) -> bool:
        """Return whether the engine has fitted content and latent matrices."""
        return self._content_sim is not None and not self.movies_df.empty

    def fit(self, movies_df: pd.DataFrame, ratings_df: pd.DataFrame | None = None) -> HybridRecommendationEngine:
        """Fit TF-IDF content similarity and TruncatedSVD collaborative representations.

        Args:
            movies_df: Movie metadata DataFrame.
            ratings_df: Optional user ratings DataFrame with `userId`, `movieId`, `rating`.

        Returns:
            Self after updating internal matrices and metrics.
        """
        started = time.perf_counter()
        prepared = (
            movies_df.reset_index(drop=True)
            if "content_soup" in movies_df.columns and "genre_text" in movies_df.columns
            else prepare_movie_features(movies_df, ratings_df)
        )
        if len(prepared) < 2:
            raise ValueError("At least 2 valid movies are required to fit the recommender.")

        self.movies_df = prepared
        self.ratings_df = ratings_df.copy() if ratings_df is not None else pd.DataFrame()
        self._title_to_pos = {str(title): idx for idx, title in enumerate(prepared["original_title"].tolist())}
        self._lower_title_to_canonical = {title.lower(): title for title in self._title_to_pos}

        vocab_size = self._build_content_matrix(prepared)
        svd_stats = self._fit_collaborative_svd(self.ratings_df)
        self.clear_cache()

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        self.metrics = HybridMetrics(
            catalog_size=len(prepared),
            ratings_count=len(self.ratings_df),
            users_count=len(self._user_pos),
            svd_components_used=int(svd_stats["components"]),
            svd_explained_variance=round(float(svd_stats["explained_variance"]), 4),
            reconstruction_rmse=round(float(svd_stats["rmse"]), 4),
            tfidf_vocabulary_size=vocab_size,
            fit_time_ms=elapsed_ms,
        )
        logger.info(
            "Fitted HybridRecommendationEngine (movies=%d, users=%d, svd_k=%d, rmse=%.4f, %.2fms)",
            self.metrics.catalog_size,
            self.metrics.users_count,
            self.metrics.svd_components_used,
            self.metrics.reconstruction_rmse,
            elapsed_ms,
        )
        return self

    def _build_content_matrix(self, prepared_df: pd.DataFrame) -> int:
        """Vectorize genre and overview text via TF-IDF and compute cosine similarity."""
        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=self.max_features,
            ngram_range=(1, 2),
        )
        tfidf_matrix = vectorizer.fit_transform(prepared_df["content_soup"].fillna("").astype(str))
        self._content_sim = cosine_similarity(tfidf_matrix, tfidf_matrix).astype(np.float64)
        return len(vectorizer.vocabulary_)

    def _fit_collaborative_svd(self, ratings_df: pd.DataFrame) -> dict[str, float]:
        """Factorize user-item rating matrix using scikit-learn TruncatedSVD."""
        self._svd_movie_pos = {}
        self._user_pos = {}
        self._user_pred_ratings = None
        self._item_latent_sim = None

        if ratings_df.empty or not {"userId", "movieId", "rating"}.issubset(ratings_df.columns):
            return {"components": 0.0, "explained_variance": 0.0, "rmse": 0.0}

        clean_ratings = ratings_df[["userId", "movieId", "rating"]].dropna().copy()
        clean_ratings["userId"] = pd.to_numeric(clean_ratings["userId"], errors="coerce")
        clean_ratings["movieId"] = pd.to_numeric(clean_ratings["movieId"], errors="coerce")
        clean_ratings["rating"] = pd.to_numeric(clean_ratings["rating"], errors="coerce")
        clean_ratings = clean_ratings.dropna()
        if clean_ratings.empty:
            return {"components": 0.0, "explained_variance": 0.0, "rmse": 0.0}

        pivot = clean_ratings.pivot_table(index="userId", columns="movieId", values="rating", aggfunc="mean")
        if pivot.shape[0] < 2 or pivot.shape[1] < 2:
            return {"components": 0.0, "explained_variance": 0.0, "rmse": 0.0}

        user_means = pivot.mean(axis=1).to_numpy(dtype=np.float64)
        centered = pivot.sub(user_means, axis=0).fillna(0.0).to_numpy(dtype=np.float64)
        n_components = min(self.svd_components, min(centered.shape) - 1)
        svd = TruncatedSVD(n_components=max(1, n_components), random_state=42)
        user_factors = svd.fit_transform(centered)
        reconstructed = np.clip(user_factors @ svd.components_ + user_means[:, None], 0.5, 5.0)

        observed_mask = ~pivot.isna().to_numpy()
        observed_vals = pivot.fillna(0.0).to_numpy(dtype=np.float64)[observed_mask]
        predicted_vals = reconstructed[observed_mask]
        rmse = float(np.sqrt(np.mean((observed_vals - predicted_vals) ** 2))) if len(observed_vals) else 0.0

        self._user_pos = {int(uid): idx for idx, uid in enumerate(pivot.index.tolist())}
        self._svd_movie_pos = {int(mid): idx for idx, mid in enumerate(pivot.columns.tolist())}
        self._user_pred_ratings = reconstructed
        self._item_latent_sim = cosine_similarity(svd.components_.T).astype(np.float64)

        return {
            "components": float(n_components),
            "explained_variance": float(svd.explained_variance_ratio_.sum()),
            "rmse": rmse,
        }

    def clear_cache(self) -> None:
        """Clear cached recommendation responses and reset cache counters."""
        self._cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def _get_cached(self, key: tuple[str, int | None, int, float]) -> list[RecommendationItemData] | None:
        """Retrieve non-expired cached recommendations if present."""
        entry = self._cache.get(key)
        if entry is None:
            self.cache_misses += 1
            return None
        created_at, payload = entry
        if self.cache_ttl_seconds > 0 and (time.monotonic() - created_at) > self.cache_ttl_seconds:
            del self._cache[key]
            self.cache_misses += 1
            return None
        self._cache.move_to_end(key)
        self.cache_hits += 1
        return list(payload)

    def _set_cached(self, key: tuple[str, int | None, int, float], payload: list[RecommendationItemData]) -> None:
        """Store recommendations in bounded LRU+TTL cache."""
        if self.cache_ttl_seconds == 0:
            return
        self._cache[key] = (time.monotonic(), list(payload))
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_max_size:
            self._cache.popitem(last=False)

    def _resolve_movie_index(self, title: str) -> tuple[int, str]:
        """Resolve exact or case-insensitive movie title to positional catalog index."""
        cleaned = title.strip()
        if not cleaned:
            raise ValueError("Movie title cannot be empty.")
        if cleaned in self._title_to_pos:
            return self._title_to_pos[cleaned], cleaned
        canonical = self._lower_title_to_canonical.get(cleaned.lower())
        if canonical is not None:
            return self._title_to_pos[canonical], canonical
        raise ValueError(f"Movie title not found in catalog: {title!r}")

    def _collaborative_vector(self, seed_movie_id: int, user_id: int | None) -> np.ndarray:
        """Compute collaborative scores in [0, 1] aligned to `self.movies_df` rows."""
        quality_prior = np.clip(self.movies_df["vote_average"].to_numpy(dtype=np.float64) / 10.0, 0.0, 1.0)
        if self._item_latent_sim is None or self._user_pred_ratings is None:
            return quality_prior

        movie_ids = self.movies_df["id"].to_numpy(dtype=int)
        seed_svd_pos = self._svd_movie_pos.get(seed_movie_id)
        latent_scores = quality_prior.copy()

        if seed_svd_pos is not None:
            for row_idx, mid in enumerate(movie_ids):
                cand_svd_pos = self._svd_movie_pos.get(int(mid))
                if cand_svd_pos is not None:
                    latent_scores[row_idx] = (float(self._item_latent_sim[seed_svd_pos, cand_svd_pos]) + 1.0) / 2.0

        if user_id is not None and user_id in self._user_pos:
            user_row = self._user_pred_ratings[self._user_pos[user_id]]
            personalized = quality_prior.copy()
            for row_idx, mid in enumerate(movie_ids):
                cand_svd_pos = self._svd_movie_pos.get(int(mid))
                if cand_svd_pos is not None:
                    personalized[row_idx] = np.clip((float(user_row[cand_svd_pos]) - 0.5) / 4.5, 0.0, 1.0)
            return 0.65 * personalized + 0.35 * latent_scores

        if user_id is not None:
            logger.info("Cold-start fallback for unknown user_id=%s", user_id)
        return 0.70 * latent_scores + 0.30 * quality_prior

    def recommend(
        self,
        title: str,
        user_id: int | None = None,
        top_k: int = 5,
        alpha: float | None = None,
    ) -> list[RecommendationItemData]:
        """Generate top-k hybrid recommendations combining content and SVD collaborative scores.

        Args:
            title: Seed movie title.
            user_id: Optional user ID for personalized TruncatedSVD rating predictions.
            top_k: Number of recommendations to return (`1 <= top_k < catalog_size`).
            alpha: Optional hybrid content weight override in `[0.0, 1.0]`.

        Returns:
            Ranked list of `RecommendationItemData` items.
        """
        if not self.is_fitted or self._content_sim is None:
            raise RuntimeError("HybridRecommendationEngine must be fitted before recommending.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        weight = self.alpha if alpha is None else alpha
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"alpha must be within [0.0, 1.0], got {weight}")

        seed_pos, canonical_title = self._resolve_movie_index(title)
        capped_k = min(top_k, len(self.movies_df) - 1)
        cache_key = (canonical_title, user_id, capped_k, round(weight, 4))
        if cached := self._get_cached(cache_key):
            return cached

        content_vec = np.clip(self._content_sim[seed_pos], 0.0, 1.0)
        seed_movie_id = int(self.movies_df.iloc[seed_pos]["id"])
        collab_vec = self._collaborative_vector(seed_movie_id, user_id)
        hybrid_vec = weight * content_vec + (1.0 - weight) * collab_vec

        ranked_positions = np.argsort(hybrid_vec)[::-1]
        results: list[RecommendationItemData] = []
        for pos in ranked_positions:
            if int(pos) == seed_pos:
                continue
            row = self.movies_df.iloc[int(pos)]
            release_year = row["release_year"]
            results.append(
                RecommendationItemData(
                    movie_id=int(row["id"]),
                    title=str(row["original_title"]),
                    genres=str(row["genre_text"]),
                    overview=str(row["overview"]),
                    vote_average=round(float(row["vote_average"]), 2),
                    release_year=int(release_year) if pd.notna(release_year) else None,
                    content_score=round(float(content_vec[pos]), 4),
                    collaborative_score=round(float(collab_vec[pos]), 4),
                    hybrid_score=round(float(hybrid_vec[pos]), 4),
                )
            )
            if len(results) >= capped_k:
                break

        self._set_cached(cache_key, results)
        logger.info(
            "Generated %d recommendations for %r (user_id=%s, alpha=%.2f)",
            len(results),
            canonical_title,
            user_id,
            weight,
        )
        return results

    def list_movies(
        self,
        limit: int = 50,
        offset: int = 0,
        search: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """List catalog movies with optional title substring search and pagination."""
        if not self.is_fitted:
            raise RuntimeError("HybridRecommendationEngine must be fitted before listing movies.")

        df = self.movies_df
        if search and search.strip():
            term = search.strip().lower()
            df = df[df["original_title"].str.lower().str.contains(term, regex=False)]

        total = len(df)
        end = offset + limit
        sliced = df.iloc[offset:end]
        items = [
            {
                "movie_id": int(row["id"]),
                "title": str(row["original_title"]),
                "genres": str(row["genre_text"]),
                "vote_average": round(float(row["vote_average"]), 2),
                "release_year": int(row["release_year"]) if pd.notna(row["release_year"]) else None,
                "runtime": float(row["runtime"]),
            }
            for _, row in sliced.iterrows()
        ]
        return items, total

    def analytics_summary(
        self,
        genre: str | None = None,
        min_vote_average: float | None = None,
        english_only: bool = False,
    ) -> dict[str, Any]:
        """Compute filtered or global catalog analytics summary."""
        if not self.is_fitted:
            raise RuntimeError("HybridRecommendationEngine must be fitted before analytics.")

        subset = self.movies_df.copy()
        if genre and genre.strip():
            target = genre.strip().lower()
            subset = subset[subset["genre_text"].str.lower().str.contains(target, regex=False)]
        if min_vote_average is not None:
            subset = subset[subset["vote_average"] >= min_vote_average]
        if english_only:
            subset = subset[subset["is_english"]]

        if subset.empty:
            raise ValueError("No movies matched the requested analytics filter.")
        return compute_eda_summary(subset, self.ratings_df)
