"""Streamlit web dashboard for interactive movie recommendations."""

from __future__ import annotations

import ast
import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

try:
    import streamlit as st
except ImportError:  # pragma: no cover - optional UI dependency
    st = None  # type: ignore[assignment]

try:
    from deep_translator import GoogleTranslator
    from deep_translator.exceptions import BaseError as TranslatorBaseError
except ImportError:  # pragma: no cover - optional UI dependency
    GoogleTranslator = None  # type: ignore[assignment,misc]
    TranslatorBaseError = RuntimeError  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = Path("Models")
DEFAULT_TRANSLATION_TIMEOUT_SECONDS = 5.0
DEFAULT_TOP_K = 5


def _cache_resource(func: Any) -> Any:
    """Apply Streamlit cache_resource decorator when Streamlit is available."""
    if st is not None:
        return st.cache_resource(func)
    return func


@_cache_resource
def load_data(models_dir: Path | str = DEFAULT_MODELS_DIR) -> tuple[pd.DataFrame, Any, pd.Series]:
    """Load serialized movie metadata, similarity matrix, and title index lazily.

    Args:
        models_dir: Directory containing serialized `.pkl` artifacts.

    Returns:
        Tuple of `(movies_df, cosine_sim_matrix, title_to_index_series)`.

    Raises:
        FileNotFoundError: If any required model artifact is missing.
    """
    base_dir = Path(models_dir)
    required_files = {
        "movies": base_dir / "movie_data.pkl",
        "cosine_sim": base_dir / "cosine_sim.pkl",
        "indices": base_dir / "indices.pkl",
    }
    missing = [str(path) for path in required_files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required model artifact(s): {', '.join(missing)}")

    logger.info("Loading recommendation artifacts from %s", base_dir)
    movies_small: pd.DataFrame = joblib.load(required_files["movies"])
    cosine_sim = joblib.load(required_files["cosine_sim"])
    indices: pd.Series = joblib.load(required_files["indices"])
    return movies_small, cosine_sim, indices


def clean_genre_format(raw_data: Any) -> str:
    """Parse TMDB genre payload into a comma-separated string.

    Args:
        raw_data: Stringified list of genre dicts or an already parsed list.

    Returns:
        Comma-separated genre names, or `"Unknown"` if parsing fails.
    """
    if raw_data is None:
        return "Unknown"

    try:
        data_list = ast.literal_eval(raw_data) if isinstance(raw_data, str) else raw_data
        if not isinstance(data_list, list) or not data_list:
            return "Unknown"
        genre_names = [str(item["name"]) for item in data_list if isinstance(item, dict) and item.get("name")]
        return ", ".join(genre_names) if genre_names else "Unknown"
    except (ValueError, SyntaxError, TypeError, KeyError) as exc:
        logger.warning("Failed to parse genre payload: %s", exc)
        return "Unknown"


def compute_content_recommendations(
    selected_movie: str,
    movies_df: pd.DataFrame,
    cosine_sim: Any,
    indices: pd.Series,
    top_k: int = DEFAULT_TOP_K,
) -> pd.DataFrame:
    """Return top-k content-similar movies for a selected title.

    Args:
        selected_movie: Target movie title present in `indices`.
        movies_df: Catalog DataFrame aligned with `cosine_sim`.
        cosine_sim: Square similarity matrix.
        indices: Mapping from movie title to positional row index.
        top_k: Number of similar movies to return.

    Returns:
        DataFrame slice containing the top-k recommended movies.

    Raises:
        ValueError: If `selected_movie` is unknown or `top_k <= 0`.
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if selected_movie not in indices:
        raise ValueError(f"Movie title not found in index: {selected_movie}")

    raw_idx = indices[selected_movie]
    idx = int(raw_idx.iloc[0]) if isinstance(raw_idx, pd.Series) else int(raw_idx)

    sim_scores = sorted(enumerate(cosine_sim[idx]), key=lambda item: float(item[1]), reverse=True)
    filtered_indices = [pos for pos, _ in sim_scores if pos != idx][:top_k]
    return movies_df.iloc[filtered_indices].copy()


def safe_translate_overview(
    overview: Any,
    target_lang: str = "id",
    timeout_seconds: float = DEFAULT_TRANSLATION_TIMEOUT_SECONDS,
    translator: Any = None,
) -> str:
    """Translate movie synopsis with timeout protection and offline fallback.

    Args:
        overview: Raw synopsis text.
        target_lang: Target ISO language code.
        timeout_seconds: Maximum time to wait for translation service.
        translator: Optional pre-configured translator instance (for testing/DI).

    Returns:
        Translated synopsis text, or original English text when offline/failing.
    """
    text = str(overview or "").strip()
    if not text:
        return "Sinopsis tidak tersedia."

    active_translator = translator
    if active_translator is None:
        if GoogleTranslator is None:
            return text
        active_translator = GoogleTranslator(source="auto", target=target_lang)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(active_translator.translate, text)
            translated = future.result(timeout=timeout_seconds)
        return str(translated) if translated else text
    except (
        FuturesTimeoutError,
        TranslatorBaseError,
        OSError,
        RuntimeError,
        ValueError,
        TimeoutError,
        LookupError,
        TypeError,
    ) as exc:
        logger.warning("Translation unavailable; returning original overview: %s", exc)
        return text


def main() -> None:
    """Render the Streamlit Movie Recommendation Engine dashboard."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    if st is None:
        logger.error("Streamlit is not installed. Install optional UI dependencies to run app.py.")
        return

    st.title("Movie Recommendation Engine")
    st.write("Bingung mau nonton apa? Pilih film favorit lo di bawah:")

    try:
        movies_small, cosine_sim, indices = load_data()
    except FileNotFoundError as exc:
        logger.error("Failed to load model artifacts: %s", exc)
        st.error("Model artifacts tidak ditemukan. Jalankan pipeline training terlebih dahulu.")
        return

    movie_list = indices.index.tolist()
    selected_movie = st.selectbox("Pilih Film Favorit:", movie_list)

    if st.button("Cari Rekomendasi"):
        try:
            recommendations = compute_content_recommendations(
                selected_movie=str(selected_movie),
                movies_df=movies_small,
                cosine_sim=cosine_sim,
                indices=indices,
                top_k=DEFAULT_TOP_K,
            )
            st.success(f"Karena lu suka **{selected_movie}**, ini rekomendasi buat lu:")

            translator = GoogleTranslator(source="auto", target="id") if GoogleTranslator is not None else None
            progress_text = "Sedang menerjemahkan sinopsis... Sabar ya!"
            progress_bar = st.progress(0, text=progress_text)
            total_items = max(1, len(recommendations))

            for item_idx, (_, row) in enumerate(recommendations.iterrows()):
                progress_bar.progress((item_idx + 1) / total_items, text=progress_text)
                nice_genre = clean_genre_format(row.get("genres"))
                overview_indo = safe_translate_overview(
                    row.get("overview", ""),
                    timeout_seconds=DEFAULT_TRANSLATION_TIMEOUT_SECONDS,
                    translator=translator,
                )

                with st.expander(f"{row.get('original_title', 'Unknown')}"):
                    st.caption(f"Genre: {nice_genre}")
                    st.write("**Sinopsis:**")
                    st.write(overview_indo)
                    st.markdown("---")
                    st.write(f"Rating Asli: {row.get('vote_average', 'N/A')}")

            progress_bar.empty()
        except ValueError as exc:
            logger.warning("Invalid recommendation request: %s", exc)
            st.warning(str(exc))
        except (OSError, RuntimeError, KeyError, IndexError, TypeError) as exc:
            logger.error("Failed to render recommendations: %s", exc)
            st.error("Terjadi kendala saat memproses rekomendasi. Silakan coba kembali.")


if __name__ == "__main__":
    main()
