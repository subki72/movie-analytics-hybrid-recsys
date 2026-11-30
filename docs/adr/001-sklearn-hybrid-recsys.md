# ADR 001: Pure scikit-learn Hybrid Recommendation Engine and Bounded Offline Catalog

## Status
Accepted

## Context
The initial prototype relied on `scikit-surprise` (which requires a C++ build toolchain and frequently fails to compile on Python 3.11+ slim containers) and pre-serialized `.pkl` matrices (`Models/cosine_sim.pkl` ~64 MB) loaded eagerly at import time in `app.py`. Additionally, `Notebooks/MovieAnalytics.ipynb` hardcoded Google Colab paths and `app.py` only exposed content-based recommendations while calling Google Translate synchronously without timeouts.

## Decision
1. **Replace `scikit-surprise` runtime dependency with pure `scikit-learn`**: Implement `HybridRecommendationEngine` in `src/movie_recsys/recommender.py` combining `TfidfVectorizer` + `cosine_similarity` with mean-centered `TruncatedSVD` matrix factorization on user-item ratings.
2. **Embedded Offline Catalog + Bounded Disk Loader**: Provide a deterministic 30-movie curated catalog with 102 user ratings (`src/movie_recsys/catalog_data.py`) so CI, unit tests, CLI demos, and slim Docker containers run in `< 100 ms` with zero network or large binary dependencies, while `load_catalog(prefer_disk=True, max_movies=2000)` safely supports bounded local CSV ingestion when `Data/` is mounted.
3. **Preserve Optional UI Entry Point**: Keep `app.py` as a clean Streamlit entry point with lazy loading, explicit exception handling, and timeout-protected translation fallback, while isolating `streamlit` and `deep-translator` in `[project.optional-dependencies] ui` inside `pyproject.toml`.

## Consequences
- **Positive**: `requirements.txt` installs cleanly on `python:3.11-slim` without C/C++ compilers; Docker images build in seconds without copying 110 MB of CSV/pickle assets; 100% offline test determinism; true hybrid scoring blending content similarity and SVD collaborative filtering.
- **Trade-off**: Production API fits matrices in memory at startup (`~50 ms` for built-in catalog, `< 1 s` for bounded `2,000`-movie subset) instead of pre-loading static 64 MB pickle matrices.
