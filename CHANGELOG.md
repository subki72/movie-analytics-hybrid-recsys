# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-11-30

### Added
- Modular `src/movie_recsys/` package (`config.py`, `catalog_data.py`, `data.py`, `recommender.py`, `api.py`).
- Pure `scikit-learn` `HybridRecommendationEngine` blending TF-IDF cosine similarity with mean-centered `TruncatedSVD` collaborative filtering, holdout reconstruction RMSE diagnostics, and bounded TTL+LRU caching.
- FastAPI REST API (`GET /health`, `GET /movies`, `POST /recommend`, `POST /analyze`) with Pydantic v2 DTOs, `CORSMiddleware`, sliding-window rate limiter, and global exception handler.
- Offline CLI entrypoint `main.py` supporting `--health`, `--demo`, `--title`, `--use-disk`, and `--serve`.
- 5 offline unit and integration test suites (`tests/test_data.py`, `tests/test_recommender.py`, `tests/test_api.py`, `tests/test_cli.py`, `tests/test_app_helpers.py`).
- Multi-stage non-root `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `Makefile`, `pyproject.toml`, `.flake8`, `.pre-commit-config.yaml`.
- GitHub Actions CI & release pipelines, Dependabot configuration, MIT `LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`, `docs/runbook.md`, and ADR-001.

### Changed
- Pinned runtime dependencies in `requirements.txt` for Python 3.11+ slim Docker builds and moved optional Streamlit UI dependencies to `[project.optional-dependencies] ui` in `pyproject.toml`.
- Updated `README.md` with accurate directory topology, CLI/API quickstart, architecture overview, and testing instructions.

### Fixed
- Added `.gitignore` and `.env.example` excluding `.env`, keys, caches, and build artifacts.
- Hardened `Notebooks/MovieAnalytics.ipynb` with guarded `google.colab.drive` imports, portable `DATA_DIR` path resolution, and `TruncatedSVD` fallback when `scikit-surprise` is unavailable.
- Refactored `app.py` to remove eager module-level `.pkl` loading, eliminate bare `except:` blocks, add structured logging, and enforce translation timeouts with offline fallback.
