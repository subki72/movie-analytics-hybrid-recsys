# Movie Analytics and Hybrid Recommendation System

[![CI Pipeline](https://img.shields.io/badge/CI-Ruff%20%7C%20Mypy%20%7C%20Pytest%20%7C%20Docker-blue)](#verification-and-testing)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Project Overview

This repository provides a production-hardened **Movie Analytics & Hybrid Recommendation Engine** combining exploratory financial/runtime analytics with a hybrid recommender built on pure **scikit-learn** (`TfidfVectorizer` cosine similarity + mean-centered `TruncatedSVD` collaborative filtering).

It supports dual execution workflows:

1. **Production CLI & FastAPI Service (`main.py`, `src/movie_recsys/`)**: 100% offline-capable REST API and CLI with deterministic embedded movie/ratings catalog, optional bounded CSV ingestion (`Data/`), TTL+LRU caching, sliding-window rate limiting, and non-root Docker deployment.
2. **Research Notebook & Optional Interactive UI (`Notebooks/MovieAnalytics.ipynb`, `app.py`)**: Exploratory data analysis notebook (TMDB metadata + MovieLens ratings) and lazy-loaded Streamlit dashboard with timeout-protected synopsis translation fallback.

## Key Features

### 1. Hybrid Recommendation Engine (`src/movie_recsys/recommender.py`)

- **Content-Based Filtering**: Vectorizes movie titles, parsed TMDB genres, and synopses using `TfidfVectorizer` (unigrams + bigrams) and computes cosine similarity across the catalog.
- **Collaborative Filtering (`TruncatedSVD`)**: Factorizes a mean-centered user-item rating matrix using `scikit-learn` `TruncatedSVD`, computing personalized user rating predictions and item latent-space similarity with reconstruction RMSE diagnostics.
- **Configurable Hybrid Blend**: Parameter `alpha` (`[0.0, 1.0]`, default `0.65`) controls the weighting between content similarity and SVD collaborative affinity, with automatic cold-start fallback when `user_id` is omitted or unseen.
- **Bounded Caching**: Ordered TTL + LRU response cache reduces repeated query latency.

### 2. Data Analytics & Feature Engineering (`src/movie_recsys/data.py`)

- Safely parses TMDB AST-formatted genre lists (`clean_genre_format`), extracts release years, and computes profitability (`revenue - budget`), runtime in hours (`duration_hours`), title length, language flags, and rating aggregates.
- Supports both the zero-network embedded catalog (`30` curated movies, `102` ratings) and bounded disk loading (`max_movies=2000`) from `Data/movies_metadata.csv` and `Data/ratings_small.csv`.

### 3. Production REST API (`src/movie_recsys/api.py`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Readiness probe returning catalog source, size, SVD components, and fit metrics |
| `GET` | `/movies` | Paginated movie catalog listing with substring search (`limit`, `offset`, `search`) |
| `POST` | `/recommend` | Hybrid top-k recommendations (`title`, optional `user_id`, `top_k`, `alpha`) |
| `POST` | `/analyze` | Filtered EDA metrics (`genre`, `min_vote_average`, `english_only`) |

Built-in resilience includes Pydantic v2 DTO validation, `CORSMiddleware`, per-IP sliding-window rate limiting (`429 Retry-After`), structured logging, and a global exception handler masking internal stack traces.

## Project Structure

```text
movie-analytics-hybrid-recsys/
├── src/movie_recsys/
│   ├── __init__.py          # Package exports and version
│   ├── config.py            # RecsysSettings, .env loader, structured logging
│   ├── catalog_data.py      # Embedded offline movie & user-ratings dataset
│   ├── data.py              # Feature engineering, bounded disk loader, EDA metrics
│   ├── recommender.py       # HybridRecommendationEngine (TF-IDF + TruncatedSVD)
│   └── api.py               # FastAPI service, DTOs, rate limiter, health & error boundary
├── main.py                  # CLI (--health, --demo, --title, --serve)
├── app.py                   # Optional lazy-loaded Streamlit UI with offline fallback
├── Notebooks/
│   └── MovieAnalytics.ipynb # Portable EDA & modeling research notebook
├── Data/                    # Raw TMDB metadata & MovieLens ratings CSVs (excluded from Docker)
├── Models/                  # Legacy pre-trained pickle artifacts (excluded from Docker)
├── tests/                   # Offline unit, API, CLI, and app helper tests (5 suites)
├── docs/
│   ├── runbook.md           # Operational playbook & incident triage
│   └── adr/001-sklearn-hybrid-recsys.md
├── Dockerfile               # Multi-stage python:3.11-slim non-root container
├── docker-compose.yml       # Local container orchestration with healthcheck
├── Makefile                 # 1-command install, lint, typecheck, test, run, docker-build
├── pyproject.toml           # PEP 621 metadata, optional [ui] deps, Ruff/Mypy/Pytest config
└── requirements.txt         # Strictly pinned runtime & test dependencies
```

## Installation and Quickstart

### Prerequisites

- Python `3.11+` (or Docker Engine)

### Local Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### CLI & API Usage

```bash
# Readiness check and offline hybrid recommendation demo
python main.py --health
python main.py --demo

# Query recommendations for a specific movie and user profile
python main.py --title "Toy Story" --user-id 1 --top-k 5

# Start FastAPI server on http://127.0.0.1:8000
python main.py --serve
```

Using `Makefile` shortcuts:

```bash
make health
make demo
make run
```

### Docker Quickstart

```bash
docker build -t movie-recsys:latest .
docker run --rm -p 8000:8000 movie-recsys:latest
# Or via Docker Compose:
docker compose up --build
```

### Optional Streamlit UI

```bash
pip install -e ".[ui]"
streamlit run app.py
```

## Configuration

See [`.env.example`](.env.example) for all environment variables:

- `PREFER_DISK_DATA`: `false` (default fast embedded catalog) or `true` (bounded CSV load from `Data/`)
- `MAX_MOVIES`: Maximum rows loaded when reading disk CSVs (default `2000`)
- `HYBRID_ALPHA`: Content vs. collaborative blend weight in `[0.0, 1.0]` (default `0.65`)
- `SVD_COMPONENTS`: Number of `TruncatedSVD` latent dimensions (default `8`)
- `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS`: Sliding-window API rate limit (default `60` req / `60s`)

## Verification and Testing

All automated tests and CLI demos run **100% offline**:

```bash
python -m ruff check src tests main.py app.py
python -m ruff format --check src tests main.py app.py
python -m flake8 --max-line-length=120 src tests main.py app.py
python -m mypy --explicit-package-bases src main.py --ignore-missing-imports
python -m pytest tests/ -v --cov=src --cov-report=term-missing --cov-fail-under=75
```

## Documentation & Governance

- [Operational Runbook](docs/runbook.md)
- [ADR-001: Pure scikit-learn Hybrid Architecture](docs/adr/001-sklearn-hybrid-recsys.md)
- [Security Policy](SECURITY.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
- [MIT License](LICENSE)
