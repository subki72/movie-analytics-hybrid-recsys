# Operational Runbook — Movie Analytics & Hybrid Recommender

## 1. Service Architecture & Endpoints

- **Service**: `movie_recsys.api:app` (FastAPI + Uvicorn)
- **Port**: `8000` (configurable via `API_PORT`)
- **Health Probe**: `GET /health` -> returns `status: "ok"`, `catalog_source`, `catalog_size`, `svd_components`, `uptime_seconds`, and fit diagnostics.
- **Catalog Endpoint**: `GET /movies?limit=50&offset=0&search=...`
- **Inference Endpoint**: `POST /recommend` (`title`, optional `user_id`, `top_k`, `alpha`)
- **Analytics Endpoint**: `POST /analyze` (`genre`, `min_vote_average`, `english_only`)

## 2. Startup & Smoke Verification

```bash
# CLI health & offline end-to-end smoke check
python main.py --health
python main.py --demo

# Start API server locally
uvicorn movie_recsys.api:app --host 0.0.0.0 --port 8000 --app-dir src

# Docker container build & runtime check
docker build -t movie-recsys:local .
docker run --rm -p 8000:8000 movie-recsys:local
curl -fsS http://127.0.0.1:8000/health
```

## 3. Incident Playbooks

### High 429 Rate-Limit Responses
- **Symptom**: Clients receive HTTP `429` with `Retry-After` header.
- **Cause**: Burst traffic exceeded `RATE_LIMIT_REQUESTS` within `RATE_LIMIT_WINDOW_SECONDS`.
- **Mitigation**: Tune `RATE_LIMIT_REQUESTS` and `RATE_LIMIT_WINDOW_SECONDS` in `.env` / deployment secrets and verify client retry backoff.

### Slow Startup or Elevated Memory with Disk CSVs
- **Symptom**: Readiness probe latency increases when `PREFER_DISK_DATA=true`.
- **Cause**: Full CSV scan and larger `MAX_MOVIES` matrix allocation.
- **Mitigation**: Lower `MAX_MOVIES` (e.g. `1000` or `2000`) or set `PREFER_DISK_DATA=false` to serve the instant embedded catalog.

### Streamlit UI Translation Failures (`app.py`)
- **Symptom**: Warning logs `Translation unavailable; returning original overview`.
- **Cause**: External translation endpoint unreachable, rate-limited, or timed out (`TRANSLATION_TIMEOUT_SECONDS`).
- **Impact**: Degrades gracefully by returning original English movie synopsis without crashing the UI.

### Unhandled 500 Internal Server Error
- **Symptom**: Client receives `{"detail": "Internal server error"}`.
- **Action**: Inspect structured application logs (`LOG_LEVEL=INFO` or `DEBUG`) for `Unhandled error on ...` stack traces and verify input data integrity or configuration bounds.

## 4. Rollback Procedure

1. Identify the last healthy release tag (`git tag -l`).
2. Re-deploy the previous tagged container image (`movie-recsys:<previous-tag>`).
3. Verify `GET /health` returns HTTP `200` and `status == "ok"`.
