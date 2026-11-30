"""Configuration loading and structured logging setup."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def _parse_bool(raw_value: str | None, default: bool) -> bool:
    """Parse boolean string flags from environment variables."""
    if raw_value is None:
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_int(raw_value: str | None, default: int, field_name: str) -> int:
    """Parse integer configuration values with descriptive error context."""
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return int(raw_value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {field_name}: {raw_value!r}") from exc


def _parse_float(raw_value: str | None, default: float, field_name: str) -> float:
    """Parse float configuration values with descriptive error context."""
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return float(raw_value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for {field_name}: {raw_value!r}") from exc


def _parse_origins(raw_value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    """Parse comma-separated CORS origins from environment variable."""
    if raw_value is None or not raw_value.strip():
        return default
    parsed = tuple(origin.strip() for origin in raw_value.split(",") if origin.strip())
    return parsed or default


@dataclass(frozen=True)
class RecsysSettings:
    """Validated runtime settings for the hybrid recommendation engine and API."""

    app_name: str = "movie-analytics-hybrid-recsys"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    data_dir: Path = Path("Data")
    prefer_disk_data: bool = False
    max_movies: int = 2000
    hybrid_alpha: float = 0.65
    svd_components: int = 8
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    cache_ttl_seconds: int = 300
    cache_max_size: int = 256
    translation_timeout_seconds: float = 5.0
    cors_origins: tuple[str, ...] = ("http://localhost:3000", "http://localhost:8501")

    def __post_init__(self) -> None:
        if not 0.0 <= self.hybrid_alpha <= 1.0:
            raise ValueError(f"hybrid_alpha must be between 0.0 and 1.0, got {self.hybrid_alpha}")
        if self.max_movies < 5:
            raise ValueError(f"max_movies must be >= 5, got {self.max_movies}")
        if self.svd_components < 1:
            raise ValueError(f"svd_components must be >= 1, got {self.svd_components}")
        if self.api_port < 1 or self.api_port > 65535:
            raise ValueError(f"api_port must be in 1..65535, got {self.api_port}")
        if self.rate_limit_requests < 1 or self.rate_limit_window_seconds < 1:
            raise ValueError("rate_limit_requests and rate_limit_window_seconds must be >= 1")
        if self.cache_ttl_seconds < 0 or self.cache_max_size < 1:
            raise ValueError("cache_ttl_seconds must be >= 0 and cache_max_size >= 1")
        if self.translation_timeout_seconds <= 0:
            raise ValueError("translation_timeout_seconds must be > 0")


def load_settings(env_file: Path | str | None = None) -> RecsysSettings:
    """Load and validate application configuration from environment variables.

    Args:
        env_file: Optional path to a `.env` file to load before reading `os.environ`.

    Returns:
        Validated `RecsysSettings` instance.
    """
    if env_file is not None:
        load_dotenv(dotenv_path=Path(env_file), override=False)
    else:
        load_dotenv(override=False)

    settings = RecsysSettings(
        app_name=os.getenv("APP_NAME", "movie-analytics-hybrid-recsys").strip() or "movie-analytics-hybrid-recsys",
        app_env=os.getenv("APP_ENV", "development").strip() or "development",
        log_level=(os.getenv("LOG_LEVEL", "INFO").strip() or "INFO").upper(),
        api_host=os.getenv("API_HOST", "0.0.0.0").strip() or "0.0.0.0",
        api_port=_parse_int(os.getenv("API_PORT"), 8000, "API_PORT"),
        data_dir=Path(os.getenv("DATA_DIR", "Data").strip() or "Data"),
        prefer_disk_data=_parse_bool(os.getenv("PREFER_DISK_DATA"), False),
        max_movies=_parse_int(os.getenv("MAX_MOVIES"), 2000, "MAX_MOVIES"),
        hybrid_alpha=_parse_float(os.getenv("HYBRID_ALPHA"), 0.65, "HYBRID_ALPHA"),
        svd_components=_parse_int(os.getenv("SVD_COMPONENTS"), 8, "SVD_COMPONENTS"),
        rate_limit_requests=_parse_int(os.getenv("RATE_LIMIT_REQUESTS"), 60, "RATE_LIMIT_REQUESTS"),
        rate_limit_window_seconds=_parse_int(os.getenv("RATE_LIMIT_WINDOW_SECONDS"), 60, "RATE_LIMIT_WINDOW_SECONDS"),
        cache_ttl_seconds=_parse_int(os.getenv("CACHE_TTL_SECONDS"), 300, "CACHE_TTL_SECONDS"),
        cache_max_size=_parse_int(os.getenv("CACHE_MAX_SIZE"), 256, "CACHE_MAX_SIZE"),
        translation_timeout_seconds=_parse_float(
            os.getenv("TRANSLATION_TIMEOUT_SECONDS"),
            5.0,
            "TRANSLATION_TIMEOUT_SECONDS",
        ),
        cors_origins=_parse_origins(os.getenv("CORS_ORIGINS"), ("http://localhost:3000", "http://localhost:8501")),
    )
    logger.info("Loaded RecsysSettings (env=%s, prefer_disk=%s)", settings.app_env, settings.prefer_disk_data)
    return settings


def configure_logging(level: str = "INFO") -> None:
    """Configure root structured logging format consistently across CLI and API."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        root_logger.setLevel(numeric_level)
