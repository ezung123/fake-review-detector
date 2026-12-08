import os
from pathlib import Path
from pydantic import BaseModel, Field


_BASE_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
_UNIT_SECONDS = {
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
}


def parse_allowed_origins(raw: str | None = None) -> list[str]:
    """Parse comma-separated ALLOWED_ORIGINS into a clean list."""
    val = raw if raw is not None else os.getenv("ALLOWED_ORIGINS", _DEFAULT_ORIGINS)
    origins = [item.strip() for item in val.split(",") if item.strip()]
    return origins or ["http://localhost:3000", "http://127.0.0.1:3000"]


def parse_rate_limit(raw: str | None = None) -> tuple[int, float]:
    """Parse RATE_LIMIT (e.g. '20/minute') into (max_requests, window_seconds)."""
    val = (raw if raw is not None else os.getenv("RATE_LIMIT", "20/minute")).strip().lower()
    if "/" not in val:
        return int(val), 60.0
    count_str, unit_str = val.split("/", 1)
    count = max(1, int(count_str.strip()))
    window = _UNIT_SECONDS.get(unit_str.strip(), 60.0)
    return count, window


def _resolve_model_dir() -> Path:
    env_dir = os.getenv("MODEL_DIR") or os.getenv("MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    return _BASE_DIR / "models"


class Settings(BaseModel):
    """Application configuration settings loaded from environment variables with safe defaults."""

    PROJECT_NAME: str = "Fake and AI-Generated Review Detector"
    VERSION: str = "1.0.0"

    # Classification decision thresholds (0.0 to 1.0)
    AUTHORSHIP_THRESHOLD: float = 0.5
    DECEPTION_THRESHOLD: float = 0.5

    # Text length validation constraints
    MIN_TEXT_LENGTH: int = 20
    MAX_TEXT_CHARS: int = Field(
        default_factory=lambda: int(os.getenv("MAX_TEXT_CHARS", "3000"))
    )
    MAX_TEXT_LENGTH: int = Field(
        default_factory=lambda: int(os.getenv("MAX_TEXT_CHARS", "3000"))
    )

    # Paths
    BASE_DIR: Path = _BASE_DIR
    MODEL_DIR: Path = Field(default_factory=_resolve_model_dir)
    MODELS_DIR: Path = Field(default_factory=_resolve_model_dir)

    # Allowed origins for CORS
    ALLOWED_ORIGINS: list[str] = Field(default_factory=parse_allowed_origins)
    CORS_ORIGINS: list[str] = Field(default_factory=parse_allowed_origins)

    # Rate limit & timeout
    RATE_LIMIT: str = Field(default_factory=lambda: os.getenv("RATE_LIMIT", "20/minute"))
    INFERENCE_TIMEOUT_SECONDS: float = Field(
        default_factory=lambda: float(os.getenv("INFERENCE_TIMEOUT_SECONDS", "60.0"))
    )


settings = Settings()
