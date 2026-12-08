"""Re-export settings for `api.app.core.config` imports."""

from api.app.config import Settings, parse_allowed_origins, parse_rate_limit, settings

__all__ = ["Settings", "parse_allowed_origins", "parse_rate_limit", "settings"]

