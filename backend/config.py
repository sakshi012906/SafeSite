"""Configuration and logging setup for the SafeSite backend."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path


def _parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_extensions(value: str | None) -> tuple[str, ...]:
    raw = value or ".mp4,.avi,.mov"
    exts = []
    for item in raw.split(","):
        cleaned = item.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        exts.append(cleaned)
    return tuple(exts) if exts else (".mp4", ".avi", ".mov")


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str = "SafeSite Video Processing API"
    app_version: str = "1.0.0"
    upload_dir: Path = field(
        default_factory=lambda: Path(os.getenv("SAFESITE_UPLOAD_DIR", "temp_uploads"))
    )
    output_dir: Path = field(
        default_factory=lambda: Path(os.getenv("SAFESITE_OUTPUT_DIR", "outputs/backend"))
    )
    report_dir: Path = field(
        default_factory=lambda: Path(os.getenv("SAFESITE_REPORT_DIR", "outputs/reports"))
    )
    max_upload_size_mb: int = field(
        default_factory=lambda: int(os.getenv("SAFESITE_MAX_UPLOAD_SIZE_MB", "200"))
    )
    supported_extensions: tuple[str, ...] = field(
        default_factory=lambda: _parse_extensions(
            os.getenv("SAFESITE_SUPPORTED_EXTENSIONS")
        )
    )
    frame_sample_interval: int = field(
        default_factory=lambda: max(
            1, int(os.getenv("SAFESITE_FRAME_SAMPLE_INTERVAL", "5"))
        )
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("SAFESITE_LOG_LEVEL", "INFO").upper()
    )
    cleanup_uploads: bool = field(
        default_factory=lambda: _parse_bool(
            os.getenv("SAFESITE_CLEANUP_UPLOADS"), default=True
        )
    )

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    return Settings()


def configure_logging(level: str | None = None) -> None:
    """Configure application-wide logging."""
    resolved_level = (level or os.getenv("SAFESITE_LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=False,
    )
    logging.getLogger("safesite").setLevel(numeric_level)
