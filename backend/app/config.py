"""Runtime configuration for the RoomVision FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORAGE_DIR = PROJECT_ROOT / "storage"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value


def _env_origins(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    values = tuple(part.strip() for part in raw.split(",") if part.strip())
    return values or default


@dataclass(frozen=True)
class Settings:
    """Backend settings; all paths are local filesystem paths."""

    storage_dir: Path = field(default_factory=lambda: Path(os.environ.get("STORAGE_DIR", DEFAULT_STORAGE_DIR)))
    max_video_size_mb: float = field(default_factory=lambda: _env_float("MAX_VIDEO_SIZE_MB", 500.0))
    frame_interval_s: float = field(default_factory=lambda: _env_float("FRAME_INTERVAL_S", 1.0))
    max_frame_width: int = field(default_factory=lambda: _env_int("MAX_FRAME_WIDTH", 1280))
    max_keyframes: int = field(default_factory=lambda: _env_int("MAX_KEYFRAMES", 24))
    assumed_horizontal_fov_deg: float = field(
        default_factory=lambda: _env_float("ASSUMED_HORIZONTAL_FOV_DEG", 65.0)
    )
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _env_origins(
            "CORS_ORIGINS",
            (
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:4173",
                "http://127.0.0.1:4173",
            ),
        )
    )


def get_settings() -> Settings:
    return Settings()
