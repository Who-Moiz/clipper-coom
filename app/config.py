"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for ingestion, rendering, publishing, and API server."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DRY_RUN: bool = True
    PREFER_QSV: bool = True
    DELETE_AFTER_PUBLISH: bool = True
    PUBLISH_MIN_DELAY_MINUTES: int = 30
    PUBLISH_MAX_DELAY_MINUTES: int = 120

    GROQ_API_KEY: str = ""
    GROQ_WHISPER_MODEL: str = "whisper-large-v3-turbo"
    GROQ_FALLBACK_MODEL: str = "whisper-large-v3"
    GROQ_ENABLE_MODEL_SWITCH_ON_429: bool = True
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_MAX_FILE_BYTES: int = 20 * 1024 * 1024
    GROQ_CHUNK_SECONDS: float = 600.0
    GROQ_SELECTOR_MODEL: str = "llama-3.3-70b-versatile"
    GROQ_SELECTOR_FALLBACK_MODEL: str = "llama-3.1-8b-instant"
    YOUTUBE_SUBTITLE_LANGS: str = "en,-live_chat"

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_FALLBACK_MODELS: list[str] = Field(
        default_factory=lambda: ["gemini-2.5-flash-lite", "gemini-2.0-flash"]
    )
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"
    GEMINI_MAX_RETRIES: int = 4
    GEMINI_RETRY_DELAYS: tuple[float, ...] = (2.0, 5.0, 12.0, 25.0)
    GEMINI_WINDOW_PACE_SECONDS: float = 1.5

    # Zernio Social Publishing (Primary: TikTok + Instagram, Secondary: YouTube + Facebook)
    ZERNIO_API_KEY: str = ""
    ZERNIO_API_KEY_2: str = ""
    ZERNIO_API_URL: str = "https://zernio.com/api/v1"
    ZERNIO_TIKTOK_ID: str = ""
    ZERNIO_INSTAGRAM_ID: str = ""
    ZERNIO_YOUTUBE_ID: str = ""
    ZERNIO_FACEBOOK_ID: str = ""

    DATA_DIR: Path = Path("data")
    OUTPUT_DIR: Path = Path("output")
    TEMP_DIR: Path = Path("temp")
    SQLITE_DB_PATH: Path = Path("data/opus.db")

    MIN_CLIP_SECONDS: float = 35.0
    MAX_CLIP_SECONDS: float = 120.0
    TARGET_WIDTH: int = 1080
    TARGET_HEIGHT: int = 1920

    FFMPEG_BIN: str = "ffmpeg"
    FFPROBE_BIN: str = "ffprobe"
    YTDLP_BIN: str = "yt-dlp"

    @field_validator("GEMINI_FALLBACK_MODELS", mode="before")
    @classmethod
    def _coerce_gemini_fallback_models(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                import json

                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in stripped.split(",") if item.strip()]
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]

    def ensure_directories(self) -> None:
        """Create configured storage directories if they do not exist."""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.TEMP_DIR.mkdir(parents=True, exist_ok=True)
        self.SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
