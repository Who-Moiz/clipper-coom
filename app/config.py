"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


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
    PUBLISH_MAX_PER_DAY: int = Field(default=14, ge=0)
    PUBLISH_MIN_DELAY_MINUTES: int = Field(default=90, ge=0)
    PUBLISH_MAX_DELAY_MINUTES: int = Field(default=140, ge=0)
    FORCE_PUBLISH_MIN_DELAY_MINUTES: int = Field(default=30, ge=0)
    FORCE_PUBLISH_MAX_DELAY_MINUTES: int = Field(default=120, ge=0)
    ADAPTIVE_CAP_ENABLED: bool = True
    ADAPTIVE_CAP_MIN_DAILY: int = Field(default=3, ge=1)
    ADAPTIVE_CAP_RECOVERY_CLEAN_DAYS: int = Field(default=2, ge=1)
    ADAPTIVE_CAP_RECOVERY_STEP: int = Field(default=3, ge=1)
    SMART_SCHEDULER_ENABLED: bool = True
    SMART_SCHEDULER_MIN_SAMPLES: int = Field(default=12, ge=0)
    SAFETY_GATE_ENABLED: bool = True
    REQUIRE_MANUAL_APPROVAL: bool = False
    TRANSFORMATIVE_BRANDING: bool = True
    PRIORITIZE_SHORT_CLIPS: bool = True
    SHORT_CLIP_MAX_SECONDS: int = Field(default=55, ge=1)

    LLM_PRIMARY_PROVIDER: Literal["groq", "gemini"] = "groq"

    GROQ_API_KEY: str = ""
    GROQ_WHISPER_MODEL: str = "whisper-large-v3-turbo"
    GROQ_FALLBACK_MODEL: str = "whisper-large-v3"
    GROQ_ENABLE_MODEL_SWITCH_ON_429: bool = True
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_MAX_FILE_BYTES: int = 20 * 1024 * 1024
    GROQ_CHUNK_SECONDS: float = 600.0
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    GROQ_MAX_INPUT_TOKENS: int = Field(default=5500, ge=500)
    GROQ_FALLBACK_MODELS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
    )
    YOUTUBE_SUBTITLE_LANGS: str = "en,-live_chat"

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_FALLBACK_MODELS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gemini-3.8-flash"]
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
    ADMIN_TOKEN: str = ""
    UPLOAD_MAX_BYTES: int = Field(default=512 * 1024 * 1024, ge=1024)

    MIN_CLIP_SECONDS: float = 35.0
    MAX_CLIP_SECONDS: float = 120.0
    TARGET_WIDTH: int = 1080
    TARGET_HEIGHT: int = 1920

    FFMPEG_BIN: str = "ffmpeg"
    FFPROBE_BIN: str = "ffprobe"
    YTDLP_BIN: str = "yt-dlp"

    @field_validator("LLM_PRIMARY_PROVIDER", mode="before")
    @classmethod
    def _normalize_primary_provider(cls, value: Any) -> str:
        if isinstance(value, str):
            return value.strip().lower()
        return str(value).strip().lower()

    @field_validator("GEMINI_FALLBACK_MODELS", "GROQ_FALLBACK_MODELS", mode="before")
    @classmethod
    def _coerce_model_list(cls, value: Any) -> list[str]:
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
