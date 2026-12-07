"""Shared Pydantic v2 domain models across pipeline, renderer, publisher, and API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class TranscriptWord(BaseModel):
    """Word-level timestamp from speech transcription."""

    word: str
    start: float
    end: float


class TranscriptSegment(BaseModel):
    """Sentence or phrase-level transcript segment."""

    id: int
    start: float
    end: float
    text: str
    words: list[TranscriptWord] = Field(default_factory=list)


class TranscriptResult(BaseModel):
    """Full stitched transcript for an audio or video source."""

    language: str
    duration: float
    text: str
    segments: list[TranscriptSegment] = Field(default_factory=list)
    words: list[TranscriptWord] = Field(default_factory=list)
    is_fallback: bool = False
    warning: str | None = None


class ClipCandidate(BaseModel):
    """AI-selected viral short clip candidate with metadata."""

    clip_id: str
    title: str
    hook: str
    start: float
    end: float
    duration: float
    viral_score: float
    reason: str
    creator: str | None = None
    game: str | None = None
    tags: list[str] = Field(default_factory=list)


class FramingBox(BaseModel):
    """Pixel bounding box in the source frame."""

    x: int
    y: int
    width: int
    height: int


class FramingDecision(BaseModel):
    """Framing layout decision for a temporal span of a clip."""

    start: float
    end: float
    mode: Literal["split_screen", "full_screen"]
    face_box: FramingBox | None = None
    confidence: float = 0.0


class RenderResult(BaseModel):
    """Result metadata of a rendered 9:16 vertical clip."""

    clip_id: str
    output_path: str
    ass_path: str | None = None
    width: int
    height: int
    duration: float
    encoder_used: str
    framing_mode: str
    preview_frames: list[str] = Field(default_factory=list)


class PublishItem(BaseModel):
    """Persistent social publishing queue record."""

    job_id: str
    clip_id: str
    pipeline_job_id: str | None = None
    source_key: str | None = None
    clip_start: float | None = None
    clip_end: float | None = None
    viral_score: float = 0.0
    duration: float | None = None
    video_path: str
    title: str = ""
    description: str = ""
    caption: str
    creator: str | None = None
    game: str | None = None
    tags: list[str] = Field(default_factory=list)
    platforms: list[str] = Field(default_factory=list)
    status: str = "pending"
    safety_status: str = "safe"
    safety_flags: list[str] = Field(default_factory=list)
    attempts: int = 0
    max_attempts: int = 3
    last_error: str | None = None
    external_post_id: str | None = None
    dry_run: bool = True
    next_retry_at: str | None = None
    next_attempt_at: str | None = None
    published_at: str | None = None
    created_at: str = ""
    updated_at: str = ""
    platform_results: dict[str, dict[str, Any]] = Field(default_factory=dict)
    response_data: dict[str, Any] | None = None


def _coerce_optional_int_auto(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in {"", "auto", "none", "null"}:
            return None
    return value


class PipelineRequest(BaseModel):
    """Request payload for submitting a new clipping pipeline job."""

    source: str
    max_clips: int | None = Field(default=None, ge=1, le=100)
    dry_run: bool | None = None
    prefer_qsv: bool | None = None
    platforms: list[str] = Field(default_factory=list)

    @field_validator("max_clips", mode="before")
    @classmethod
    def _coerce_auto_max_clips(cls, value: Any) -> Any:
        return _coerce_optional_int_auto(value)


class PipelineJobStatus(BaseModel):
    """Live state of an end-to-end clipping pipeline job."""

    job_id: str
    source: str
    stage: str
    status: str
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    resolved_max_clips: int | None = None
    transcript: TranscriptResult | None = None
    candidates: list[ClipCandidate] = Field(default_factory=list)
    rendered_clips: list[RenderResult] = Field(default_factory=list)
    publish_jobs: list[PublishItem] = Field(default_factory=list)
    logs: list[str] = Field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    dry_run: bool = True
    prefer_qsv: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
    work_dir: str | None = None
    source_cleaned_up: bool = False


class PublisherState(BaseModel):
    """Persistent drip-scheduler pause, daily cap, and schedule state."""

    publish_paused: bool = False
    pause_reason: str | None = None
    paused_platform: str | None = None
    paused_at: str | None = None
    next_scheduled_at: str | None = None
    next_scheduled_clip_id: str | None = None
    published_today: int = 0
    publish_max_per_day: int = 14
    effective_daily_cap: int = 14
    throttled_by_platform: str | None = None
    throttle_reason: str | None = None
    pause_kind: str | None = None
    clean_days_at_cap: int = 0
    last_cap_eval_date: str | None = None
    daily_cap_reached: bool = False
    daily_cap_bonus_today: int = 0
    updated_at: str = ""


class SourceQueueItem(BaseModel):
    """Persistent FIFO video link queue item for sequential pipeline runs."""

    id: str
    url: str
    position: int
    status: str = "queued"
    job_id: str | None = None
    max_clips: int | None = None
    dry_run: bool | None = None
    prefer_qsv: bool | None = None
    platforms: list[str] = Field(default_factory=list)
    error: str | None = None
    created_at: str = ""
    updated_at: str = ""


class SourceQueueSubmitRequest(BaseModel):
    """Request payload for queuing one or multiple video links sequentially."""

    urls: list[str]
    max_clips: int | None = Field(default=None, ge=1, le=100)
    dry_run: bool | None = None
    prefer_qsv: bool | None = None
    platforms: list[str] = Field(default_factory=list)

    @field_validator("urls", mode="before")
    @classmethod
    def _normalize_urls(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            lines = value.splitlines()
        elif isinstance(value, list):
            lines = []
            for entry in value:
                lines.extend(str(entry).splitlines())
        else:
            raise ValueError("urls must be a list of strings or newline-separated string")
        cleaned = [line.strip() for line in lines if line and line.strip()]
        if not cleaned:
            raise ValueError("At least one video URL or local path is required")
        return cleaned

    @field_validator("max_clips", mode="before")
    @classmethod
    def _coerce_auto_max_clips(cls, value: Any) -> Any:
        return _coerce_optional_int_auto(value)
