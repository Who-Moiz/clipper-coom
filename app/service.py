"""End-to-end clipping pipeline orchestration service."""

from __future__ import annotations

import inspect
import logging
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from app.config import Settings
from app.models import (
    ClipCandidate,
    PipelineJobStatus,
    PipelineRequest,
    PublisherState,
    PublishItem,
    RenderResult,
    SourceQueueItem,
    SourceQueueSubmitRequest,
    TranscriptResult,
)
from app.pipeline import (
    align_clip_with_groq,
    canonical_source_key,
    compute_auto_max_clips,
    download_clip_section,
    ingest_audio,
    select_viral_clips,
    transcribe_audio,
)
from app.publisher import (
    DEFAULT_PUBLISH_PLATFORMS,
    PRIMARY_ZERNIO_PLATFORMS,
    SECONDARY_ZERNIO_PLATFORMS,
    MultiPlatformPublisher,
    PublishQueue,
    assess_clip_safety,
    classify_publish_halt_error,
    clips_overlap,
    compute_optimal_posting_hours,
    compute_tomorrow_first_optimal_slot,
    confirm_publishing_queue,
    process_queue_batch,
)
from app.publisher.optimizer import parse_timestamp_utc
from app.render import (
    analyze_framing,
    generate_ass_subtitles,
    make_windows_safe_name,
    render_vertical_clip,
    words_from_segments,
)

logger = logging.getLogger(__name__)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PublishForceError(RuntimeError):
    """Raised when a manual force-publish request cannot run (paused or empty queue)."""

    def __init__(self, message: str, *, status_code: int = 409) -> None:
        super().__init__(message)
        self.status_code = status_code


def _dominant_framing_mode(decisions: list[Any]) -> str:
    split_dur = sum(max(0.0, d.end - d.start) for d in decisions if d.mode == "split_screen")
    full_dur = sum(max(0.0, d.end - d.start) for d in decisions if d.mode == "full_screen")
    return "split_screen" if split_dur >= full_dur and split_dur > 0 else "full_screen"


def _build_clip_caption(candidate: ClipCandidate) -> str:
    title = candidate.title.strip()
    hook = candidate.hook.strip()
    if hook and hook.lower() != title.lower():
        return f"{title} — {hook}"
    return title or "Viral Clip"


def _build_clip_description(candidate: ClipCandidate) -> str:
    title = candidate.title.strip()
    hook = candidate.hook.strip()
    reason = candidate.reason.strip()
    if hook and hook.lower() != title.lower():
        if reason and reason.lower() not in {hook.lower(), title.lower()}:
            return f"{hook}\n\n{reason}"
        return hook
    if reason and reason.lower() != title.lower():
        return reason
    return title or "Viral Clip"


def _extract_clip_transcript_text(
    transcript: TranscriptResult | None,
    start: float,
    end: float,
) -> str:
    """Extract spoken transcript words/segments overlapping [start, end] for safety screening."""
    if transcript is None:
        return ""
    lo = float(start) - 0.5
    hi = float(end) + 0.5
    if transcript.words:
        tokens = [
            w.word.strip()
            for w in transcript.words
            if float(w.end) >= lo and float(w.start) <= hi and w.word.strip()
        ]
        if tokens:
            return " ".join(tokens)
    seg_texts = [
        seg.text.strip()
        for seg in transcript.segments
        if float(seg.end) >= lo and float(seg.start) <= hi and seg.text.strip()
    ]
    return " ".join(seg_texts)


def _safe_metric_int(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError):
        return 0


def _compute_engagement_rate(
    *,
    views: int,
    impressions: int,
    likes: int,
    comments: int,
    shares: int,
) -> float:
    denom = views if views > 0 else impressions
    if denom <= 0:
        return 0.0
    return round(((likes + comments + shares) / float(denom)) * 100.0, 2)


def _extract_metrics_dict(entry: dict[str, Any]) -> dict[str, int]:
    nested = entry.get("analytics") if isinstance(entry.get("analytics"), dict) else (
        entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
    )
    views = _safe_metric_int(nested.get("views") if "views" in nested else entry.get("views"))
    impressions = _safe_metric_int(
        nested.get("impressions") if "impressions" in nested else entry.get("impressions")
    )
    likes = _safe_metric_int(nested.get("likes") if "likes" in nested else entry.get("likes"))
    comments = _safe_metric_int(nested.get("comments") if "comments" in nested else entry.get("comments"))
    shares = _safe_metric_int(nested.get("shares") if "shares" in nested else entry.get("shares"))
    return {
        "views": views,
        "impressions": impressions,
        "likes": likes,
        "comments": comments,
        "shares": shares,
    }


def _normalize_post_url_aliases(url: str | None) -> list[str]:
    """Return canonical URL and platform media-ID lookup aliases for cross-endpoint matching."""
    cleaned = str(url or "").strip()
    if not cleaned:
        return []
    aliases: list[str] = [cleaned.lower()]
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return aliases

    host = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    query = parse_qs(parsed.query)
    if parsed.scheme and host and path and path != "/watch":
        base_url = f"{parsed.scheme.lower()}://{host}{path}"
        if base_url not in aliases:
            aliases.append(base_url)

    if "facebook.com" in host or "fb.watch" in host:
        for vid in query.get("v", []):
            if vid.strip().isdigit():
                aliases.append(f"fb_vid:{vid.strip()}")
        fb_match = re.search(r"/(?:reel|videos)/(\d+)", path)
        if fb_match:
            aliases.append(f"fb_vid:{fb_match.group(1)}")
    elif "youtube.com" in host or "youtu.be" in host:
        yt_id = ""
        if "youtu.be" in host:
            yt_id = path.lstrip("/").split("/", 1)[0]
        elif query.get("v"):
            yt_id = query["v"][0].strip()
        else:
            yt_match = re.search(r"/(?:shorts|live|embed)/([A-Za-z0-9_-]{6,})", path)
            if yt_match:
                yt_id = yt_match.group(1)
        if yt_id:
            aliases.append(f"yt_vid:{yt_id}")
    elif "tiktok.com" in host:
        tt_match = re.search(r"/video/(\d+)", path)
        if tt_match:
            aliases.append(f"tt_vid:{tt_match.group(1)}")
    elif "instagram.com" in host:
        ig_match = re.search(r"/(?:reel|p|tv)/([A-Za-z0-9_-]+)", path)
        if ig_match:
            aliases.append(f"ig_code:{ig_match.group(1)}")

    deduped: list[str] = []
    seen: set[str] = set()
    for alias in aliases:
        if alias and alias not in seen:
            seen.add(alias)
            deduped.append(alias)
    return deduped


def _extract_title_and_raw_content(post: dict[str, Any]) -> tuple[str, str]:
    raw_title = str(post.get("title") or "").strip()
    raw_content = str(post.get("content") or "").strip()
    if raw_title:
        return raw_title[:100], raw_title
    if raw_content:
        for line in raw_content.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped[:100], raw_content
    return "", raw_content


def _normalize_analytics_title(text: str | None) -> str:
    collapsed = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    if not collapsed:
        return ""
    return re.sub(r"(?:\s+#[a-z0-9_]+)+\s*$", "", collapsed).strip()


def _title_prefix_matches(shorter_norm: str, longer_norm: str) -> bool:
    if len(shorter_norm) < 12 or not longer_norm.startswith(shorter_norm):
        return False
    if len(longer_norm) == len(shorter_norm):
        return True
    return longer_norm[len(shorter_norm)] in (" ", "-", ":", "|", ".", ",", "!", "?", "#")


def _timestamps_within_window(ts_a: str | None, ts_b: str | None, *, max_hours: float = 48.0) -> bool:
    dt_a = parse_timestamp_utc(ts_a)
    dt_b = parse_timestamp_utc(ts_b)
    if dt_a is None or dt_b is None:
        return True
    return abs((dt_a - dt_b).total_seconds()) <= max_hours * 3600.0


def _extract_zernio_analytics_rows(
    analytics_payload: dict[str, Any],
    dashboard_payload: dict[str, Any],
    allowed_platforms: tuple[str, ...],
) -> list[dict[str, Any]]:
    raw_lists = [
        analytics_payload.get("posts"),
        analytics_payload.get("items"),
        dashboard_payload.get("topPosts"),
        dashboard_payload.get("recentPosts"),
        dashboard_payload.get("posts"),
    ]
    extracted: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    allowed_set = set(allowed_platforms)

    def _register_if_new(plat: str, aliases: list[str]) -> bool:
        clean_aliases = [a for a in aliases if a]
        if not clean_aliases:
            clean_aliases = [""]
        if any((plat, alias) in seen_keys for alias in clean_aliases):
            return False
        for alias in clean_aliases:
            seen_keys.add((plat, alias))
        return True

    for candidate_list in raw_lists:
        if not isinstance(candidate_list, list):
            continue
        for post in candidate_list:
            if not isinstance(post, dict):
                continue
            analytics_id = str(post.get("_id") or post.get("id") or post.get("postId") or "").strip()
            late_post_id = str(post.get("latePostId") or post.get("originalPostId") or "").strip()
            parent_id = late_post_id or analytics_id
            parent_title, raw_content = _extract_title_and_raw_content(post)
            published_at = str(post.get("publishedAt") or post.get("createdAt") or "").strip() or None

            sub_platforms = post.get("platforms")
            if isinstance(sub_platforms, list) and sub_platforms:
                for p_entry in sub_platforms:
                    if not isinstance(p_entry, dict):
                        continue
                    plat = str(p_entry.get("platform") or "").strip().lower()
                    if plat not in allowed_set:
                        continue
                    plat_post_id = str(
                        p_entry.get("platformPostId") or p_entry.get("id") or p_entry.get("_id") or ""
                    ).strip()
                    plat_url = str(p_entry.get("platformPostUrl") or post.get("platformPostUrl") or "").strip() or None
                    aliases = [
                        plat_post_id,
                        analytics_id,
                        parent_id,
                        *_normalize_post_url_aliases(plat_url),
                    ]
                    if not _register_if_new(plat, aliases):
                        continue
                    metrics = _extract_metrics_dict(p_entry)
                    if sum(metrics.values()) == 0 and (
                        isinstance(post.get("analytics"), dict) or isinstance(post.get("metrics"), dict)
                    ):
                        metrics = _extract_metrics_dict(post)
                    extracted.append(
                        {
                            "platform": plat,
                            "post_id": parent_id,
                            "late_post_id": late_post_id,
                            "analytics_id": analytics_id,
                            "platform_post_id": plat_post_id,
                            "platform_post_url": plat_url,
                            "title": parent_title,
                            "_raw_content": raw_content,
                            "published_at": str(p_entry.get("publishedAt") or published_at or "").strip() or None,
                            **metrics,
                        }
                    )
            else:
                plat = str(post.get("platform") or "").strip().lower()
                if plat not in allowed_set:
                    continue
                plat_post_id = str(post.get("platformPostId") or "").strip()
                plat_url = str(post.get("platformPostUrl") or "").strip() or None
                aliases = [
                    plat_post_id,
                    analytics_id,
                    parent_id,
                    *_normalize_post_url_aliases(plat_url),
                ]
                if not _register_if_new(plat, aliases):
                    continue
                extracted.append(
                    {
                        "platform": plat,
                        "post_id": parent_id,
                        "late_post_id": late_post_id,
                        "analytics_id": analytics_id,
                        "platform_post_id": plat_post_id,
                        "platform_post_url": plat_url,
                        "title": parent_title,
                        "_raw_content": raw_content,
                        "published_at": published_at,
                        **_extract_metrics_dict(post),
                    }
                )
    return extracted


class PipelineService:
    """Thread-safe orchestrator tying ingest, transcription, AI selection, render, and PublishQueue."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self.queue = PublishQueue(
            self.settings.SQLITE_DB_PATH,
            prioritize_short_clips=self.settings.PRIORITIZE_SHORT_CLIPS,
            short_clip_max_seconds=self.settings.SHORT_CLIP_MAX_SECONDS,
        )
        self._lock = threading.RLock()
        self._publish_lock = threading.Lock()
        self._analytics_lock = threading.Lock()
        self._analytics_cache: dict[int, tuple[float, dict[str, Any]]] = {}
        self._health_lock = threading.Lock()
        self._health_cache: tuple[float, dict[str, Any]] | None = None
        self._jobs: dict[str, PipelineJobStatus] = {}
        self._job_platforms: dict[str, list[str]] = {}
        self._job_max_clips: dict[str, int | None] = {}
        self._worker_stop_event = threading.Event()
        self._source_wake_event = threading.Event()
        self._scheduler_wake_event = threading.Event()
        self._source_worker_thread: threading.Thread | None = None
        self._scheduler_thread: threading.Thread | None = None
        self._jobs_dir = self.settings.DATA_DIR / "jobs"
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        self._load_persisted_jobs()
        self._backfill_queue_clip_metrics()

    def _backfill_queue_clip_metrics(self) -> None:
        """Populate viral_score and duration onto pre-existing queue rows from persisted job metadata."""
        metrics: dict[str, tuple[float, float | None]] = {}
        for job in self.list_jobs():
            candidates_by_id = {c.clip_id: c for c in job.candidates}
            renders_by_id = {r.clip_id: r for r in job.rendered_clips}
            for clip_id, cand in candidates_by_id.items():
                render_res = renders_by_id.get(clip_id)
                dur_val = float(render_res.duration) if render_res is not None else float(cand.duration)
                metrics[clip_id] = (float(cand.viral_score), dur_val)
            for clip_id, render_res in renders_by_id.items():
                if clip_id not in metrics:
                    metrics[clip_id] = (0.0, float(render_res.duration))
        if metrics:
            self.queue.backfill_clip_metrics(metrics)

    def _job_file(self, job_id: str) -> Path:
        return self._jobs_dir / f"{job_id}.json"

    def _load_persisted_jobs(self) -> None:
        if not self._jobs_dir.is_dir():
            return
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        for path in sorted(self._jobs_dir.glob("job_*.json")):
            try:
                job = PipelineJobStatus.model_validate_json(path.read_text(encoding="utf-8"))
                if job.status in {"running", "queued"}:
                    job = job.model_copy(
                        update={
                            "status": "failed",
                            "error": "Interrupted by server restart",
                            "logs": [*job.logs, f"[{ts}] Interrupted by server restart"],
                            "updated_at": _utc_iso(),
                        }
                    )
                    self._save_job(job)
                    logger.warning("Marked interrupted pipeline job %s as failed on startup.", job.job_id)
                else:
                    self._jobs[job.job_id] = job
            except Exception as exc:
                logger.warning("Failed to load persisted job %s: %s", path.name, exc)

    def _save_job(self, job: PipelineJobStatus) -> None:
        with self._lock:
            self._jobs[job.job_id] = job
            self._jobs_dir.mkdir(parents=True, exist_ok=True)
            target = self._job_file(job.job_id)
            tmp_path = target.with_name(f".{target.stem}.{uuid4().hex[:8]}.tmp")
            try:
                tmp_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
                for attempt in range(5):
                    try:
                        tmp_path.replace(target)
                        break
                    except PermissionError:
                        if attempt >= 4:
                            raise
                        time.sleep(0.015 * (attempt + 1))
            finally:
                try:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _append_log(self, job_id: str, message: str, *, stage: str | None = None, status: str | None = None) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        with self._lock:
            job = self._jobs[job_id]
            updates: dict[str, Any] = {
                "logs": [*job.logs, f"[{timestamp}] {message}"],
                "updated_at": _utc_iso(),
            }
            if stage is not None:
                updates["stage"] = stage
            if status is not None:
                updates["status"] = status
            updated = job.model_copy(update=updates)
            self._save_job(updated)

    def _append_warning(self, job_id: str, warning: str) -> None:
        cleaned = warning.strip()
        if not cleaned:
            return
        with self._lock:
            job = self._jobs[job_id]
            if cleaned not in job.warnings:
                updated = job.model_copy(
                    update={
                        "warnings": [*job.warnings, cleaned],
                        "updated_at": _utc_iso(),
                    }
                )
                self._save_job(updated)
        self._append_log(job_id, f"WARNING: {cleaned}")

    def _update_job(self, job_id: str, **updates: Any) -> PipelineJobStatus:
        with self._lock:
            job = self._jobs[job_id]
            updates.setdefault("updated_at", _utc_iso())
            updated = job.model_copy(update=updates)
            self._save_job(updated)
            return updated

    def create_job(self, request: PipelineRequest) -> PipelineJobStatus:
        """Validate request and register a queued pipeline job."""
        cleaned_source = request.source.strip()
        if not cleaned_source:
            raise ValueError("Source URL or file path must not be empty.")

        effective_dry_run = self.settings.DRY_RUN if request.dry_run is None else request.dry_run
        effective_prefer_qsv = self.settings.PREFER_QSV if request.prefer_qsv is None else request.prefer_qsv
        now = _utc_iso()
        job_id = f"job_{uuid4().hex[:10]}"
        mode_note = "auto" if request.max_clips is None else f"max_clips={request.max_clips}"

        job = PipelineJobStatus(
            job_id=job_id,
            source=cleaned_source,
            stage="ingest",
            status="queued",
            resolved_max_clips=request.max_clips,
            created_at=now,
            updated_at=now,
            dry_run=effective_dry_run,
            prefer_qsv=effective_prefer_qsv,
            logs=[
                f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] "
                f"Queued pipeline job ({mode_note}) for '{cleaned_source}'"
            ],
        )
        with self._lock:
            self._job_platforms[job_id] = list(request.platforms)
            self._job_max_clips[job_id] = request.max_clips
            self._save_job(job)
        return job

    def get_job(self, job_id: str) -> PipelineJobStatus | None:
        """Return a pipeline job by ID."""
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[PipelineJobStatus]:
        """Return all known pipeline jobs sorted newest-first."""
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def has_overlapping_clip(
        self,
        source_key: str,
        start: float,
        end: float,
        min_overlap_ratio: float = 0.5,
        *,
        dry_run: bool = False,
        exclude_job_id: str | None = None,
    ) -> bool:
        """Return True if a rendered, queued, or published clip already covers [start, end] for source_key."""
        normalized_key = str(source_key or "").strip()
        if not normalized_key:
            return False

        exclude_dry_run = not dry_run
        if self.queue.has_overlapping_clip(
            normalized_key,
            start,
            end,
            min_overlap_ratio=min_overlap_ratio,
            exclude_dry_run=exclude_dry_run,
        ):
            return True

        for prev_job in self.list_jobs():
            if exclude_job_id is not None and prev_job.job_id == exclude_job_id:
                continue
            if exclude_dry_run and prev_job.dry_run:
                continue
            if canonical_source_key(prev_job.source) != normalized_key:
                continue
            rendered_ids = {render_res.clip_id for render_res in prev_job.rendered_clips}
            if not rendered_ids:
                continue
            for prev_cand in prev_job.candidates:
                if prev_cand.clip_id not in rendered_ids:
                    continue
                if clips_overlap(
                    start,
                    end,
                    prev_cand.start,
                    prev_cand.end,
                    min_overlap_ratio=min_overlap_ratio,
                ):
                    return True
        return False

    def run_job(self, job_id: str) -> PipelineJobStatus:
        """Execute all five pipeline stages synchronously (intended for background execution)."""
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")

        with self._lock:
            max_clips = self._job_max_clips.get(job_id)
            platforms = list(self._job_platforms.get(job_id, []))

        job_settings = self.settings.model_copy(
            update={
                "DRY_RUN": job.dry_run,
                "PREFER_QSV": job.prefer_qsv,
            }
        )
        job_settings.ensure_directories()
        work_dir = job_settings.TEMP_DIR / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        self._update_job(job_id, work_dir=str(work_dir))

        try:
            # 1. Audio or YouTube Subtitle Ingest
            self._append_log(
                job_id,
                "Starting ingest (checking YouTube subtitles first, else audio extract)...",
                stage="ingest",
                status="running",
            )
            ingest_res = ingest_audio(job.source, work_dir, settings=job_settings)
            self._update_job(job_id, metadata=ingest_res.metadata)
            self._append_log(
                job_id,
                f"Ingest complete via {ingest_res.transcript_source} ({ingest_res.duration:.2f}s) "
                f"creator={ingest_res.creator or '-'} game={ingest_res.game or '-'}",
            )
            if ingest_res.subtitle_fallback_reason:
                self._append_warning(
                    job_id,
                    f"YouTube subtitle ingest failed ({ingest_res.subtitle_fallback_reason}); "
                    "fell back to full-VOD audio download.",
                )

            # 2. Pass 1 Transcription (skip full-VOD audio + Groq when YouTube subtitles are present)
            used_youtube_subtitles = (
                ingest_res.transcript_source == "youtube_subtitles" and ingest_res.transcript is not None
            )
            if used_youtube_subtitles:
                transcript = ingest_res.transcript
                assert transcript is not None
                self._update_job(job_id, transcript=transcript)
                self._append_log(
                    job_id,
                    f"Pass 1: Parsed YouTube subtitles ({len(transcript.segments)} segments, "
                    f"{len(transcript.words)} words) — skipped full-VOD audio & Groq transcription.",
                    stage="transcribe",
                )
            else:
                self._append_log(job_id, "Transcribing audio with word timestamps...", stage="transcribe")
                if ingest_res.audio_path is None:
                    raise RuntimeError("Audio ingest returned neither YouTube subtitles nor an audio file.")
                tx_warnings: list[str] = []
                tx_kwargs: dict[str, Any] = {}
                if "warnings_out" in inspect.signature(transcribe_audio).parameters:
                    tx_kwargs["warnings_out"] = tx_warnings
                transcript = transcribe_audio(ingest_res.audio_path, job_settings, **tx_kwargs)
                self._update_job(job_id, transcript=transcript)
                for warn in tx_warnings:
                    self._append_warning(job_id, warn)
                if transcript.warning and transcript.warning not in tx_warnings:
                    self._append_warning(job_id, transcript.warning)
                self._append_log(
                    job_id,
                    f"Transcription ready ({transcript.language}, {len(transcript.segments)} segments, "
                    f"{len(transcript.words)} words)",
                )

            # 3. Viral Clip Selection
            resolved_max = (
                compute_auto_max_clips(transcript.duration) if max_clips is None else int(max_clips)
            )
            self._update_job(job_id, resolved_max_clips=resolved_max)
            mode_desc = f"auto-scaled to {resolved_max}" if max_clips is None else f"up to {resolved_max}"
            self._append_log(
                job_id,
                f"Selecting {mode_desc} viral clip candidates "
                f"({job_settings.MIN_CLIP_SECONDS:.0f}-{job_settings.MAX_CLIP_SECONDS:.0f}s)...",
                stage="select",
            )
            sel_warnings: list[str] = []
            sel_kwargs: dict[str, Any] = {"max_clips": resolved_max}
            if "warnings_out" in inspect.signature(select_viral_clips).parameters:
                sel_kwargs["warnings_out"] = sel_warnings
            raw_candidates = select_viral_clips(
                transcript,
                ingest_res.metadata,
                job_settings,
                **sel_kwargs,
            )
            for warn in sel_warnings:
                self._append_warning(job_id, warn)

            candidates = [
                cand.model_copy(
                    update={
                        "clip_id": make_windows_safe_name(f"{job_id}_{cand.clip_id}", max_len=48),
                        "creator": cand.creator or ingest_res.creator,
                        "game": cand.game or ingest_res.game,
                    }
                )
                for cand in raw_candidates
            ]
            self._update_job(job_id, candidates=candidates)

            if not candidates:
                self._append_log(
                    job_id,
                    f"No candidates matched duration bounds "
                    f"({job_settings.MIN_CLIP_SECONDS}s..{job_settings.MAX_CLIP_SECONDS}s).",
                    stage="queue",
                    status="completed",
                )
                return self.get_job(job_id)  # type: ignore[return-value]

            self._append_log(job_id, f"Selected {len(candidates)} viral candidate(s).")

            # 4. Section Download, Framing Analysis, Captions, 9:16 Render & Immediate Enqueue
            target_platforms = list(platforms) if platforms else list(DEFAULT_PUBLISH_PLATFORMS)
            self._append_log(job_id, "Downloading sections and rendering 9:16 clips...", stage="render")
            caption_words = transcript.words or words_from_segments(transcript.segments)
            rendered_clips: list[RenderResult] = []
            publish_items: list[PublishItem] = []
            source_key = canonical_source_key(job.source)
            failed_clip_count = 0
            skipped_duplicate_count = 0
            last_clip_error: Exception | None = None
            for cand in candidates:
                if self.has_overlapping_clip(
                    source_key,
                    cand.start,
                    cand.end,
                    dry_run=job.dry_run,
                    exclude_job_id=job_id,
                ):
                    skipped_duplicate_count += 1
                    dup_msg = (
                        f"Skipped duplicate clip [{cand.start:.2f}s - {cand.end:.2f}s] "
                        f"(already rendered/published for this video)"
                    )
                    logger.info("Job %s %s", job_id, dup_msg)
                    self._append_log(job_id, dup_msg)
                    continue
                raw_section_path = work_dir / f"{cand.clip_id}_raw.mp4"
                align_audio_path = work_dir / f"{raw_section_path.stem}_align.mp3"
                output_mp4 = job_settings.OUTPUT_DIR / f"{cand.clip_id}.mp4"
                ass_path = job_settings.OUTPUT_DIR / f"{cand.clip_id}.ass"
                enqueued_ok = False
                try:
                    self._append_log(
                        job_id,
                        f"Slicing {cand.clip_id} [{cand.start:.2f}s - {cand.end:.2f}s]...",
                    )
                    download_clip_section(
                        job.source,
                        cand.start,
                        cand.end,
                        raw_section_path,
                        settings=job_settings,
                    )

                    decisions = analyze_framing(raw_section_path, sample_fps=1.0)
                    dominant_mode = _dominant_framing_mode(decisions)

                    ass_words = caption_words
                    ass_start = cand.start
                    ass_end = cand.end
                    if used_youtube_subtitles:
                        align_warnings: list[str] = []
                        ass_words, ass_start, ass_end, align_source = align_clip_with_groq(
                            raw_section_path,
                            work_dir,
                            job_settings,
                            fallback_words=caption_words,
                            clip_start=cand.start,
                            clip_end=cand.end,
                            warnings_out=align_warnings,
                        )
                        for warn in align_warnings:
                            self._append_warning(job_id, warn)
                        self._append_log(
                            job_id,
                            f"Pass 2 caption alignment for {cand.clip_id}: {align_source} ({len(ass_words)} words)",
                        )

                    generate_ass_subtitles(
                        ass_words,
                        ass_start,
                        ass_end,
                        ass_path,
                        framing_mode=dominant_mode,
                    )

                    render_params = inspect.signature(render_vertical_clip).parameters
                    accepts_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in render_params.values()
                    )
                    render_kwargs: dict[str, Any] = {
                        "ass_path": ass_path,
                        "prefer_qsv": job_settings.PREFER_QSV,
                        "ffmpeg_bin": job_settings.FFMPEG_BIN,
                        "clip_id": cand.clip_id,
                        "target_width": job_settings.TARGET_WIDTH,
                        "target_height": job_settings.TARGET_HEIGHT,
                    }
                    if "transformative_branding" in render_params or accepts_var_kw:
                        render_kwargs["transformative_branding"] = job_settings.TRANSFORMATIVE_BRANDING
                    if "hook_title" in render_params or accepts_var_kw:
                        render_kwargs["hook_title"] = cand.title or cand.hook

                    render_res = render_vertical_clip(
                        raw_section_path,
                        output_mp4,
                        decisions,
                        **render_kwargs,
                    )
                    rendered_clips.append(render_res)
                    self._update_job(job_id, rendered_clips=list(rendered_clips))
                    self._append_log(
                        job_id,
                        f"Rendered {cand.clip_id}: {render_res.width}x{render_res.height} "
                        f"({render_res.duration:.2f}s) via {render_res.encoder_used} [{render_res.framing_mode}]",
                    )

                    clip_tx_text = _extract_clip_transcript_text(transcript, cand.start, cand.end)
                    queued_item = self._enqueue_rendered_clip(
                        pipeline_job_id=job_id,
                        source_key=source_key,
                        candidate=cand,
                        render_res=render_res,
                        platforms=target_platforms,
                        dry_run=job.dry_run,
                        clip_transcript=clip_tx_text,
                    )
                    enqueued_ok = True
                    publish_items.append(queued_item)
                    self._update_job(job_id, publish_jobs=list(publish_items))
                    if queued_item.status == "needs_review":
                        flags_desc = ", ".join(queued_item.safety_flags) or queued_item.safety_status
                        warn_msg = f"Held {cand.clip_id} ({queued_item.job_id}) in needs_review: {flags_desc}"
                        self._append_warning(job_id, warn_msg)
                        self._append_log(job_id, warn_msg)
                    else:
                        self._append_log(
                            job_id,
                            f"Enqueued {cand.clip_id} immediately ({queued_item.job_id}, dry_run={job.dry_run}).",
                        )
                        if not job.dry_run and not job_settings.DRY_RUN:
                            self.trigger_publish_scheduler()
                except Exception as clip_exc:
                    failed_clip_count += 1
                    last_clip_error = clip_exc
                    warn_msg = (
                        f"Clip {cand.clip_id} [{cand.start:.2f}s - {cand.end:.2f}s] failed and was skipped: "
                        f"{clip_exc}"
                    )
                    logger.warning("Job %s %s", job_id, warn_msg)
                    self._append_warning(job_id, warn_msg)
                    self._append_log(job_id, warn_msg)
                    if not enqueued_ok:
                        output_mp4.unlink(missing_ok=True)
                        ass_path.unlink(missing_ok=True)
                finally:
                    raw_section_path.unlink(missing_ok=True)
                    align_audio_path.unlink(missing_ok=True)
                    if work_dir.is_dir():
                        for leftover in work_dir.glob(f"{cand.clip_id}_raw*"):
                            if leftover.is_file():
                                leftover.unlink(missing_ok=True)

            if not rendered_clips and last_clip_error is not None:
                raise last_clip_error

            # 5. Finalize Publish Queue (idempotent dedupe safety pass across all clips)
            self._append_log(
                job_id,
                f"Finalizing publish queue for {len(rendered_clips)} clip(s) ({', '.join(target_platforms)})...",
                stage="queue",
            )
            rendered_by_clip_id = {render_res.clip_id: render_res for render_res in rendered_clips}
            finalized_items: list[PublishItem] = []
            for cand in candidates:
                render_res = rendered_by_clip_id.get(cand.clip_id)
                if render_res is None:
                    continue
                item = self._enqueue_rendered_clip(
                    pipeline_job_id=job_id,
                    source_key=source_key,
                    candidate=cand,
                    render_res=render_res,
                    platforms=target_platforms,
                    dry_run=job.dry_run,
                    clip_transcript=_extract_clip_transcript_text(transcript, cand.start, cand.end),
                )
                finalized_items.append(item)

            skip_parts: list[str] = []
            if failed_clip_count:
                skip_parts.append(f"{failed_clip_count} failed/skipped")
            if skipped_duplicate_count:
                skip_parts.append(f"{skipped_duplicate_count} duplicate/skipped")
            skip_note = f" ({', '.join(skip_parts)})" if skip_parts else ""
            self._update_job(job_id, publish_jobs=finalized_items)
            self._append_log(
                job_id,
                f"Pipeline completed: {len(rendered_clips)} clip(s) rendered and queued{skip_note} "
                f"(dry_run={job.dry_run}).",
                stage="queue",
                status="completed",
            )
            if finalized_items:
                latest_item = self.queue.get(finalized_items[-1].job_id) or finalized_items[-1]
                self._maybe_cleanup_pipeline_source(latest_item, job_settings)
        except Exception as exc:
            logger.exception("Pipeline job %s failed", job_id)
            self._update_job(job_id, status="failed", error=str(exc))
            self._append_log(job_id, f"Pipeline failed: {exc}", status="failed")
            self._cleanup_pipeline_source_for_job(job_id, job_settings)

        return self.get_job(job_id)  # type: ignore[return-value]

    def _to_clip_url(self, file_path: str | None) -> str | None:
        if not file_path:
            return None
        path = Path(file_path)
        output_root = self.settings.OUTPUT_DIR.resolve()
        try:
            rel = path.resolve().relative_to(output_root)
            return f"/clips/{rel.as_posix()}"
        except ValueError:
            return f"/clips/{path.name}"

    def _clip_queue_statuses(self) -> dict[str, tuple[str, bool]]:
        if hasattr(self.queue, "list_clip_statuses"):
            return self.queue.list_clip_statuses()
        statuses: dict[str, tuple[str, bool]] = {}
        for item in self.queue.list_items(limit=10000):
            statuses.setdefault(item.clip_id, (item.status, item.dry_run))
        return statuses

    def count_clips(self, *, include_published: bool = False) -> int:
        """Count rendered clips, excluding already-published items by default."""
        queue_statuses = self._clip_queue_statuses()
        total = 0
        for job in self.list_jobs():
            for render in job.rendered_clips:
                status_entry = queue_statuses.get(render.clip_id)
                publish_status = status_entry[0] if status_entry else "not_queued"
                if not include_published and publish_status in {"published", "rejected"}:
                    continue
                total += 1
        return total

    def list_clips(self, *, include_published: bool = True) -> list[dict[str, Any]]:
        """Return rendered clips joined with viral metadata, preview URLs, and queue status."""
        queue_statuses = self._clip_queue_statuses()
        results: list[dict[str, Any]] = []

        for job in self.list_jobs():
            candidates_by_id = {c.clip_id: c for c in job.candidates}
            for render in job.rendered_clips:
                cand = candidates_by_id.get(render.clip_id)
                status_entry = queue_statuses.get(render.clip_id)
                publish_status = status_entry[0] if status_entry else "not_queued"
                if not include_published and publish_status in {"published", "rejected"}:
                    continue
                video_exists = Path(render.output_path).is_file()
                ass_exists = bool(render.ass_path and Path(render.ass_path).is_file())
                preview_urls = [
                    url
                    for p in render.preview_frames
                    if Path(p).is_file() and (url := self._to_clip_url(p))
                ]
                results.append(
                    {
                        "clip_id": render.clip_id,
                        "job_id": job.job_id,
                        "title": cand.title if cand else render.clip_id,
                        "hook": cand.hook if cand else "",
                        "reason": cand.reason if cand else "",
                        "viral_score": cand.viral_score if cand else 0.0,
                        "creator": cand.creator if cand else None,
                        "game": cand.game if cand else None,
                        "tags": cand.tags if cand else [],
                        "start": cand.start if cand else 0.0,
                        "end": cand.end if cand else render.duration,
                        "duration": render.duration,
                        "width": render.width,
                        "height": render.height,
                        "encoder_used": render.encoder_used,
                        "framing_mode": render.framing_mode,
                        "video_available": video_exists,
                        "video_url": self._to_clip_url(render.output_path) if video_exists else None,
                        "ass_url": self._to_clip_url(render.ass_path) if ass_exists else None,
                        "preview_urls": preview_urls,
                        "publish_status": publish_status,
                        "dry_run": status_entry[1] if status_entry else job.dry_run,
                    }
                )
        return results

    def list_queue(
        self,
        limit: int = 100,
        status: str | None = None,
        *,
        active_only: bool = False,
    ) -> list[PublishItem]:
        """List persistent publish queue items."""
        if active_only and status is None:
            return self.queue.list_active_items(limit=limit)
        return self.queue.list_items(limit=limit, status=status)

    def count_queue(
        self,
        *,
        status: str | None = None,
        active_only: bool = False,
    ) -> int:
        """Return exact total count of persistent publish queue items matching the filter."""
        return self.queue.count_items(status=status, active_only=active_only)

    def list_published(self, *, include_dry_run: bool = False, limit: int = 200) -> list[PublishItem]:
        """List published clips (optionally including dry_run history)."""
        return self.queue.list_published_items(include_dry_run=include_dry_run, limit=limit)

    def get_publisher_state(self, *, now: datetime | None = None, local_tz: tzinfo | None = None) -> PublisherState:
        """Return persistent quota-pause, daily cap, and drip-schedule status."""
        return self.queue.get_publisher_state(
            max_per_day=self.settings.PUBLISH_MAX_PER_DAY,
            now=now,
            local_tz=local_tz,
        )

    def resume_publishing(
        self,
        *,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> PublisherState:
        """Clear persistent quota pause state so publishing can continue."""
        state = self.queue.resume_publishing(
            now=now,
            max_per_day=self.settings.PUBLISH_MAX_PER_DAY,
            local_tz=local_tz,
        )
        logger.info("Publishing resumed manually; quota pause cleared.")
        return state

    def _enqueue_rendered_clip(
        self,
        *,
        pipeline_job_id: str,
        source_key: str | None = None,
        candidate: ClipCandidate,
        render_res: RenderResult,
        platforms: list[str],
        dry_run: bool,
        clip_transcript: str = "",
    ) -> PublishItem:
        caption = _build_clip_caption(candidate)
        if self.settings.SAFETY_GATE_ENABLED:
            assessment = assess_clip_safety(
                title=candidate.title,
                caption=caption,
                transcript=clip_transcript,
                tags=candidate.tags,
            )
            safety_status = str(assessment["safety_status"])
            safety_flags = list(assessment["safety_flags"])
        else:
            safety_status = "safe"
            safety_flags = []

        if safety_status in {"needs_review", "blocked"}:
            initial_status = "needs_review"
        elif self.settings.REQUIRE_MANUAL_APPROVAL:
            initial_status = "needs_review"
            safety_status = "needs_review"
            if "manual_approval_required" not in safety_flags:
                safety_flags.append("manual_approval_required")
        else:
            initial_status = "pending"

        return self.queue.enqueue(
            clip_id=candidate.clip_id,
            pipeline_job_id=pipeline_job_id,
            source_key=source_key,
            clip_start=candidate.start,
            clip_end=candidate.end,
            viral_score=candidate.viral_score,
            duration=render_res.duration,
            video_path=render_res.output_path,
            caption=caption,
            title=candidate.title.strip(),
            description=_build_clip_description(candidate),
            creator=candidate.creator,
            game=candidate.game,
            tags=candidate.tags,
            platforms=platforms,
            dry_run=dry_run,
            safety_status=safety_status,
            safety_flags=safety_flags,
            initial_status=initial_status,
        )

    def _find_job_id_for_clip(self, clip_id: str) -> str | None:
        for job in self.list_jobs():
            if any(render.clip_id == clip_id for render in job.rendered_clips):
                return job.job_id
        return None

    def _cleanup_pipeline_source_for_job(
        self,
        pipeline_job_id: str,
        settings: Settings,
    ) -> bool:
        """Delete temporary/source media for completed or failed jobs once zero clips remain unfinished."""
        job = self.get_job(pipeline_job_id)
        if job is None or job.source_cleaned_up or job.status not in {"completed", "failed"}:
            return False

        total_count, unfinished_count = self.queue.count_unfinished_for_pipeline_job(pipeline_job_id)
        if total_count > 0:
            if unfinished_count > 0:
                return False
        else:
            clip_ids = [r.clip_id for r in job.rendered_clips]
            if clip_ids:
                statuses = self.queue.list_clip_statuses()
                if any((statuses.get(cid) is None or statuses[cid][0] != "published") for cid in clip_ids):
                    if job.status != "failed" or any(
                        statuses.get(cid) is not None and statuses[cid][0] not in {"published", "failed", "dry_run"}
                        for cid in clip_ids
                    ):
                        return False
            elif job.status != "failed":
                return False

        removed_any = False
        work_dir = Path(job.work_dir) if job.work_dir else (settings.TEMP_DIR / pipeline_job_id)
        if work_dir.exists():
            try:
                shutil.rmtree(work_dir)
                removed_any = True
                logger.info(
                    "Deleted full-length source/temp directory %s after all clips finished for job %s.",
                    work_dir,
                    pipeline_job_id,
                )
            except OSError as exc:
                logger.warning("Failed to remove source work_dir %s for job %s: %s", work_dir, pipeline_job_id, exc)

        # Also clean up uploaded local source files placed inside TEMP_DIR (e.g. temp/uploads/*)
        src_str = job.source.strip()
        if src_str and not src_str.lower().startswith(("http://", "https://")):
            src_path = Path(src_str)
            try:
                resolved_temp = settings.TEMP_DIR.resolve()
                if src_path.is_file() and src_path.resolve().is_relative_to(resolved_temp):
                    src_path.unlink(missing_ok=True)
                    removed_any = True
                    logger.info("Deleted temporary uploaded source video %s for job %s.", src_path, pipeline_job_id)
            except OSError as exc:
                logger.warning("Failed to delete temporary uploaded source %s: %s", src_path, exc)

        self._update_job(pipeline_job_id, source_cleaned_up=True)
        status_note = "removed" if removed_any else "already clean"
        self._append_log(
            pipeline_job_id,
            f"All clips finished; full-length temporary/source media cleaned up ({status_note}).",
        )
        return True

    def _maybe_cleanup_pipeline_source(
        self,
        item: PublishItem,
        settings: Settings,
    ) -> bool:
        """Delete full-length downloaded/temp source media once every clip for its job is published."""
        pipeline_job_id = item.pipeline_job_id or self._find_job_id_for_clip(item.clip_id)
        if not pipeline_job_id:
            return False
        return self._cleanup_pipeline_source_for_job(pipeline_job_id, settings)

    def _cleanup_clip_local_assets(
        self,
        item: PublishItem,
        settings: Settings,
        *,
        reason_label: str = "publish",
    ) -> bool:
        """Delete local clip MP4/ASS subtitles and trigger job source cleanup if complete."""
        video_path = Path(item.video_path)
        deleted_ok = False
        try:
            existed = video_path.exists()
            video_path.unlink(missing_ok=True)
            if existed:
                logger.info("Deleted local clip file after %s: %s", reason_label, video_path)
            else:
                logger.info("Local clip file already absent after %s: %s", reason_label, video_path)
            deleted_ok = True
        except OSError as exc:
            logger.warning("Failed to delete local clip file %s after %s: %s", video_path, reason_label, exc)

        ass_candidates: list[Path] = []
        if item.clip_id:
            ass_candidates.append(settings.OUTPUT_DIR / f"{item.clip_id}.ass")
        if video_path.suffix:
            ass_candidates.append(video_path.with_suffix(".ass"))
        seen_ass: set[Path] = set()
        for ass_path in ass_candidates:
            resolved_ass = ass_path.resolve()
            if resolved_ass in seen_ass:
                continue
            seen_ass.add(resolved_ass)
            try:
                if ass_path.exists():
                    ass_path.unlink(missing_ok=True)
                    logger.info("Deleted subtitle intermediate after %s: %s", reason_label, ass_path)
            except OSError as exc:
                logger.warning("Failed to delete subtitle file %s after %s: %s", ass_path, reason_label, exc)

        self._maybe_cleanup_pipeline_source(item, settings)
        return deleted_ok

    def _cleanup_published_video(self, item: PublishItem, settings: Settings) -> bool:
        """Delete local clip MP4/ASS subtitles and trigger full-source cleanup when all platforms published."""
        if not settings.DELETE_AFTER_PUBLISH:
            return False
        if settings.DRY_RUN or item.dry_run:
            return False
        if item.status != "published":
            return False

        requested = [p.strip().lower() for p in (item.platforms or []) if p.strip()]
        if requested:
            for plat in requested:
                plat_status = str((item.platform_results or {}).get(plat, {}).get("status") or "").lower()
                if plat_status != "published":
                    return False

        return self._cleanup_clip_local_assets(item, settings, reason_label="full publish")

    def _get_cached_analytics_videos(self) -> list[dict[str, Any]]:
        """Read cached Zernio video analytics from memory or SQLite snapshot without making HTTP requests."""
        with self._analytics_lock:
            if self._analytics_cache:
                _, latest_payload = max(self._analytics_cache.values(), key=lambda entry: entry[0])
                videos = latest_payload.get("videos")
                if isinstance(videos, list):
                    return videos
        return self.queue.load_analytics_snapshot()

    def _resolve_scheduler_optimal_hours(self, *, local_tz: tzinfo | None = None) -> list[int]:
        analysis = compute_optimal_posting_hours(
            self._get_cached_analytics_videos(),
            min_samples=self.settings.SMART_SCHEDULER_MIN_SAMPLES,
            smart_scheduler_enabled=self.settings.SMART_SCHEDULER_ENABLED,
            local_tz=local_tz,
        )
        return list(analysis["top_hours"])

    def _confirm_publishing_items_locked(
        self,
        publisher: MultiPlatformPublisher,
        settings: Settings,
        *,
        max_items: int = 20,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> list[PublishItem]:
        return confirm_publishing_queue(
            self.queue,
            publisher,
            max_items=max_items,
            max_per_day=settings.PUBLISH_MAX_PER_DAY,
            adaptive_cap_enabled=settings.ADAPTIVE_CAP_ENABLED,
            adaptive_cap_min_daily=settings.ADAPTIVE_CAP_MIN_DAILY,
            now=now,
            local_tz=local_tz,
            on_item_processed=lambda item: self._cleanup_published_video(item, settings),
        )

    def confirm_publishing_items(
        self,
        *,
        max_items: int = 20,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> list[PublishItem]:
        """Confirm async Zernio 201 delivery status for 'publishing' rows before cleaning local MP4/ASS files."""
        if self.settings.DRY_RUN or not self.queue.list_publishing_items(limit=1):
            return []
        with self._publish_lock:
            with MultiPlatformPublisher(settings=self.settings) as publisher:
                return self._confirm_publishing_items_locked(
                    publisher,
                    self.settings,
                    max_items=max_items,
                    now=now,
                    local_tz=local_tz,
                )

    def process_queue(
        self,
        max_items: int = 1,
        dry_run: bool | None = None,
        *,
        now: datetime | None = None,
        delay_fn: Any = None,
        jitter_fn: Any = None,
        local_tz: tzinfo | None = None,
    ) -> tuple[list[PublishItem], bool]:
        """Process strictly ONE due publish item per cycle via dual-account Zernio publisher."""
        effective_dry_run = self.settings.DRY_RUN if dry_run is None else dry_run
        effective_settings = self.settings.model_copy(update={"DRY_RUN": effective_dry_run})
        optimal_hours = self._resolve_scheduler_optimal_hours(local_tz=local_tz)
        with self._publish_lock:
            with MultiPlatformPublisher(settings=effective_settings) as publisher:
                if not effective_dry_run and self.queue.list_publishing_items(limit=1):
                    self._confirm_publishing_items_locked(
                        publisher,
                        effective_settings,
                        now=now,
                        local_tz=local_tz,
                    )
                processed = process_queue_batch(
                    self.queue,
                    publisher,
                    max_items=min(1, max(0, max_items)) if max_items > 0 else 0,
                    min_delay_minutes=effective_settings.PUBLISH_MIN_DELAY_MINUTES,
                    max_delay_minutes=effective_settings.PUBLISH_MAX_DELAY_MINUTES,
                    force_min_delay_minutes=effective_settings.FORCE_PUBLISH_MIN_DELAY_MINUTES,
                    force_max_delay_minutes=effective_settings.FORCE_PUBLISH_MAX_DELAY_MINUTES,
                    max_per_day=effective_settings.PUBLISH_MAX_PER_DAY,
                    adaptive_cap_enabled=effective_settings.ADAPTIVE_CAP_ENABLED,
                    adaptive_cap_min_daily=effective_settings.ADAPTIVE_CAP_MIN_DAILY,
                    adaptive_cap_recovery_clean_days=effective_settings.ADAPTIVE_CAP_RECOVERY_CLEAN_DAYS,
                    adaptive_cap_recovery_step=effective_settings.ADAPTIVE_CAP_RECOVERY_STEP,
                    smart_scheduler_enabled=effective_settings.SMART_SCHEDULER_ENABLED,
                    optimal_hours=optimal_hours,
                    now=now,
                    delay_fn=delay_fn,
                    jitter_fn=jitter_fn,
                    local_tz=local_tz,
                    on_item_processed=lambda item: self._cleanup_published_video(item, effective_settings),
                )
        return processed, effective_dry_run

    def force_publish_next(
        self,
        dry_run: bool | None = None,
        *,
        now: datetime | None = None,
        delay_fn: Any = None,
        jitter_fn: Any = None,
        local_tz: tzinfo | None = None,
    ) -> tuple[list[PublishItem], bool, PublisherState]:
        """Bypass daily cap & drip timers today to immediately publish one clip 1-by-1 and reset timer."""
        effective_dry_run = self.settings.DRY_RUN if dry_run is None else dry_run
        effective_settings = self.settings.model_copy(update={"DRY_RUN": effective_dry_run})
        current_now = now if now is not None else datetime.now(timezone.utc)
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        tz = local_tz if local_tz is not None else (datetime.now().astimezone().tzinfo or timezone.utc)

        optimal_hours = self._resolve_scheduler_optimal_hours(local_tz=tz)
        with self._publish_lock:
            pre_state = self.queue.get_publisher_state(
                max_per_day=effective_settings.PUBLISH_MAX_PER_DAY,
                now=current_now,
                local_tz=tz,
            )
            if pre_state.publish_paused:
                reason = pre_state.pause_reason or "Publishing is paused due to platform quota limit."
                raise PublishForceError(
                    f"Cannot force publish while publishing is paused ({reason}). Resume publishing first.",
                    status_code=409,
                )
            if not self.queue.has_actionable_items():
                raise PublishForceError(
                    "No pending, retryable, or partial clips in the publish queue.",
                    status_code=409,
                )

            with MultiPlatformPublisher(settings=effective_settings) as publisher:
                processed = process_queue_batch(
                    self.queue,
                    publisher,
                    max_items=1,
                    min_delay_minutes=effective_settings.PUBLISH_MIN_DELAY_MINUTES,
                    max_delay_minutes=effective_settings.PUBLISH_MAX_DELAY_MINUTES,
                    force_min_delay_minutes=effective_settings.FORCE_PUBLISH_MIN_DELAY_MINUTES,
                    force_max_delay_minutes=effective_settings.FORCE_PUBLISH_MAX_DELAY_MINUTES,
                    max_per_day=effective_settings.PUBLISH_MAX_PER_DAY,
                    adaptive_cap_enabled=effective_settings.ADAPTIVE_CAP_ENABLED,
                    adaptive_cap_min_daily=effective_settings.ADAPTIVE_CAP_MIN_DAILY,
                    adaptive_cap_recovery_clean_days=effective_settings.ADAPTIVE_CAP_RECOVERY_CLEAN_DAYS,
                    adaptive_cap_recovery_step=effective_settings.ADAPTIVE_CAP_RECOVERY_STEP,
                    smart_scheduler_enabled=effective_settings.SMART_SCHEDULER_ENABLED,
                    optimal_hours=optimal_hours,
                    force=True,
                    now=current_now,
                    delay_fn=delay_fn,
                    jitter_fn=jitter_fn,
                    local_tz=tz,
                    on_item_processed=lambda item: self._cleanup_published_video(item, effective_settings),
                )
            updated_state = self.queue.get_publisher_state(
                max_per_day=effective_settings.PUBLISH_MAX_PER_DAY,
                now=current_now,
                local_tz=tz,
            )
        return processed, effective_dry_run, updated_state

    def retry_queue_item(self, job_id: str) -> PublishItem | None:
        """Reset a publish queue item for immediate retry."""
        return self.queue.reset_for_retry(job_id)

    def approve_queue_item(self, job_id: str) -> PublishItem | None:
        """Approve a 'needs_review' clip back into 'pending' and wake scheduler if live."""
        updated = self.queue.approve_item(job_id)
        if updated is not None and not self.settings.DRY_RUN and not updated.dry_run:
            self.trigger_publish_scheduler()
        return updated

    def reject_queue_item(self, job_id: str, *, reason: str | None = None) -> PublishItem | None:
        """Reject a 'needs_review' clip and remove its local rendered MP4/ASS assets."""
        rejected = self.queue.reject_item(job_id, reason=reason)
        if rejected is not None:
            self._cleanup_clip_local_assets(rejected, self.settings, reason_label="manual rejection")
        return rejected

    def audit_pending_safety(self) -> dict[str, Any]:
        """Scan existing 'pending' queue items and quarantine flagged clips into 'needs_review'."""
        if not self.settings.SAFETY_GATE_ENABLED:
            return {"scanned": 0, "flagged_count": 0, "flagged": []}

        pending_items = self.queue.list_items(limit=10000, status="pending")
        if not pending_items:
            return {"scanned": 0, "flagged_count": 0, "flagged": []}

        transcript_by_clip: dict[str, str] = {}
        for job in self.list_jobs():
            for cand in job.candidates:
                tx_text = _extract_clip_transcript_text(job.transcript, cand.start, cand.end)
                extra = " ".join(part for part in (cand.hook, cand.reason) if part)
                combined = f"{tx_text}\n{extra}".strip() if tx_text else extra
                if combined:
                    transcript_by_clip[cand.clip_id] = combined

        flagged: list[PublishItem] = []
        for item in pending_items:
            if item.safety_status == "approved":
                continue
            assessment = assess_clip_safety(
                title=item.title,
                caption=f"{item.description}\n{item.caption}",
                transcript=transcript_by_clip.get(item.clip_id, ""),
                tags=item.tags,
            )
            if assessment["safety_status"] in {"needs_review", "blocked"}:
                moved = self.queue.mark_needs_review(
                    item.job_id,
                    safety_status=str(assessment["safety_status"]),
                    safety_flags=list(assessment["safety_flags"]),
                )
                if moved is not None:
                    flagged.append(moved)

        return {
            "scanned": len(pending_items),
            "flagged_count": len(flagged),
            "flagged": [item.model_dump() for item in flagged],
        }

    def evaluate_daily_rollover(
        self,
        *,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
        jitter_fn: Any = None,
    ) -> PublisherState:
        """Evaluate midnight rollover recovery (auto-unpause quota & step up throttled cap)."""
        tz = local_tz if local_tz is not None else (datetime.now().astimezone().tzinfo or timezone.utc)
        optimal_hours = self._resolve_scheduler_optimal_hours(local_tz=tz)
        return self.queue.evaluate_daily_rollover(
            now=now,
            max_per_day=self.settings.PUBLISH_MAX_PER_DAY,
            adaptive_cap_enabled=self.settings.ADAPTIVE_CAP_ENABLED,
            recovery_clean_days=self.settings.ADAPTIVE_CAP_RECOVERY_CLEAN_DAYS,
            recovery_step=self.settings.ADAPTIVE_CAP_RECOVERY_STEP,
            optimal_hours=optimal_hours,
            local_tz=tz,
            jitter_fn=jitter_fn,
        )

    def reset_adaptive_cap(
        self,
        *,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> PublisherState:
        """Manually restore effective_daily_cap back to configured PUBLISH_MAX_PER_DAY."""
        state = self.queue.reset_adaptive_cap(
            max_per_day=self.settings.PUBLISH_MAX_PER_DAY,
            now=now,
            local_tz=local_tz,
        )
        logger.info("Adaptive daily cap manually reset to %s/day.", self.settings.PUBLISH_MAX_PER_DAY)
        return state

    def trigger_publish_scheduler(self, *, now: datetime | None = None, local_tz: tzinfo | None = None) -> bool:
        """Wake drip publish scheduler immediately if live mode is active and not paused, capped, or cooling down."""
        if self.settings.DRY_RUN:
            return False
        current_now = now if now is not None else datetime.now(timezone.utc)
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)

        tz = local_tz if local_tz is not None else (datetime.now().astimezone().tzinfo or timezone.utc)
        pub_state = self.evaluate_daily_rollover(now=current_now, local_tz=tz)
        if pub_state.publish_paused:
            return False
        if pub_state.daily_cap_reached:
            local_now = current_now.astimezone(tz)
            tomorrow_start_utc = (
                datetime(local_now.year, local_now.month, local_now.day, 0, 0, 0, tzinfo=tz) + timedelta(days=1)
            ).astimezone(timezone.utc)
            sched_dt = datetime.fromisoformat(pub_state.next_scheduled_at) if pub_state.next_scheduled_at else None
            if sched_dt is not None and sched_dt.tzinfo is None:
                sched_dt = sched_dt.replace(tzinfo=timezone.utc)
            if sched_dt is None or sched_dt < tomorrow_start_utc:
                optimal_hours = self._resolve_scheduler_optimal_hours(local_tz=tz)
                tomorrow_slot = compute_tomorrow_first_optimal_slot(
                    current_now,
                    optimal_hours=optimal_hours,
                    min_delay_seconds=self.settings.PUBLISH_MIN_DELAY_MINUTES * 60,
                    local_tz=tz,
                )
                self.queue.schedule_daily_cap_wait(tomorrow_slot, now=current_now)
            return False
        if pub_state.next_scheduled_at:
            sched_dt = datetime.fromisoformat(pub_state.next_scheduled_at)
            if sched_dt.tzinfo is None:
                sched_dt = sched_dt.replace(tzinfo=timezone.utc)
            if sched_dt > current_now:
                return False
        self._scheduler_wake_event.set()
        return True

    def scheduler_tick(
        self,
        now: datetime | None = None,
        *,
        local_tz: tzinfo | None = None,
        delay_fn: Any = None,
        jitter_fn: Any = None,
    ) -> list[PublishItem]:
        """Evaluate daily rollover recovery and run one non-paused drip-publish cycle if due."""
        current_now = now if now is not None else datetime.now(timezone.utc)
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        tz = local_tz if local_tz is not None else (datetime.now().astimezone().tzinfo or timezone.utc)
        if not self.settings.DRY_RUN and self.queue.list_publishing_items(limit=1):
            try:
                self.confirm_publishing_items(now=current_now, local_tz=tz)
            except Exception:
                logger.exception("Async Zernio delivery confirmation failed during scheduler tick")
        pub_state = self.evaluate_daily_rollover(now=current_now, local_tz=tz, jitter_fn=jitter_fn)
        if pub_state.publish_paused:
            return []
        processed, _ = self.process_queue(
            max_items=1,
            now=current_now,
            delay_fn=delay_fn,
            jitter_fn=jitter_fn,
            local_tz=tz,
        )
        return processed

    def enqueue_source_links(self, request: SourceQueueSubmitRequest) -> list[SourceQueueItem]:
        """Persist one or multiple links into the FIFO source queue and wake the sequential worker."""
        items = self.queue.enqueue_sources(
            request.urls,
            max_clips=request.max_clips,
            dry_run=request.dry_run,
            prefer_qsv=request.prefer_qsv,
            platforms=request.platforms,
        )
        self._source_wake_event.set()
        return items

    def list_source_queue(self, limit: int = 200) -> list[SourceQueueItem]:
        """List queued, active, and processed source links in FIFO position order."""
        return self.queue.list_sources(limit=limit)

    def clear_finished_source_queue(self) -> int:
        """Remove completed and failed entries from the sequential input link queue."""
        return self.queue.clear_finished_sources()

    def process_next_source_link(self) -> SourceQueueItem | None:
        """Claim and execute strictly ONE queued source link synchronously through the pipeline."""
        claimed = self.queue.claim_next_source()
        if claimed is None:
            return None

        req = PipelineRequest(
            source=claimed.url,
            max_clips=claimed.max_clips,
            dry_run=claimed.dry_run,
            prefer_qsv=claimed.prefer_qsv,
            platforms=claimed.platforms,
        )
        try:
            job = self.create_job(req)
        except Exception as exc:
            return self.queue.update_source_status(claimed.id, status="failed", error=str(exc))

        self.queue.update_source_status(claimed.id, status="processing", job_id=job.job_id)
        final_job = self.run_job(job.job_id)
        final_status = "completed" if final_job.status == "completed" else "failed"
        return self.queue.update_source_status(
            claimed.id,
            status=final_status,
            job_id=job.job_id,
            error=final_job.error,
        )

    def _source_worker_loop(self) -> None:
        while not self._worker_stop_event.is_set():
            try:
                processed = self.process_next_source_link()
            except Exception:
                logger.exception("Sequential source queue worker encountered an unexpected error")
                processed = None
            if processed is not None:
                continue
            self._source_wake_event.wait(timeout=5.0)
            self._source_wake_event.clear()

    def _scheduler_worker_loop(self, poll_interval_seconds: float) -> None:
        wait_seconds = max(0.05, float(poll_interval_seconds))
        while not self._worker_stop_event.is_set():
            signaled = self._scheduler_wake_event.wait(timeout=wait_seconds)
            if self._worker_stop_event.is_set():
                break
            if signaled:
                self._scheduler_wake_event.clear()
            try:
                self.scheduler_tick()
            except Exception:
                logger.exception("Drip publish scheduler tick failed")

    def start_background_workers(self, *, scheduler_interval_seconds: float = 60.0) -> None:
        """Start sequential link queue and drip publish scheduler threads cleanly."""
        reconciled_pub = self.queue.reconcile_interrupted_publishes()
        if reconciled_pub > 0:
            logger.warning(
                "Reconciled %d publish item(s) left in processing state from a prior shutdown.",
                reconciled_pub,
            )
        self.queue.reconcile_interrupted_sources()
        audit_summary = self.audit_pending_safety()
        if audit_summary["flagged_count"] > 0:
            logger.warning(
                "Startup safety audit moved %d pending clip(s) into needs_review.",
                audit_summary["flagged_count"],
            )
        self._worker_stop_event.clear()

        if self._source_worker_thread is None or not self._source_worker_thread.is_alive():
            self._source_worker_thread = threading.Thread(
                target=self._source_worker_loop,
                name="clipper-coom-source-queue-worker",
                daemon=True,
            )
            self._source_worker_thread.start()

        if self._scheduler_thread is None or not self._scheduler_thread.is_alive():
            self._scheduler_thread = threading.Thread(
                target=self._scheduler_worker_loop,
                args=(scheduler_interval_seconds,),
                name="clipper-coom-drip-scheduler",
                daemon=True,
            )
            self._scheduler_thread.start()

    def stop_background_workers(self, timeout: float = 2.0) -> None:
        """Signal background worker threads to exit and wait briefly for clean teardown."""
        self._worker_stop_event.set()
        self._source_wake_event.set()
        self._scheduler_wake_event.set()
        for attr in ("_source_worker_thread", "_scheduler_thread"):
            thread = getattr(self, attr)
            if thread is not None and thread.is_alive():
                thread.join(timeout=timeout)
            setattr(self, attr, None)

    def _build_sqlite_post_lookup(self) -> tuple[dict[tuple[str, str], PublishItem], list[PublishItem]]:
        all_items = self.queue.list_items(limit=500)
        published_items = [item for item in all_items if item.status in {"published", "partial"}]
        lookup: dict[tuple[str, str], PublishItem] = {}

        for item in published_items:
            for plat, info in (item.platform_results or {}).items():
                if not isinstance(info, dict):
                    continue
                plat_name = str(plat).strip().lower()
                for key_field in ("post_id", "platform_post_id", "platform_post_url"):
                    val = str(info.get(key_field) or "").strip()
                    if not val:
                        continue
                    lookup.setdefault((plat_name, val), item)
                    if key_field == "platform_post_url":
                        for alias in _normalize_post_url_aliases(val):
                            lookup.setdefault((plat_name, alias), item)
                    elif key_field == "platform_post_id" and plat_name == "facebook" and val.isdigit():
                        lookup.setdefault((plat_name, f"fb_vid:{val}"), item)

            # Parse comma-separated external_post_id labels like "zernio_2:id2, zernio:id1"
            if item.external_post_id:
                for chunk in str(item.external_post_id).split(","):
                    part = chunk.strip()
                    if ":" in part:
                        _, ext_id = part.split(":", 1)
                        ext_id = ext_id.strip()
                    else:
                        ext_id = part
                    if ext_id:
                        for plat in item.platforms or DEFAULT_PUBLISH_PLATFORMS:
                            lookup.setdefault((str(plat).strip().lower(), ext_id), item)
        return lookup, published_items

    def _summarize_account_analytics(
        self,
        *,
        label: str,
        platforms: tuple[str, ...],
        analytics_res: dict[str, Any],
        dashboard_res: dict[str, Any],
    ) -> dict[str, Any]:
        # Only flag unavailable if both endpoints failed/402 cleanly or primary /analytics returned 402
        a_unavail = bool(analytics_res.get("analytics_unavailable"))
        d_unavail = bool(dashboard_res.get("analytics_unavailable"))
        has_any_posts = bool(
            analytics_res.get("posts")
            or analytics_res.get("items")
            or dashboard_res.get("topPosts")
            or dashboard_res.get("recentPosts")
            or isinstance(dashboard_res.get("totals"), dict)
        )
        is_402 = analytics_res.get("status_code") == 402 or dashboard_res.get("status_code") == 402
        unavailable = is_402 or (a_unavail and d_unavail and not has_any_posts)
        rate_limited = bool(analytics_res.get("rate_limited") or dashboard_res.get("rate_limited"))
        syncing = bool(analytics_res.get("syncing") or dashboard_res.get("syncing"))
        status_code = analytics_res.get("status_code") or dashboard_res.get("status_code")
        reason = analytics_res.get("reason") or dashboard_res.get("reason")
        if not unavailable and not rate_limited and not syncing:
            reason = None
        return {
            "label": label,
            "platforms": list(platforms),
            "analytics_unavailable": unavailable,
            "rate_limited": rate_limited,
            "syncing": syncing,
            "status_code": status_code,
            "reason": reason,
        }

    def get_analytics(
        self,
        *,
        days: int = 30,
        refresh: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Aggregate dual-account Zernio analytics matched to local SQLite clips with 60s caching."""
        eff_days = max(1, min(365, int(days)))
        if not refresh:
            with self._analytics_lock:
                cached_entry = self._analytics_cache.get(eff_days)
                if cached_entry is not None and (time.monotonic() - cached_entry[0]) < 60.0:
                    payload = dict(cached_entry[1])
                    payload["cached"] = True
                    return payload

        current_now = now if now is not None else datetime.now(timezone.utc)
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        from_date = (current_now - timedelta(days=eff_days)).strftime("%Y-%m-%d")
        to_date = current_now.strftime("%Y-%m-%d")

        with MultiPlatformPublisher(settings=self.settings) as publisher:
            pri_analytics = publisher.zernio_client.get_analytics(from_date=from_date, to_date=to_date, limit=100)
            pri_dashboard = publisher.zernio_client.get_analytics_dashboard(from_date=from_date, to_date=to_date)
            sec_analytics = publisher.zernio_secondary_client.get_analytics(
                from_date=from_date, to_date=to_date, limit=100
            )
            sec_dashboard = publisher.zernio_secondary_client.get_analytics_dashboard(
                from_date=from_date, to_date=to_date
            )

        accounts_info = {
            "primary": self._summarize_account_analytics(
                label="Primary Zernio (TikTok & Instagram)",
                platforms=PRIMARY_ZERNIO_PLATFORMS,
                analytics_res=pri_analytics,
                dashboard_res=pri_dashboard,
            ),
            "secondary": self._summarize_account_analytics(
                label="Secondary Zernio (YouTube & Facebook)",
                platforms=SECONDARY_ZERNIO_PLATFORMS,
                analytics_res=sec_analytics,
                dashboard_res=sec_dashboard,
            ),
        }

        pri_rows = _extract_zernio_analytics_rows(pri_analytics, pri_dashboard, PRIMARY_ZERNIO_PLATFORMS)
        sec_rows = _extract_zernio_analytics_rows(sec_analytics, sec_dashboard, SECONDARY_ZERNIO_PLATFORMS)

        post_lookup, published_items = self._build_sqlite_post_lookup()
        video_buckets: dict[str, dict[str, Any]] = {}
        bucket_meta: dict[str, dict[str, Any]] = {}

        def _find_unmatched_title_bucket(
            plat: str,
            row_title_norm: str,
            row_content_norm: str,
            row_published_at: str | None,
        ) -> str | None:
            if not row_title_norm and not row_content_norm:
                return None
            for cand_key, cand_bucket in video_buckets.items():
                if cand_bucket.get("matched_sqlite") or plat in cand_bucket["platforms"]:
                    continue
                meta = bucket_meta[cand_key]
                if not _timestamps_within_window(row_published_at, meta.get("published_at"), max_hours=48.0):
                    continue
                cand_title_norm = meta["norm_title"]
                cand_content_norm = meta["raw_content_norm"]
                if len(row_title_norm) >= 8 and row_title_norm == cand_title_norm:
                    return cand_key
                if cand_title_norm and _title_prefix_matches(cand_title_norm, row_content_norm):
                    return cand_key
                if row_title_norm and _title_prefix_matches(row_title_norm, cand_content_norm):
                    return cand_key
            return None

        def _ingest_rows(rows: list[dict[str, Any]]) -> None:
            for row in rows:
                plat = row["platform"]
                matched: PublishItem | None = None
                lookup_candidates = [
                    row.get("platform_post_id") or "",
                    row.get("post_id") or "",
                    row.get("late_post_id") or "",
                    row.get("analytics_id") or "",
                    *_normalize_post_url_aliases(row.get("platform_post_url")),
                ]
                for id_val in lookup_candidates:
                    if id_val and (plat, id_val) in post_lookup:
                        matched = post_lookup[(plat, id_val)]
                        break

                row_title = str(row.get("title") or "").strip()
                row_title_norm = _normalize_analytics_title(row_title)
                row_content_norm = _normalize_analytics_title(row.get("_raw_content") or row_title)

                if matched is not None:
                    v_key = f"clip:{matched.clip_id}"
                    title = matched.title or matched.caption or matched.clip_id
                    creator = matched.creator
                    game = matched.game
                    published_at = matched.published_at or matched.updated_at or row.get("published_at")
                    clip_id: str | None = matched.clip_id
                    is_matched = True
                else:
                    fallback_key = row["post_id"] or row["platform_post_id"] or row_title or plat
                    default_key = f"post:{fallback_key}"
                    existing_default = video_buckets.get(default_key)
                    if existing_default is not None and plat not in existing_default["platforms"]:
                        v_key = default_key
                    else:
                        merged_key = _find_unmatched_title_bucket(
                            plat,
                            row_title_norm,
                            row_content_norm,
                            row.get("published_at"),
                        )
                        v_key = merged_key or default_key
                    title = row_title or f"{plat.title()} Post {fallback_key[:8]}"
                    creator = None
                    game = None
                    published_at = row.get("published_at")
                    clip_id = None
                    is_matched = False

                bucket = video_buckets.setdefault(
                    v_key,
                    {
                        "key": v_key,
                        "clip_id": clip_id,
                        "title": title,
                        "creator": creator,
                        "game": game,
                        "published_at": published_at,
                        "matched_sqlite": is_matched,
                        "platforms": {},
                    },
                )
                meta = bucket_meta.setdefault(
                    v_key,
                    {
                        "norm_title": row_title_norm,
                        "raw_content_norm": row_content_norm,
                        "published_at": published_at,
                    },
                )
                if (
                    not is_matched
                    and row_title
                    and row_title_norm
                    and meta["norm_title"]
                    and len(row_title_norm) < len(meta["norm_title"])
                    and _title_prefix_matches(row_title_norm, meta["raw_content_norm"])
                ):
                    bucket["title"] = row_title
                    meta["norm_title"] = row_title_norm
                if not bucket["published_at"] and row.get("published_at"):
                    bucket["published_at"] = row.get("published_at")
                    meta["published_at"] = row.get("published_at")
                if plat not in bucket["platforms"]:
                    bucket["platforms"][plat] = {
                        "views": row["views"],
                        "impressions": row["impressions"],
                        "likes": row["likes"],
                        "comments": row["comments"],
                        "shares": row["shares"],
                        "post_url": row.get("platform_post_url"),
                        "status": "published",
                    }

        _ingest_rows(sec_rows)
        _ingest_rows(pri_rows)

        platform_summary: dict[str, dict[str, Any]] = {}
        for plat in DEFAULT_PUBLISH_PLATFORMS:
            acct_key = "secondary" if plat in SECONDARY_ZERNIO_PLATFORMS else "primary"
            acct_meta = accounts_info[acct_key]
            p_views = p_impressions = p_likes = p_comments = p_shares = p_count = 0
            for v_data in video_buckets.values():
                p_info = v_data["platforms"].get(plat)
                if p_info is not None:
                    p_count += 1
                    p_views += p_info["views"]
                    p_impressions += p_info["impressions"]
                    p_likes += p_info["likes"]
                    p_comments += p_info["comments"]
                    p_shares += p_info["shares"]
            platform_summary[plat] = {
                "platform": plat,
                "account": acct_key,
                "analytics_unavailable": acct_meta["analytics_unavailable"],
                "unavailable_reason": acct_meta["reason"] if acct_meta["analytics_unavailable"] else None,
                "posts_count": p_count,
                "views": p_views,
                "impressions": p_impressions,
                "likes": p_likes,
                "comments": p_comments,
                "shares": p_shares,
                "engagement_rate": _compute_engagement_rate(
                    views=p_views,
                    impressions=p_impressions,
                    likes=p_likes,
                    comments=p_comments,
                    shares=p_shares,
                ),
            }

        videos_out: list[dict[str, Any]] = []
        for bucket in video_buckets.values():
            v_views = sum(p["views"] for p in bucket["platforms"].values())
            v_impressions = sum(p["impressions"] for p in bucket["platforms"].values())
            v_likes = sum(p["likes"] for p in bucket["platforms"].values())
            v_comments = sum(p["comments"] for p in bucket["platforms"].values())
            v_shares = sum(p["shares"] for p in bucket["platforms"].values())
            videos_out.append(
                {
                    **bucket,
                    "totals": {
                        "views": v_views,
                        "impressions": v_impressions,
                        "likes": v_likes,
                        "comments": v_comments,
                        "shares": v_shares,
                        "engagement_rate": _compute_engagement_rate(
                            views=v_views,
                            impressions=v_impressions,
                            likes=v_likes,
                            comments=v_comments,
                            shares=v_shares,
                        ),
                    },
                }
            )

        videos_out.sort(
            key=lambda item: (
                -item["totals"]["views"],
                -(item["totals"]["likes"] + item["totals"]["comments"] + item["totals"]["shares"]),
                item.get("published_at") or "",
            )
        )

        total_views = sum(p["views"] for p in platform_summary.values())
        total_impressions = sum(p["impressions"] for p in platform_summary.values())
        total_likes = sum(p["likes"] for p in platform_summary.values())
        total_comments = sum(p["comments"] for p in platform_summary.values())
        total_shares = sum(p["shares"] for p in platform_summary.values())

        # Include dashboard-only totals fallback if an account returned aggregate totals without per-post items
        for acct_rows, dash in ((pri_rows, pri_dashboard), (sec_rows, sec_dashboard)):
            if not acct_rows and isinstance(dash.get("totals"), dict) and not dash.get("analytics_unavailable"):
                dtot = dash["totals"]
                total_views += _safe_metric_int(dtot.get("views"))
                total_impressions += _safe_metric_int(dtot.get("impressions"))
                total_likes += _safe_metric_int(dtot.get("likes"))
                total_comments += _safe_metric_int(dtot.get("comments"))
                total_shares += _safe_metric_int(dtot.get("shares"))

        published_count = len(videos_out) if videos_out else len(
            [item for item in published_items if item.status == "published"]
        )
        top_clip = None
        if videos_out:
            top = videos_out[0]
            top_clip = {
                "clip_id": top["clip_id"],
                "title": top["title"],
                "views": top["totals"]["views"],
                "likes": top["totals"]["likes"],
                "comments": top["totals"]["comments"],
                "shares": top["totals"]["shares"],
            }

        result = {
            "days": eff_days,
            "from_date": from_date,
            "to_date": to_date,
            "fetched_at": _utc_iso(),
            "cached": False,
            "accounts": accounts_info,
            "totals": {
                "views": total_views,
                "impressions": total_impressions,
                "likes": total_likes,
                "comments": total_comments,
                "shares": total_shares,
                "engagement_rate": _compute_engagement_rate(
                    views=total_views,
                    impressions=total_impressions,
                    likes=total_likes,
                    comments=total_comments,
                    shares=total_shares,
                ),
                "published_count": published_count,
                "top_clip": top_clip,
            },
            "platforms": platform_summary,
            "videos": videos_out,
        }

        with self._analytics_lock:
            self._analytics_cache[eff_days] = (time.monotonic(), dict(result))
        if videos_out:
            self.queue.save_analytics_snapshot(videos_out)

        return result

    def get_best_posting_times(
        self,
        *,
        days: int = 30,
        refresh: bool = False,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> dict[str, Any]:
        """Compute cross-platform normalized optimal posting hours from Zernio analytics."""
        analytics = self.get_analytics(days=days, refresh=refresh, now=now)
        videos = analytics.get("videos")
        if not isinstance(videos, list):
            videos = self._get_cached_analytics_videos()
        return compute_optimal_posting_hours(
            videos,
            min_samples=self.settings.SMART_SCHEDULER_MIN_SAMPLES,
            smart_scheduler_enabled=self.settings.SMART_SCHEDULER_ENABLED,
            local_tz=local_tz,
        )

    @staticmethod
    def _normalize_health_text_list(raw_values: Any) -> list[str]:
        if not isinstance(raw_values, list):
            if isinstance(raw_values, str) and raw_values.strip():
                return [raw_values.strip()]
            return []
        items: list[str] = []
        for entry in raw_values:
            text = ""
            if isinstance(entry, str):
                text = entry.strip()
            elif isinstance(entry, dict):
                text = str(
                    entry.get("message")
                    or entry.get("description")
                    or entry.get("issue")
                    or entry.get("recommendation")
                    or entry.get("action")
                    or entry.get("title")
                    or ""
                ).strip()
            if text and text not in items:
                items.append(text)
        return items

    def get_platform_health(
        self,
        *,
        refresh: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return 4-platform health cards merging Zernio /v1/accounts/health and SQLite alerts."""
        current_now = now if now is not None else datetime.now(timezone.utc)
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)

        remote_cached = False
        remote_snapshot: dict[str, Any] | None = None
        if not refresh:
            with self._health_lock:
                if self._health_cache is not None and (time.monotonic() - self._health_cache[0]) < 60.0:
                    remote_snapshot = dict(self._health_cache[1])
                    remote_cached = True

        if remote_snapshot is None:
            with MultiPlatformPublisher(settings=self.settings) as publisher:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    pri_future = pool.submit(publisher.zernio_client.get_accounts_health, timeout=15.0)
                    sec_future = pool.submit(publisher.zernio_secondary_client.get_accounts_health, timeout=15.0)
                    pri_health = pri_future.result()
                    sec_health = sec_future.result()
            remote_snapshot = {
                "fetched_at": _utc_iso(),
                "primary": pri_health,
                "secondary": sec_health,
            }
            with self._health_lock:
                self._health_cache = (time.monotonic(), dict(remote_snapshot))

        pri_health = remote_snapshot["primary"]
        sec_health = remote_snapshot["secondary"]

        pri_by_plat: dict[str, dict[str, Any]] = {}
        sec_by_plat: dict[str, dict[str, Any]] = {}
        for mapping, res in ((pri_by_plat, pri_health), (sec_by_plat, sec_health)):
            for acct in res.get("accounts") or []:
                if isinstance(acct, dict) and acct.get("platform"):
                    mapping.setdefault(str(acct["platform"]).strip().lower(), acct)

        pub_state = self.get_publisher_state(now=current_now)
        paused_plats = {
            part.strip().lower()
            for part in str(pub_state.paused_platform or "").split(",")
            if part.strip()
        }
        throttled_plats = {
            part.strip().lower()
            for part in str(pub_state.throttled_by_platform or "").split(",")
            if part.strip()
        }
        unresolved_items = self.queue.list_unresolved_error_items(limit=40)

        platform_cards: dict[str, dict[str, Any]] = {}
        for plat in DEFAULT_PUBLISH_PLATFORMS:
            is_secondary = plat in SECONDARY_ZERNIO_PLATFORMS
            acct_key = "secondary" if is_secondary else "primary"
            acct_res = sec_health if is_secondary else pri_health
            acct = (sec_by_plat if is_secondary else pri_by_plat).get(plat)
            if acct is None:
                acct = (pri_by_plat if is_secondary else sec_by_plat).get(plat)

            issues: list[str] = []
            recommendations: list[str] = []

            def _add_issue(msg: str | None) -> None:
                cleaned = str(msg or "").strip()
                if cleaned and cleaned not in issues:
                    issues.append(cleaned)

            def _add_rec(msg: str | None) -> None:
                cleaned = str(msg or "").strip()
                if cleaned and cleaned not in recommendations:
                    recommendations.append(cleaned)

            if acct is not None:
                raw_z_status = str(acct.get("status") or "healthy").strip().lower()
                for item in self._normalize_health_text_list(acct.get("issues")):
                    _add_issue(item)
                for field_label, key_name in (
                    ("Disconnected", "disconnectReason"),
                    ("Provider Error", "providerError"),
                    ("Publishing Restriction", "publishingRestriction"),
                    ("Messaging Restriction", "messagingRestriction"),
                ):
                    raw_val = acct.get(key_name)
                    if raw_val:
                        _add_issue(f"{field_label}: {raw_val}")
                for rec in self._normalize_health_text_list(acct.get("recommendations")):
                    _add_rec(rec)

                token_valid = acct.get("tokenValid")
                token_expires_at = acct.get("tokenExpiresAt")
                needs_reconnect = bool(acct.get("needsReconnect"))
                can_post = acct.get("canPost")
                raw_ts = acct.get("tokenStatus")
                if isinstance(raw_ts, dict):
                    if raw_ts.get("valid") is False:
                        token_status = "invalid"
                    elif raw_ts.get("status"):
                        token_status = str(raw_ts["status"]).strip().lower()
                    else:
                        token_status = "valid" if token_valid is not False else "invalid"
                elif isinstance(raw_ts, str) and raw_ts.strip():
                    token_status = raw_ts.strip().lower()
                elif needs_reconnect or token_valid is False:
                    token_status = "invalid"
                elif token_valid is True:
                    token_status = "valid"
                else:
                    token_status = "unknown"

                if needs_reconnect or token_valid is False:
                    _add_rec("Reconnect this channel in Zernio to restore OAuth publishing.")
                if can_post is False and not issues:
                    _add_issue("Channel cannot currently post according to Zernio health check.")

                username = acct.get("username") or acct.get("displayName")
                display_name = acct.get("displayName") or acct.get("username")
                account_id = acct.get("accountId") or acct.get("id")
            else:
                raw_z_status = "warning"
                token_valid = None
                token_expires_at = None
                needs_reconnect = False
                can_post = None
                token_status = "unknown"
                username = None
                display_name = None
                account_id = None
                if acct_res.get("health_unavailable"):
                    _add_issue(str(acct_res.get("reason") or "Zernio health check unavailable."))
                else:
                    _add_issue(f"No connected {plat} channel returned by Zernio.")
                    _add_rec(f"Verify your {plat} channel connection in Zernio.")

            local_paused = False
            local_pause_kind: str | None = None
            if pub_state.publish_paused and (plat in paused_plats or not paused_plats):
                local_paused = True
                local_pause_kind = pub_state.pause_kind or "quota"
                pause_prefix = (
                    "Publishing Paused (Account Restricted)"
                    if local_pause_kind == "account_restricted"
                    else "Publishing Paused (Quota)"
                )
                _add_issue(f"{pause_prefix}: {pub_state.pause_reason or 'Check queue banner'}")
                _add_rec(
                    "Resolve platform restriction before clicking Resume Publishing."
                    if local_pause_kind == "account_restricted"
                    else "Wait for quota reset or click Resume Publishing once cleared."
                )

            if (
                plat in throttled_plats
                and pub_state.publish_max_per_day > 0
                and pub_state.effective_daily_cap < pub_state.publish_max_per_day
            ):
                _add_issue(
                    f"Adaptive Daily Cap ({pub_state.effective_daily_cap}/{pub_state.publish_max_per_day}/day): "
                    f"{pub_state.throttle_reason or 'Platform safety throttle active'}"
                )

            recent_errors: list[dict[str, Any]] = []
            has_terminal_local_error = False
            has_retry_local_error = False
            seen_err_msgs: set[str] = set()
            for q_item in unresolved_items:
                pr = q_item.platform_results or {}
                plat_res = pr.get(plat)
                err_msg = ""
                if isinstance(plat_res, dict) and plat_res.get("status") == "failed":
                    err_msg = str(plat_res.get("error") or q_item.last_error or "").strip()
                elif not pr and q_item.last_error:
                    targets = [p.strip().lower() for p in (q_item.platforms or []) if p.strip()]
                    if not targets or plat in targets:
                        err_msg = str(q_item.last_error).strip()
                if not err_msg:
                    continue

                halt_kind = classify_publish_halt_error(err_msg)
                if q_item.status == "failed" or halt_kind == "account_restricted":
                    has_terminal_local_error = True
                else:
                    has_retry_local_error = True

                if err_msg not in seen_err_msgs and len(recent_errors) < 3:
                    seen_err_msgs.add(err_msg)
                    recent_errors.append(
                        {
                            "clip_id": q_item.clip_id,
                            "job_id": q_item.job_id,
                            "status": q_item.status,
                            "error": err_msg,
                            "updated_at": q_item.updated_at,
                        }
                    )
                    _add_issue(f"Queue {q_item.status} ({q_item.clip_id}): {err_msg}")

            severe_remote = (
                raw_z_status in {"error", "disconnected", "critical", "unhealthy"}
                or needs_reconnect
                or token_valid is False
                or token_status == "invalid"
                or can_post is False
                or int(acct_res.get("status_code") or 200) in {401, 403}
                or (acct is not None and bool(acct.get("disconnectReason") or acct.get("publishingRestriction")))
            )
            severe_local = (local_pause_kind == "account_restricted") or has_terminal_local_error

            if severe_remote or severe_local:
                norm_status = "error"
            elif (
                raw_z_status == "warning"
                or acct is None
                or local_paused
                or has_retry_local_error
                or token_status == "expiring"
                or bool(issues)
            ):
                norm_status = "warning"
            else:
                norm_status = "healthy"

            platform_cards[plat] = {
                "platform": plat,
                "account": acct_key,
                "provider": acct_res.get("provider") or ("zernio_2" if is_secondary else "zernio"),
                "accountId": account_id,
                "username": username,
                "displayName": display_name,
                "status": norm_status,
                "tokenStatus": token_status,
                "tokenValid": token_valid,
                "tokenExpiresAt": token_expires_at,
                "needsReconnect": needs_reconnect,
                "canPost": can_post,
                "paused": local_paused,
                "pauseKind": local_pause_kind,
                "issues": issues,
                "recommendations": recommendations,
                "recentErrors": recent_errors,
            }

        summary_counts = {
            "total": len(DEFAULT_PUBLISH_PLATFORMS),
            "healthy": sum(1 for c in platform_cards.values() if c["status"] == "healthy"),
            "warning": sum(1 for c in platform_cards.values() if c["status"] == "warning"),
            "error": sum(1 for c in platform_cards.values() if c["status"] == "error"),
            "needsReconnect": sum(1 for c in platform_cards.values() if c["needsReconnect"]),
        }

        return {
            "fetched_at": remote_snapshot["fetched_at"],
            "cached": remote_cached,
            "summary": summary_counts,
            "platforms": platform_cards,
        }
