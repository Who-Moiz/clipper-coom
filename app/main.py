"""FastAPI application serving the pipeline API, media clips, and dashboard UI."""

from __future__ import annotations

import hmac
import mimetypes
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.models import (
    PipelineJobStatus,
    PipelineRequest,
    PublisherState,
    PublishItem,
    SourceQueueItem,
    SourceQueueSubmitRequest,
)
from app.publisher import PublishRetryConflictError
from app.render import make_windows_safe_name, probe_qsv_support
from app.service import PipelineService, PublishForceError

STATIC_DIR = Path(__file__).resolve().parent / "static"


class QueueProcessRequest(BaseModel):
    """Optional parameters for processing one due clip from the publish queue."""

    max_items: int = 1
    dry_run: bool | None = None


def _get_service(request: Request) -> PipelineService:
    return request.app.state.service


def _validate_source_input(source: str, settings: Settings) -> str:
    """Validate that *source* is an HTTP(S) URL or a local file inside TEMP_DIR/uploads."""
    cleaned = str(source or "").strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Source URL or local path cannot be empty")
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme in {"http", "https"}:
        if not parsed.netloc:
            raise HTTPException(status_code=400, detail="Invalid HTTP(S) URL: missing host")
        return cleaned
    if scheme and not (len(scheme) == 1 and scheme.isalpha() and len(cleaned) >= 2 and cleaned[1] == ":"):
        raise HTTPException(status_code=400, detail=f"Unsupported source URL scheme '{scheme}'")

    resolved = Path(cleaned).expanduser().resolve()
    allowed_roots = (
        settings.TEMP_DIR.resolve(),
        (settings.TEMP_DIR / "uploads").resolve(),
    )
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(
            status_code=400,
            detail="Local source paths must reside inside configured TEMP_DIR or TEMP_DIR/uploads",
        )
    return str(resolved)


def create_app(
    settings: Settings | None = None,
    service: PipelineService | None = None,
    *,
    scheduler_interval_seconds: float = 60.0,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if getattr(app_instance.state, "service", None) is None:
            app_instance.state.service = PipelineService(resolved_settings)
        svc = app_instance.state.service
        svc.start_background_workers(scheduler_interval_seconds=scheduler_interval_seconds)
        try:
            yield
        finally:
            svc.stop_background_workers()

    application = FastAPI(
        title="Clipper Coom",
        version="0.1.0",
        description="Clipper Coom — Autonomous long-form video to 9:16 vertical shorts pipeline and Zernio publisher",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.service = service or PipelineService(resolved_settings)

    @application.middleware("http")
    async def enforce_admin_token(request: Request, call_next: Any) -> Response:
        svc = getattr(request.app.state, "service", None)
        configured_token = (
            svc.settings.ADMIN_TOKEN.strip()
            if svc is not None
            else resolved_settings.ADMIN_TOKEN.strip()
        )
        if (
            configured_token
            and request.method in {"POST", "PUT", "PATCH", "DELETE"}
            and request.url.path.startswith("/api/")
        ):
            auth_header = str(request.headers.get("authorization") or "").strip()
            bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
            x_admin = str(request.headers.get("x-admin-token") or "").strip()
            presented = bearer or x_admin
            if not presented or not hmac.compare_digest(
                presented.encode("utf-8"),
                configured_token.encode("utf-8"),
            ):
                return JSONResponse(status_code=401, content={"detail": "Unauthorized: admin token required"})
        return await call_next(request)

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    @application.get("/shorts", include_in_schema=False)
    @application.get("/published", include_in_schema=False)
    @application.get("/analytics", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Dashboard UI not found")
        return FileResponse(index_path, media_type="text/html")

    @application.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @application.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        svc = _get_service(request)
        cfg = svc.settings
        ffmpeg_ok = shutil.which(cfg.FFMPEG_BIN) is not None
        ytdlp_ok = shutil.which(cfg.YTDLP_BIN) is not None
        qsv_ok = probe_qsv_support(cfg.FFMPEG_BIN) if ffmpeg_ok else False
        return {
            "status": "ok",
            "dry_run": cfg.DRY_RUN,
            "prefer_qsv": cfg.PREFER_QSV,
            "qsv_available": qsv_ok,
            "ffmpeg_available": ffmpeg_ok,
            "ytdlp_available": ytdlp_ok,
        }

    @application.get("/api/config")
    def config_summary(request: Request) -> dict[str, Any]:
        svc = _get_service(request)
        cfg = svc.settings
        qsv_ok = probe_qsv_support(cfg.FFMPEG_BIN) if shutil.which(cfg.FFMPEG_BIN) else False
        return {
            "dry_run": cfg.DRY_RUN,
            "prefer_qsv": cfg.PREFER_QSV,
            "qsv_available": qsv_ok,
            "min_clip_seconds": cfg.MIN_CLIP_SECONDS,
            "max_clip_seconds": cfg.MAX_CLIP_SECONDS,
            "target_width": cfg.TARGET_WIDTH,
            "target_height": cfg.TARGET_HEIGHT,
            "delete_after_publish": cfg.DELETE_AFTER_PUBLISH,
            "publish_max_per_day": cfg.PUBLISH_MAX_PER_DAY,
            "publish_min_delay_minutes": cfg.PUBLISH_MIN_DELAY_MINUTES,
            "publish_max_delay_minutes": cfg.PUBLISH_MAX_DELAY_MINUTES,
            "smart_scheduler_enabled": cfg.SMART_SCHEDULER_ENABLED,
            "llm_primary_provider": cfg.LLM_PRIMARY_PROVIDER,
            "zernio_api_url": cfg.ZERNIO_API_URL,
            "has_groq_key": bool(cfg.GROQ_API_KEY.strip()),
            "has_gemini_key": bool(cfg.GEMINI_API_KEY.strip()),
            "has_zernio_key": bool(cfg.ZERNIO_API_KEY.strip()),
            "has_zernio_key_2": bool(cfg.ZERNIO_API_KEY_2.strip()),
            "data_dir": str(cfg.DATA_DIR),
            "output_dir": str(cfg.OUTPUT_DIR),
        }

    @application.post("/api/upload")
    async def upload_video(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        svc = _get_service(request)
        upload_dir = svc.settings.TEMP_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        raw_name = Path(file.filename or "upload.mp4").name
        suffix = Path(raw_name).suffix[:12]
        safe_stem = make_windows_safe_name(Path(raw_name).stem, max_len=48, fallback="upload")
        safe_name = f"{safe_stem}{suffix or '.mp4'}"
        dest = upload_dir / f"{uuid4().hex[:8]}_{safe_name}"

        max_bytes = max(1, int(svc.settings.UPLOAD_MAX_BYTES))
        size_bytes = 0
        try:
            with dest.open("wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size_bytes += len(chunk)
                    if size_bytes > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds maximum allowed size of {max_bytes} bytes",
                        )
                    handle.write(chunk)
        except Exception:
            dest.unlink(missing_ok=True)
            raise

        return {
            "source": str(dest),
            "filename": safe_name,
            "size_bytes": size_bytes,
        }

    @application.post("/api/jobs", response_model=PipelineJobStatus, status_code=202)
    def submit_job(
        payload: PipelineRequest,
        background_tasks: BackgroundTasks,
        request: Request,
    ) -> PipelineJobStatus:
        svc = _get_service(request)
        validated_source = _validate_source_input(payload.source, svc.settings)
        validated_payload = payload.model_copy(update={"source": validated_source})
        try:
            job = svc.create_job(validated_payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        background_tasks.add_task(svc.run_job, job.job_id)
        return job

    @application.get("/api/jobs", response_model=list[PipelineJobStatus])
    def list_jobs(request: Request) -> list[PipelineJobStatus]:
        return _get_service(request).list_jobs()

    @application.get("/api/jobs/{job_id}", response_model=PipelineJobStatus)
    def get_job(job_id: str, request: Request) -> PipelineJobStatus:
        job = _get_service(request).get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return job

    @application.get("/api/clips")
    def list_clips(
        request: Request,
        include_published: bool = Query(default=False),
    ) -> list[dict[str, Any]]:
        return _get_service(request).list_clips(include_published=include_published)

    @application.get("/api/clips/count")
    def count_clips(
        request: Request,
        include_published: bool = Query(default=False),
    ) -> dict[str, int]:
        return {"count": _get_service(request).count_clips(include_published=include_published)}

    @application.get("/api/source-queue", response_model=list[SourceQueueItem])
    def list_source_queue(
        request: Request,
        limit: int = Query(default=200, ge=1, le=500),
    ) -> list[SourceQueueItem]:
        return _get_service(request).list_source_queue(limit=limit)

    @application.post("/api/source-queue", response_model=list[SourceQueueItem], status_code=202)
    def enqueue_source_links(
        payload: SourceQueueSubmitRequest,
        request: Request,
    ) -> list[SourceQueueItem]:
        svc = _get_service(request)
        validated_urls = [_validate_source_input(url, svc.settings) for url in payload.urls]
        validated_payload = payload.model_copy(update={"urls": validated_urls})
        return svc.enqueue_source_links(validated_payload)

    @application.post("/api/source-queue/clear-finished")
    @application.delete("/api/source-queue/finished")
    def clear_finished_source_queue(request: Request) -> dict[str, int]:
        svc = _get_service(request)
        cleared = svc.clear_finished_source_queue()
        remaining = len(svc.list_source_queue())
        return {"cleared": cleared, "remaining": remaining}

    @application.get("/clips/{asset_path:path}")
    def serve_clip_asset(asset_path: str, request: Request) -> FileResponse:
        svc = _get_service(request)
        output_root = svc.settings.OUTPUT_DIR.resolve()
        candidate = (output_root / asset_path).resolve()
        if not candidate.is_relative_to(output_root):
            raise HTTPException(status_code=403, detail="Invalid media path")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"Clip asset '{asset_path}' not found")

        media_type, _ = mimetypes.guess_type(str(candidate))
        return FileResponse(candidate, media_type=media_type or "application/octet-stream")

    @application.get("/api/queue", response_model=list[PublishItem])
    def list_queue(
        request: Request,
        response: Response,
        limit: int = Query(default=100, ge=1, le=500),
        status: str | None = Query(default=None),
        active_only: bool = Query(default=False),
    ) -> list[PublishItem]:
        svc = _get_service(request)
        items = svc.list_queue(limit=limit, status=status, active_only=active_only)
        response.headers["X-Total-Count"] = str(svc.count_queue(status=status, active_only=active_only))
        return items

    @application.get("/api/published", response_model=list[PublishItem])
    def list_published(
        request: Request,
        include_dry_run: bool = Query(default=False),
        limit: int = Query(default=200, ge=1, le=500),
    ) -> list[PublishItem]:
        return _get_service(request).list_published(include_dry_run=include_dry_run, limit=limit)

    @application.get("/api/analytics")
    def get_analytics(
        request: Request,
        days: int = Query(default=30, ge=1, le=365),
        refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        return _get_service(request).get_analytics(days=days, refresh=refresh)

    @application.get("/api/analytics/best-times")
    def get_analytics_best_times(
        request: Request,
        days: int = Query(default=30, ge=1, le=365),
        refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        return _get_service(request).get_best_posting_times(days=days, refresh=refresh)

    @application.get("/api/platform-health")
    def get_platform_health(
        request: Request,
        refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        return _get_service(request).get_platform_health(refresh=refresh)

    @application.get("/api/queue/state", response_model=PublisherState)
    def get_queue_state(request: Request) -> PublisherState:
        return _get_service(request).get_publisher_state()

    @application.post("/api/queue/resume", response_model=PublisherState)
    def resume_queue(request: Request) -> PublisherState:
        return _get_service(request).resume_publishing()

    @application.post("/api/queue/reset-adaptive-cap", response_model=PublisherState)
    def reset_adaptive_cap(request: Request) -> PublisherState:
        return _get_service(request).reset_adaptive_cap()

    @application.post("/api/queue/process")
    def process_queue(
        request: Request,
        max_items: int = Query(default=1, ge=1, le=100),
        dry_run: bool | None = Query(default=None),
        payload: QueueProcessRequest | None = None,
    ) -> dict[str, Any]:
        eff_max = payload.max_items if payload is not None else max_items
        eff_dry = payload.dry_run if (payload is not None and payload.dry_run is not None) else dry_run
        processed, effective_dry_run = _get_service(request).process_queue(
            max_items=eff_max,
            dry_run=eff_dry,
        )
        return {
            "count": len(processed),
            "dry_run": effective_dry_run,
            "processed": [item.model_dump() for item in processed],
        }

    @application.post("/api/queue/force-publish-next")
    def force_publish_next(
        request: Request,
        dry_run: bool | None = Query(default=None),
        payload: QueueProcessRequest | None = None,
    ) -> dict[str, Any]:
        eff_dry = payload.dry_run if (payload is not None and payload.dry_run is not None) else dry_run
        try:
            processed, effective_dry_run, state = _get_service(request).force_publish_next(dry_run=eff_dry)
        except PublishForceError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        return {
            "count": len(processed),
            "dry_run": effective_dry_run,
            "processed": [item.model_dump() for item in processed],
            "item": processed[0].model_dump() if processed else None,
            "state": state.model_dump(),
        }

    @application.post("/api/queue/{job_id}/retry", response_model=PublishItem)
    def retry_queue_item(job_id: str, request: Request) -> PublishItem:
        try:
            updated = _get_service(request).retry_queue_item(job_id)
        except PublishRetryConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Publish item '{job_id}' not found")
        return updated

    @application.post("/api/queue/{job_id}/approve", response_model=PublishItem)
    def approve_queue_item(job_id: str, request: Request) -> PublishItem:
        try:
            updated = _get_service(request).approve_queue_item(job_id)
        except PublishRetryConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Publish item '{job_id}' not found")
        return updated

    @application.post("/api/queue/{job_id}/reject", response_model=PublishItem)
    def reject_queue_item(job_id: str, request: Request) -> PublishItem:
        try:
            updated = _get_service(request).reject_queue_item(job_id)
        except PublishRetryConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Publish item '{job_id}' not found")
        return updated

    @application.post("/api/queue/audit-safety")
    def audit_queue_safety(request: Request) -> dict[str, Any]:
        return _get_service(request).audit_pending_safety()

    return application


app = create_app()
