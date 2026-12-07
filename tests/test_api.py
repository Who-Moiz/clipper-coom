"""Tests for FastAPI endpoints, pipeline service orchestration, media serving, and dashboard assets."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models import (
    ClipCandidate,
    FramingBox,
    FramingDecision,
    PipelineJobStatus,
    PipelineRequest,
    RenderResult,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)
from app.pipeline.ingest import AudioIngestResult


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        DRY_RUN=True,
        PREFER_QSV=False,
        GROQ_API_KEY="",
        GEMINI_API_KEY="",
        ZERNIO_API_KEY="",
        ZERNIO_API_KEY_2="",
        ZERNIO_TIKTOK_ID="",
        ZERNIO_INSTAGRAM_ID="",
        ZERNIO_YOUTUBE_ID="",
        ZERNIO_FACEBOOK_ID="",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )


def _create_synthetic_video(target: Path, duration: float = 16.5) -> None:
    """Generate a real 1280x720 MP4 with audio + corner cam region using FFmpeg."""
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=1280x720:rate=30:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-shortest",
        str(target),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"FFmpeg synthetic fixture failed: {proc.stderr}"


def test_dashboard_and_static_assets(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "Clipper Coom" in index_resp.text
        assert "daily-cap-badge" in index_resp.text
        assert "Optimal Posting Times" in index_resp.text
        assert "/static/app.js" in index_resp.text
        assert "/static/styles.css" in index_resp.text

        html_text = index_resp.text
        dash_start = html_text.index('id="view-dashboard"')
        shorts_start = html_text.index('id="view-shorts"')
        published_start = html_text.index('id="view-published"')
        dashboard_section = html_text[dash_start:shorts_start]
        shorts_section = html_text[shorts_start:published_start]

        # Dashboard retains core workflow panels while Generated 9:16 Shorts lives exclusively on /shorts
        assert "platform-health-section" in dashboard_section
        assert "platform-health-grid" in dashboard_section
        assert "refresh-platform-health-btn" in dashboard_section
        assert "New Clipping Pipeline" in dashboard_section
        assert "source-queue-section" in dashboard_section
        assert "active-job-logs" in dashboard_section
        assert "Zernio Publish Queue (Pending Only)" in dashboard_section
        assert 'id="clips-grid"' not in dashboard_section
        assert "Generated 9:16 Shorts" not in dashboard_section

        assert 'id="nav-shorts"' in html_text
        assert 'id="shorts-nav-badge"' in html_text
        assert "Generated Shorts" in html_text
        assert "Generated 9:16 Shorts" in shorts_section
        assert 'id="clips-grid"' in shorts_section
        assert 'id="clips-count"' in shorts_section
        assert 'id="refresh-clips-btn"' in shorts_section

        shorts_page = client.get("/shorts")
        assert shorts_page.status_code == 200
        assert "Generated 9:16 Shorts" in shorts_page.text

        published_page = client.get("/published")
        assert published_page.status_code == 200
        assert "Published History" in published_page.text

        analytics_page = client.get("/analytics")
        assert analytics_page.status_code == 200
        assert "4-Platform Analytics" in analytics_page.text

        manifest_resp = client.get("/static/manifest.json")
        assert manifest_resp.status_code == 200
        manifest_data = manifest_resp.json()
        assert manifest_data["name"] == "Clipper Coom"
        assert manifest_data["short_name"] == "Clipper Coom"
        assert manifest_data["display"] == "standalone"

        icon_resp = client.get("/static/icon.svg")
        assert icon_resp.status_code == 200

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert ".clip-card" in css_resp.text
        assert ".source-queue-row.is-selected" in css_resp.text
        assert ".source-job-pill" in css_resp.text
        assert "#09090b" in css_resp.text
        assert ".health-grid" in css_resp.text
        assert ".queue-priority-row" in css_resp.text
        assert "prefers-reduced-motion" in css_resp.text
        for neon_hex in ("#22d3ee", "#67e8f9", "#7c3aed", "#6ee7b7", "#17122b"):
            assert neon_hex not in css_resp.text
            assert neon_hex not in index_resp.text

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "/api/jobs" in js_resp.text
        assert "/api/clips/count" in js_resp.text
        assert "/api/platform-health" in js_resp.text
        assert "/api/analytics/best-times" in js_resp.text
        assert "/api/source-queue/clear-finished" in js_resp.text
        assert "selectJobById" in js_resp.text
        assert "loadShortsCount" in js_resp.text
        assert "loadPlatformHealth" in js_resp.text
        assert "queue-priority-row" in js_resp.text
        assert "score-pill" in js_resp.text
        assert 'state.route === "shorts" ? loadClips() : loadShortsCount()' in js_resp.text
        for neon_hex in ("#22d3ee", "#67e8f9", "#7c3aed", "#6ee7b7", "#17122b"):
            assert neon_hex not in js_resp.text
        assert "clear-finished-sources-btn" in index_resp.text
        assert "force-publish-btn" in index_resp.text
        assert "adaptive-cap-badge" in index_resp.text
        assert "reset-adaptive-cap-btn" in index_resp.text
        assert "/api/queue/force-publish-next" in js_resp.text
        assert "/api/queue/reset-adaptive-cap" in js_resp.text
        assert "updateForcePublishButton" in js_resp.text
        assert ".btn-warn" in css_resp.text

        favicon_resp = client.get("/favicon.ico")
        assert favicon_resp.status_code == 204


def test_health_and_config_do_not_expose_secrets(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path).model_copy(
        update={
            "GROQ_API_KEY": "gsk_secret_value",
            "GEMINI_API_KEY": "gem_secret_value",
            "ZERNIO_API_KEY": "zernio_secret_value",
            "ZERNIO_API_KEY_2": "zernio2_secret_value",
        }
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["dry_run"] is True
        assert h_data["ffmpeg_available"] is True
        assert isinstance(h_data["qsv_available"], bool)

        cfg = client.get("/api/config")
        assert cfg.status_code == 200
        c_text = cfg.text
        assert "gsk_secret_value" not in c_text
        assert "gem_secret_value" not in c_text
        assert "zernio_secret_value" not in c_text
        assert "zernio2_secret_value" not in c_text
        c_data = cfg.json()
        assert set(c_data.keys()) == {
            "dry_run",
            "prefer_qsv",
            "qsv_available",
            "min_clip_seconds",
            "max_clip_seconds",
            "target_width",
            "target_height",
            "delete_after_publish",
            "publish_max_per_day",
            "publish_min_delay_minutes",
            "publish_max_delay_minutes",
            "smart_scheduler_enabled",
            "llm_primary_provider",
            "zernio_api_url",
            "has_groq_key",
            "has_gemini_key",
            "has_zernio_key",
            "has_zernio_key_2",
            "data_dir",
            "output_dir",
        }
        assert c_data["publish_max_per_day"] == 14
        assert c_data["publish_min_delay_minutes"] == 90
        assert c_data["publish_max_delay_minutes"] == 140
        assert c_data["smart_scheduler_enabled"] is True
        assert c_data["llm_primary_provider"] == "groq"
        assert c_data["has_groq_key"] is True
        assert c_data["has_gemini_key"] is True
        assert c_data["has_zernio_key"] is True
        assert c_data["has_zernio_key_2"] is True
        assert c_data["delete_after_publish"] is True
        assert c_data["min_clip_seconds"] == 35.0
        assert c_data["max_clip_seconds"] == 120.0
        assert c_data["target_width"] == 1080
        assert c_data["target_height"] == 1920


def test_validation_404_and_path_traversal(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        bad_job = client.post("/api/jobs", json={"source": "   ", "max_clips": 2})
        assert bad_job.status_code == 422

        too_many = client.post("/api/jobs", json={"source": "video.mp4", "max_clips": 101})
        assert too_many.status_code == 422

        missing_job = client.get("/api/jobs/job_missing")
        assert missing_job.status_code == 404

        missing_retry = client.post("/api/queue/nonexistent_pub/retry")
        assert missing_retry.status_code == 404

        missing_clip = client.get("/clips/does_not_exist.mp4")
        assert missing_clip.status_code == 404

        traversal = client.get("/clips/%2e%2e/pyproject.toml")
        assert traversal.status_code in (403, 404)


def test_mocked_pipeline_lifecycle_and_queue_retry(tmp_path: Path, monkeypatch) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)

    def fake_ingest(source: str, work_dir: Path, *, settings: Settings | None = None) -> AudioIngestResult:
        audio = work_dir / "audio.mp3"
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"ID3dummy")
        return AudioIngestResult(
            source=source,
            is_remote=False,
            audio_path=audio,
            duration=65.0,
            title="Insane Clutch Stream",
            creator="StreamerPro",
            game="Valorant",
            metadata={"title": "Insane Clutch Stream", "creator": "StreamerPro", "game": "Valorant"},
        )

    def fake_transcribe(
        audio_path: Path, settings: Settings, client=None, *, warnings_out=None
    ) -> TranscriptResult:
        words = [
            TranscriptWord(word="Watch", start=1.0, end=1.4),
            TranscriptWord(word="this", start=1.5, end=1.8),
            TranscriptWord(word="clutch", start=1.9, end=2.5),
        ]
        return TranscriptResult(
            language="en",
            duration=65.0,
            text="Watch this clutch",
            segments=[TranscriptSegment(id=0, start=1.0, end=2.5, text="Watch this clutch", words=words)],
            words=words,
        )

    def fake_select(
        transcript, metadata, settings, max_clips=None, *, warnings_out=None
    ) -> list[ClipCandidate]:
        return [
            ClipCandidate(
                clip_id="clip_01",
                title="1v5 Ace Clutch",
                hook="Wait for the final shot!",
                start=0.0,
                end=42.0,
                duration=42.0,
                viral_score=95.5,
                reason="High energy clutch payoff",
                creator="StreamerPro",
                game="Valorant",
                tags=["valorant", "ace"],
            )
        ]

    def fake_download(source: str, start: float, end: float, output_path: Path, *, settings=None) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"rawmp4")
        return output_path

    def fake_framing(video_path: Path, sample_fps: float = 1.0) -> list[FramingDecision]:
        return [
            FramingDecision(
                start=0.0,
                end=22.0,
                mode="split_screen",
                face_box=FramingBox(x=20, y=20, width=280, height=210),
                confidence=0.92,
            )
        ]

    def fake_ass(words, clip_start, clip_end, output_ass_path: Path, framing_mode="split_screen") -> Path:
        output_ass_path.parent.mkdir(parents=True, exist_ok=True)
        output_ass_path.write_text("[Script Info]\nPlayResX: 1080\nPlayResY: 1920\n", encoding="utf-8")
        return output_ass_path

    def fake_render(
        input_path,
        output_path: Path,
        framing_decisions,
        ass_path=None,
        prefer_qsv=True,
        ffmpeg_bin="ffmpeg",
        *,
        clip_id=None,
        target_width=1080,
        target_height=1920,
        preview_dir=None,
        extract_previews=True,
    ) -> RenderResult:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"rendered-mp4-bytes")
        prev_dir = out.parent / "previews" / (clip_id or out.stem)
        prev_dir.mkdir(parents=True, exist_ok=True)
        frame1 = prev_dir / "frame_01.png"
        frame1.write_bytes(b"\x89PNG\r\n\x1a\n")
        return RenderResult(
            clip_id=clip_id or out.stem,
            output_path=str(out),
            ass_path=str(ass_path) if ass_path else None,
            width=target_width,
            height=target_height,
            duration=22.0,
            encoder_used="libx264",
            framing_mode="split_screen",
            preview_frames=[str(frame1)],
        )

    monkeypatch.setattr("app.service.ingest_audio", fake_ingest)
    monkeypatch.setattr("app.service.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("app.service.select_viral_clips", fake_select)
    monkeypatch.setattr("app.service.download_clip_section", fake_download)
    monkeypatch.setattr("app.service.analyze_framing", fake_framing)
    monkeypatch.setattr("app.service.generate_ass_subtitles", fake_ass)
    monkeypatch.setattr("app.service.render_vertical_clip", fake_render)

    with TestClient(app) as client:
        # Upload endpoint test
        upload_resp = client.post(
            "/api/upload",
            files={"file": ("sample.mp4", b"fake-video-content", "video/mp4")},
        )
        assert upload_resp.status_code == 200
        uploaded_source = upload_resp.json()["source"]
        assert Path(uploaded_source).is_file()

        # Submit pipeline job in Auto mode (max_clips=None)
        post_resp = client.post(
            "/api/jobs",
            json={"source": uploaded_source, "max_clips": None, "dry_run": True},
        )
        assert post_resp.status_code == 202
        job_id = post_resp.json()["job_id"]

        # Verify job completed
        job_resp = client.get(f"/api/jobs/{job_id}")
        assert job_resp.status_code == 200
        job_data = job_resp.json()
        assert job_data["status"] == "completed"
        assert len(job_data["candidates"]) == 1
        assert len(job_data["rendered_clips"]) == 1
        assert len(job_data["publish_jobs"]) == 1

        # Verify jobs list
        jobs_list = client.get("/api/jobs")
        assert jobs_list.status_code == 200
        assert any(j["job_id"] == job_id for j in jobs_list.json())

        # Verify clips listing and media routes
        clips_resp = client.get("/api/clips")
        assert clips_resp.status_code == 200
        clips = clips_resp.json()
        assert len(clips) == 1
        clip = clips[0]
        assert clip["creator"] == "StreamerPro"
        assert clip["game"] == "Valorant"
        assert clip["viral_score"] == 95.5
        assert client.get(clip["video_url"]).status_code == 200
        assert client.get(clip["preview_urls"][0]).status_code == 200

        # Verify queue listing and dry-run batch process
        queue_resp = client.get("/api/queue")
        assert queue_resp.status_code == 200
        q_items = queue_resp.json()
        assert len(q_items) == 1
        pub_job_id = q_items[0]["job_id"]
        assert q_items[0]["status"] == "pending"
        assert q_items[0]["title"] == "1v5 Ace Clutch"
        assert "Wait for the final shot!" in q_items[0]["description"]
        assert q_items[0]["platforms"] == ["youtube", "facebook", "tiktok", "instagram"]

        proc_resp = client.post("/api/queue/process")
        assert proc_resp.status_code == 200
        proc_data = proc_resp.json()
        assert proc_data["count"] == 1
        assert proc_data["dry_run"] is True
        assert proc_data["processed"][0]["status"] == "dry_run"
        for plat in ("youtube", "facebook", "tiktok", "instagram"):
            assert proc_data["processed"][0]["platform_results"][plat]["status"] == "dry_run"

        # Simulate failure then retry endpoint
        svc = app.state.service
        svc.queue.mark_failed_or_retry(pub_job_id, "transient error", retryable=False)
        failed_item = svc.queue.get(pub_job_id)
        assert failed_item is not None and failed_item.status == "failed"

        retry_resp = client.post(f"/api/queue/{pub_job_id}/retry")
        assert retry_resp.status_code == 200
        assert retry_resp.json()["status"] == "pending"

        reprocess_resp = client.post("/api/queue/process")
        assert reprocess_resp.status_code == 200
        assert reprocess_resp.json()["processed"][0]["status"] == "dry_run"


def test_real_ffmpeg_local_pipeline_dry_run(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    uploads_dir = settings.TEMP_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    video_path = uploads_dir / "input_vod.mp4"
    _create_synthetic_video(video_path, duration=38.0)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs",
            json={"source": str(video_path), "max_clips": None, "dry_run": True, "prefer_qsv": False},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        job_resp = client.get(f"/api/jobs/{job_id}")
        assert job_resp.status_code == 200
        job_data = job_resp.json()
        assert job_data["status"] == "completed", f"Job failed: {job_data.get('error')} | logs={job_data.get('logs')}"
        assert job_data["resolved_max_clips"] >= 1
        assert len(job_data["warnings"]) >= 2  # Missing Groq & Gemini keys surface warnings
        assert len(job_data["rendered_clips"]) == 1
        rendered = job_data["rendered_clips"][0]
        assert rendered["width"] == 1080
        assert rendered["height"] == 1920
        assert 35.0 <= rendered["duration"] <= 120.0

        clips = client.get("/api/clips").json()
        assert len(clips) == 1
        media_resp = client.get(clips[0]["video_url"])
        assert media_resp.status_code == 200
        assert len(media_resp.content) > 1000

        proc_resp = client.post("/api/queue/process")
        assert proc_resp.status_code == 200
        assert proc_resp.json()["count"] == 1
        assert proc_resp.json()["processed"][0]["status"] == "dry_run"


def test_auto_and_high_manual_clip_cap_requests(tmp_path: Path, monkeypatch) -> None:
    app = create_app(_make_settings(tmp_path))
    monkeypatch.setattr(app.state.service, "run_job", lambda job_id: app.state.service.get_job(job_id))
    with TestClient(app) as client:
        auto_resp = client.post("/api/jobs", json={"source": "https://example.com/vod.mp4", "max_clips": "auto"})
        assert auto_resp.status_code == 202
        assert auto_resp.json()["resolved_max_clips"] is None

        manual_50_resp = client.post("/api/jobs", json={"source": "https://example.com/vod.mp4", "max_clips": 50})
        assert manual_50_resp.status_code == 202
        assert manual_50_resp.json()["resolved_max_clips"] == 50

        manual_100_resp = client.post("/api/jobs", json={"source": "https://example.com/vod.mp4", "max_clips": 100})
        assert manual_100_resp.status_code == 202
        assert manual_100_resp.json()["resolved_max_clips"] == 100


def test_two_pass_youtube_subtitle_pipeline_and_pass2_fallback(tmp_path: Path, monkeypatch) -> None:
    settings = _make_settings(tmp_path).model_copy(update={"GROQ_API_KEY": "gsk_pass2_key"})
    app = create_app(settings)

    yt_words = [
        TranscriptWord(word="Bro", start=600.2, end=600.6),
        TranscriptWord(word="look", start=600.7, end=601.1),
        TranscriptWord(word="at", start=601.2, end=601.5),
        TranscriptWord(word="this!", start=601.6, end=602.1),
        TranscriptWord(word="Second", start=1800.2, end=1800.7),
        TranscriptWord(word="clip", start=1800.8, end=1801.3),
    ]
    yt_transcript = TranscriptResult(
        language="en",
        duration=21600.0,
        text="Bro look at this! Second clip",
        segments=[
            TranscriptSegment(id=0, start=600.0, end=645.0, text="Bro look at this!", words=yt_words[:4]),
            TranscriptSegment(id=1, start=1800.0, end=1845.0, text="Second clip", words=yt_words[4:]),
        ],
        words=yt_words,
    )

    def fake_yt_ingest(source: str, work_dir: Path, *, settings=None) -> AudioIngestResult:
        sub_file = work_dir / "ingest_subtitles.en.json3"
        sub_file.parent.mkdir(parents=True, exist_ok=True)
        sub_file.write_text("{}", encoding="utf-8")
        return AudioIngestResult(
            source=source,
            is_remote=True,
            audio_path=None,
            duration=21600.0,
            title="6h Live VOD",
            creator="IShowSpeed",
            game="Gaming",
            metadata={"title": "6h Live VOD", "creator": "IShowSpeed", "game": "Gaming"},
            subtitle_path=sub_file,
            transcript=yt_transcript,
            transcript_source="youtube_subtitles",
        )

    def forbid_full_vod_transcribe(*args, **kwargs):
        raise AssertionError("Full-VOD transcribe_audio must be skipped when YouTube subtitles exist")

    def fake_select(transcript, metadata, settings, max_clips=None, *, warnings_out=None):
        return [
            ClipCandidate(
                clip_id="clip_01",
                title="Clip One",
                hook="Bro look!",
                start=600.0,
                end=645.0,
                duration=45.0,
                viral_score=95.0,
                reason="Peak reaction",
                creator="IShowSpeed",
                game="Gaming",
                tags=["gaming"],
            ),
            ClipCandidate(
                clip_id="clip_02",
                title="Clip Two",
                hook="Second clip",
                start=1800.0,
                end=1845.0,
                duration=45.0,
                viral_score=90.0,
                reason="Second peak",
                creator="IShowSpeed",
                game="Gaming",
                tags=["gaming"],
            ),
        ]

    def fake_download(source, start, end, output_path: Path, *, settings=None) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"clip")
        return output_path

    def fake_framing(video_path: Path, sample_fps: float = 1.0):
        return [
            FramingDecision(
                start=0.0,
                end=45.0,
                mode="split_screen",
                face_box=FramingBox(x=0, y=0, width=320, height=240),
            )
        ]

    align_calls: list[tuple[float, float]] = []

    def fake_align_clip(
        clip_video_path,
        work_dir,
        settings,
        *,
        fallback_words,
        clip_start,
        clip_end,
        warnings_out=None,
    ):
        align_calls.append((clip_start, clip_end))
        if len(align_calls) == 1:
            return (
                [
                    TranscriptWord(word="Precise", start=0.1, end=0.5),
                    TranscriptWord(word="Groq", start=0.55, end=0.95),
                    TranscriptWord(word="sync!", start=1.0, end=1.4),
                ],
                0.0,
                clip_end - clip_start,
                "groq_whisper",
            )
        if warnings_out is not None:
            warnings_out.append("Pass 2 Groq alignment failed (HTTP 429); falling back to shifted YouTube captions.")
        return fallback_words, clip_start, clip_end, "youtube_subtitles"

    ass_recorded: list[tuple[float, float, list[str]]] = []

    def fake_ass(words, clip_start, clip_end, output_ass_path: Path, framing_mode="split_screen") -> Path:
        ass_recorded.append((clip_start, clip_end, [w.word for w in words]))
        output_ass_path.parent.mkdir(parents=True, exist_ok=True)
        output_ass_path.write_text("[Script Info]\n", encoding="utf-8")
        return output_ass_path

    def fake_render(input_path, output_path: Path, framing_decisions, ass_path=None, **kwargs) -> RenderResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mp4")
        return RenderResult(
            clip_id=kwargs.get("clip_id") or output_path.stem,
            output_path=str(output_path),
            ass_path=str(ass_path) if ass_path else None,
            width=1080,
            height=1920,
            duration=45.0,
            encoder_used="h264_qsv",
            framing_mode="split_screen",
            preview_frames=[],
        )

    monkeypatch.setattr("app.service.ingest_audio", fake_yt_ingest)
    monkeypatch.setattr("app.service.transcribe_audio", forbid_full_vod_transcribe)
    monkeypatch.setattr("app.service.select_viral_clips", fake_select)
    monkeypatch.setattr("app.service.download_clip_section", fake_download)
    monkeypatch.setattr("app.service.analyze_framing", fake_framing)
    monkeypatch.setattr("app.service.align_clip_with_groq", fake_align_clip)
    monkeypatch.setattr("app.service.generate_ass_subtitles", fake_ass)
    monkeypatch.setattr("app.service.render_vertical_clip", fake_render)

    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs",
            json={"source": "https://www.youtube.com/live/izXcd-bU72k", "max_clips": None},
        )
        assert resp.status_code == 202
        job_data = client.get(f"/api/jobs/{resp.json()['job_id']}").json()

    assert job_data["status"] == "completed"
    assert len(align_calls) == 2
    assert ass_recorded[0] == (0.0, 45.0, ["Precise", "Groq", "sync!"])
    assert ass_recorded[1][0] == 1800.0 and ass_recorded[1][1] == 1845.0
    assert any("HTTP 429" in w for w in job_data["warnings"])
    assert any("Pass 1: Parsed YouTube subtitles" in log for log in job_data["logs"])


def test_pending_vs_published_endpoints_and_quota_resume_endpoints(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path).model_copy(update={"DRY_RUN": False})
    app = create_app(settings)
    svc = app.state.service

    out_dir = settings.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    p_pending = out_dir / "pending.mp4"
    p_pending.write_bytes(b"pending")

    svc._save_job(
        PipelineJobStatus(
            job_id="job_views",
            source="https://youtube.com/watch?v=views",
            stage="queue",
            status="completed",
            dry_run=False,
            rendered_clips=[
                RenderResult(
                    clip_id="clip-pub",
                    output_path=str(out_dir / "pub.mp4"),
                    width=1080,
                    height=1920,
                    duration=40.0,
                    encoder_used="libx264",
                    framing_mode="split_screen",
                ),
                RenderResult(
                    clip_id="clip-pend",
                    output_path=str(p_pending),
                    width=1080,
                    height=1920,
                    duration=42.0,
                    encoder_used="libx264",
                    framing_mode="split_screen",
                ),
            ],
        )
    )

    pub_item = svc.queue.enqueue(
        clip_id="clip-pub",
        pipeline_job_id="job_views",
        video_path=str(out_dir / "pub.mp4"),
        title="Already Published Short",
        caption="Already Published Short",
        creator="StreamerA",
        game="Valorant",
        platforms=["youtube", "facebook", "tiktok", "instagram"],
        dry_run=False,
    )
    svc.queue.mark_succeeded(
        pub_item.job_id,
        external_post_id="zernio_2:yt1, zernio:tt1",
        dry_run=False,
        platform_results={
            "youtube": {"status": "published", "platform_post_id": "yt_1", "platform_post_url": "https://youtu.be/1"},
            "tiktok": {"status": "published", "platform_post_id": "tt_1"},
        },
    )

    dry_item = svc.queue.enqueue(
        clip_id="clip-dry-old",
        video_path=str(out_dir / "dry_old.mp4"),
        title="Old Dry Run",
        caption="Old Dry Run",
        platforms=["tiktok"],
        dry_run=True,
    )
    svc.queue.mark_succeeded(dry_item.job_id, external_post_id="dry_1", dry_run=True)

    svc.queue.enqueue(
        clip_id="clip-pend",
        pipeline_job_id="job_views",
        video_path=str(p_pending),
        title="Pending Short",
        caption="Pending Short",
        platforms=["youtube", "tiktok"],
        dry_run=False,
    )

    with TestClient(app) as client:
        # /api/clips hides published by default
        active_clips = client.get("/api/clips").json()
        assert [c["clip_id"] for c in active_clips] == ["clip-pend"]
        all_clips = client.get("/api/clips?include_published=true").json()
        assert {c["clip_id"] for c in all_clips} == {"clip-pub", "clip-pend"}

        # /api/queue?active_only=true hides BOTH published and dry_run items (front-page table)
        active_q = client.get("/api/queue?active_only=true").json()
        assert [q["clip_id"] for q in active_q] == ["clip-pend"]

        # /api/published returns published live items by default, or with dry_run on toggle
        pub_live = client.get("/api/published").json()
        assert [q["clip_id"] for q in pub_live] == ["clip-pub"]
        assert pub_live[0]["platform_results"]["youtube"]["platform_post_url"] == "https://youtu.be/1"

        pub_with_dry = client.get("/api/published?include_dry_run=true").json()
        assert {q["clip_id"] for q in pub_with_dry} == {"clip-pub", "clip-dry-old"}

        # Quota pause state & resume API
        svc.queue.pause_publishing(platform="youtube", reason="Daily quota limit reached")
        state_resp = client.get("/api/queue/state").json()
        assert state_resp["publish_paused"] is True
        assert state_resp["paused_platform"] == "youtube"

        resume_resp = client.post("/api/queue/resume")
        assert resume_resp.status_code == 200
        assert resume_resp.json()["publish_paused"] is False


def test_sequential_multi_link_source_queue_fifo_execution(tmp_path: Path, monkeypatch) -> None:
    app = create_app(_make_settings(tmp_path))
    svc = app.state.service

    execution_order: list[str] = []
    in_flight: list[str] = []

    def fake_run_job(job_id: str) -> PipelineJobStatus:
        job = svc.get_job(job_id)
        assert job is not None
        assert len(in_flight) == 0, "Sequential link worker must never run two links concurrently"
        in_flight.append(job.source)
        execution_order.append(job.source)
        svc._update_job(job_id, status="completed", stage="queue")
        in_flight.pop()
        return svc.get_job(job_id)  # type: ignore[return-value]

    monkeypatch.setattr(svc, "run_job", fake_run_job)

    with TestClient(app) as client:
        resp = client.post(
            "/api/source-queue",
            json={
                "urls": "https://youtube.com/watch?v=link1\nhttps://youtube.com/watch?v=link2\nhttps://youtube.com/watch?v=link3",
                "max_clips": "auto",
                "dry_run": True,
            },
        )
        assert resp.status_code == 202
        queued = resp.json()
        assert len(queued) == 3
        assert [q["position"] for q in queued] == [1, 2, 3]

        # Drain synchronously via process_next_source_link if background thread didn't finish first
        while svc.process_next_source_link() is not None:
            pass
        # Briefly wait if background thread currently had an item mid-execution
        import time

        for _ in range(40):
            items = client.get("/api/source-queue").json()
            if all(item["status"] == "completed" for item in items):
                break
            time.sleep(0.05)

        final_items = client.get("/api/source-queue").json()
        assert len(final_items) == 3
        assert all(item["status"] == "completed" for item in final_items)
        assert all(item["job_id"] for item in final_items)
        assert execution_order == [
            "https://youtube.com/watch?v=link1",
            "https://youtube.com/watch?v=link2",
            "https://youtube.com/watch?v=link3",
        ]


def test_dual_zernio_analytics_aggregation_cache_and_402_partial(tmp_path: Path, monkeypatch) -> None:
    import httpx

    from app.publisher import MultiPlatformPublisher, ZernioClient

    settings = _make_settings(tmp_path).model_copy(
        update={
            "DRY_RUN": False,
            "ZERNIO_API_KEY": "z_primary_key",
            "ZERNIO_API_KEY_2": "z_secondary_key",
            "ZERNIO_API_URL": "https://zernio.com/api/v1",
        }
    )
    app = create_app(settings)
    svc = app.state.service

    pub_item = svc.queue.enqueue(
        clip_id="clip-viral-analytics",
        video_path=str(settings.OUTPUT_DIR / "viral_analytics.mp4"),
        title="Insane 4-Plat Endgame",
        caption="Insane 4-Plat Endgame",
        creator="Shroud",
        game="Valorant",
        platforms=["youtube", "facebook", "tiktok", "instagram"],
        dry_run=False,
    )
    svc.queue.mark_succeeded(
        pub_item.job_id,
        external_post_id="zernio_2:post_sec_1, zernio:post_pri_1",
        dry_run=False,
        platform_results={
            "youtube": {
                "provider": "zernio_2",
                "status": "published",
                "post_id": "post_sec_1",
                "platform_post_id": "yt_100",
                "platform_post_url": "https://youtube.com/shorts/yt_100",
            },
            "facebook": {
                "provider": "zernio_2",
                "status": "published",
                "post_id": "post_sec_1",
                "platform_post_id": "fb_200",
                "platform_post_url": "https://facebook.com/reel/fb_200",
            },
            "tiktok": {
                "provider": "zernio",
                "status": "published",
                "post_id": "post_pri_1",
                "platform_post_id": "tt_300",
                "platform_post_url": "https://tiktok.com/@user/video/tt_300",
            },
            "instagram": {
                "provider": "zernio",
                "status": "published",
                "post_id": "post_pri_1",
                "platform_post_id": "ig_400",
                "platform_post_url": "https://instagram.com/reel/ig_400",
            },
        },
    )

    calls = {"pri": 0, "sec": 0, "pri_402": False}

    def _pri_handler(request: httpx.Request) -> httpx.Response:
        calls["pri"] += 1
        if calls["pri_402"]:
            return httpx.Response(402, json={"error": "Analytics add-on required"})
        if request.url.path.endswith("/analytics/dashboard"):
            return httpx.Response(200, json={"totals": {"views": 7000, "likes": 600, "comments": 50, "shares": 80}})
        return httpx.Response(
            200,
            json={
                "posts": [
                    {
                        "_id": "post_pri_1",
                        "platform": "tiktok",
                        "platformPostId": "tt_300",
                        "platformPostUrl": "https://tiktok.com/@user/video/tt_300",
                        "analytics": {"views": 5000, "likes": 450, "comments": 40, "shares": 60},
                    },
                    {
                        "_id": "post_pri_1",
                        "platform": "instagram",
                        "platformPostId": "ig_400",
                        "platformPostUrl": "https://instagram.com/reel/ig_400",
                        "analytics": {"views": 2000, "likes": 150, "comments": 10, "shares": 20},
                    },
                ]
            },
        )

    def _sec_handler(request: httpx.Request) -> httpx.Response:
        calls["sec"] += 1
        if request.url.path.endswith("/analytics/dashboard"):
            return httpx.Response(200, json={"totals": {"views": 3000, "likes": 250, "comments": 20, "shares": 30}})
        return httpx.Response(
            200,
            json={
                "posts": [
                    {
                        "_id": "post_sec_1",
                        "platform": "youtube",
                        "platformPostId": "yt_100",
                        "platformPostUrl": "https://youtube.com/shorts/yt_100",
                        "analytics": {"views": 2200, "likes": 200, "comments": 15, "shares": 22},
                    },
                    {
                        "_id": "post_sec_1",
                        "platform": "facebook",
                        "platformPostId": "fb_200",
                        "platformPostUrl": "https://facebook.com/reel/fb_200",
                        "analytics": {"views": 800, "likes": 50, "comments": 5, "shares": 8},
                    },
                ]
            },
        )

    def _make_pub(*a, **kw):
        return MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_pri_handler)),
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_sec_handler)),
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)

    with TestClient(app) as client:
        r1 = client.get("/api/analytics?days=30")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["cached"] is False
        assert d1["totals"]["views"] == 10000
        assert d1["totals"]["likes"] == 850
        assert d1["totals"]["comments"] == 70
        assert d1["totals"]["shares"] == 110
        assert d1["totals"]["published_count"] == 1
        assert d1["totals"]["top_clip"]["title"] == "Insane 4-Plat Endgame"

        assert d1["platforms"]["youtube"]["views"] == 2200
        assert d1["platforms"]["facebook"]["views"] == 800
        assert d1["platforms"]["tiktok"]["views"] == 5000
        assert d1["platforms"]["instagram"]["views"] == 2000

        assert len(d1["videos"]) == 1
        vid = d1["videos"][0]
        assert vid["clip_id"] == "clip-viral-analytics"
        assert vid["matched_sqlite"] is True
        assert vid["totals"]["views"] == 10000
        assert set(vid["platforms"].keys()) == {"youtube", "facebook", "tiktok", "instagram"}

        first_pri_calls = calls["pri"]
        first_sec_calls = calls["sec"]

        # Second call within 60s hits memory cache cleanly without extra Zernio requests
        r2 = client.get("/api/analytics?days=30")
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["cached"] is True
        assert calls["pri"] == first_pri_calls
        assert calls["sec"] == first_sec_calls

        # Explicit refresh=true + Primary 402 still shows Secondary YouTube/Facebook metrics cleanly
        calls["pri_402"] = True
        r3 = client.get("/api/analytics?days=30&refresh=true")
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["cached"] is False
        assert d3["accounts"]["primary"]["analytics_unavailable"] is True
        assert d3["accounts"]["primary"]["status_code"] == 402
        assert d3["accounts"]["secondary"]["analytics_unavailable"] is False
        assert d3["platforms"]["tiktok"]["analytics_unavailable"] is True
        assert d3["platforms"]["youtube"]["views"] == 2200
        assert d3["totals"]["views"] == 3000


def test_analytics_merges_latepostid_fb_urls_pagination_and_unmatched_tiktok_titles(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import httpx

    from app.publisher import MultiPlatformPublisher, ZernioClient

    settings = _make_settings(tmp_path).model_copy(
        update={
            "DRY_RUN": False,
            "ZERNIO_API_KEY": "z_primary_key",
            "ZERNIO_API_KEY_2": "z_secondary_key",
            "ZERNIO_API_URL": "https://zernio.com/api/v1",
        }
    )
    app = create_app(settings)
    svc = app.state.service

    # Real production pattern: POST /v1/posts returns latePostId in post_id while platform_post_id is None
    # for async platforms and watch/?v= for Facebook vs /reel/<id>/ in /v1/analytics.
    pub_item = svc.queue.enqueue(
        clip_id="clip-gta-merge",
        video_path=str(settings.OUTPUT_DIR / "gta_merge.mp4"),
        title="Speed Gets Called Out By Chat",
        caption="Speed Gets Called Out By Chat",
        creator="IShowSpeed",
        game="GTA 6",
        platforms=["youtube", "facebook", "tiktok", "instagram"],
        dry_run=False,
    )
    svc.queue.mark_succeeded(
        pub_item.job_id,
        external_post_id="zernio_2:late_sec_1, zernio:late_pri_1",
        dry_run=False,
        platform_results={
            "youtube": {"provider": "zernio_2", "status": "published", "post_id": "late_sec_1"},
            "facebook": {
                "provider": "zernio_2",
                "status": "published",
                "post_id": "late_sec_1",
                "platform_post_id": "1151742",
                "platform_post_url": "https://www.facebook.com/watch/?v=1151742",
            },
            "tiktok": {"provider": "zernio", "status": "published", "post_id": "late_pri_1"},
            "instagram": {"provider": "zernio", "status": "published", "post_id": "late_pri_1"},
        },
    )

    def _pri_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/analytics/dashboard"):
            return httpx.Response(
                200,
                json={
                    "totals": {"views": 180, "likes": 12, "comments": 1, "shares": 0},
                    "recentPosts": [
                        {"postId": "ana_ig_1", "platform": "instagram", "metrics": {"views": 50, "likes": 4}},
                        {"postId": "ana_tt_1", "platform": "tiktok", "metrics": {"views": 30, "likes": 2}},
                    ],
                },
            )
        page = request.url.params.get("page") or "1"
        if page == "1":
            return httpx.Response(
                200,
                json={
                    "posts": [
                        {
                            "_id": "ana_ig_1",
                            "latePostId": "late_pri_1",
                            "platform": "instagram",
                            "content": "Speed Gets Called Out By Chat\n\nFull caption here",
                            "publishedAt": "2026-11-30T18:24:49.000Z",
                            "platforms": [
                                {
                                    "platform": "instagram",
                                    "platformPostId": "ig_999",
                                    "platformPostUrl": "https://www.instagram.com/reel/DgYCojkhsYy/",
                                    "analytics": {"views": 50, "likes": 4, "comments": 0, "shares": 0},
                                }
                            ],
                        },
                        {
                            "_id": "ana_tt_1",
                            "latePostId": "late_pri_1",
                            "platform": "tiktok",
                            "content": "Speed Gets Called Out By Chat Full caption here #GTA6",
                            "publishedAt": "2026-11-30T18:24:03.000Z",
                            "platforms": [
                                {
                                    "platform": "tiktok",
                                    "platformPostId": "tt_999",
                                    "platformPostUrl": "https://www.tiktok.com/@user/video/7714",
                                    "analytics": {"views": 30, "likes": 2, "comments": 0, "shares": 0},
                                }
                            ],
                        },
                    ],
                    "pagination": {"page": 1, "limit": 100, "total": 4, "pages": 2},
                },
            )
        return httpx.Response(
            200,
            json={
                "posts": [
                    {
                        "_id": "ana_old_ig",
                        "latePostId": "late_old_1",
                        "platform": "instagram",
                        "content": "Awesome Flattened Title Here\n\nWait for the ending",
                        "publishedAt": "2026-11-15T00:38:00.000Z",
                        "platforms": [
                            {
                                "platform": "instagram",
                                "platformPostId": "ig_old",
                                "analytics": {"views": 60, "likes": 4, "comments": 1, "shares": 0},
                            }
                        ],
                    },
                    {
                        "_id": "ana_old_tt",
                        "latePostId": None,
                        "platform": "tiktok",
                        "content": "Awesome Flattened Title Here Wait for the ending #gaming",
                        "publishedAt": "2026-11-15T00:40:00.000Z",
                        "platforms": [
                            {
                                "platform": "tiktok",
                                "platformPostId": "tt_old",
                                "analytics": {"views": 40, "likes": 2, "comments": 0, "shares": 0},
                            }
                        ],
                    },
                ],
                "pagination": {"page": 2, "limit": 100, "total": 4, "pages": 2},
            },
        )

    def _sec_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/analytics/dashboard"):
            return httpx.Response(
                200,
                json={
                    "totals": {"views": 250, "likes": 10, "comments": 2, "shares": 1},
                    "topPosts": [
                        {"postId": "ana_fb_1", "platform": "facebook", "metrics": {"views": 210, "likes": 8}},
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "posts": [
                    {
                        "_id": "ana_yt_1",
                        "latePostId": "late_sec_1",
                        "platform": "youtube",
                        "content": "Speed Gets Called Out By Chat\n\nFull caption here",
                        "publishedAt": "2026-11-30T18:24:08.000Z",
                        "platforms": [
                            {
                                "platform": "youtube",
                                "platformPostId": "UOtJoteKj4U",
                                "platformPostUrl": "https://www.youtube.com/watch?v=UOtJoteKj4U",
                                "analytics": {"views": 40, "likes": 2, "comments": 1, "shares": 0},
                            }
                        ],
                    },
                    {
                        "_id": "ana_yt_2",
                        "latePostId": "late_sec_unrelated",
                        "platform": "youtube",
                        "content": "Different YouTube Short\n\nDetails",
                        "publishedAt": "2026-11-29T10:00:00.000Z",
                        "platforms": [
                            {
                                "platform": "youtube",
                                "platformPostId": "XYZ987abc",
                                "platformPostUrl": "https://www.youtube.com/watch?v=XYZ987abc",
                                "analytics": {"views": 15, "likes": 1, "comments": 0, "shares": 0},
                            }
                        ],
                    },
                    {
                        "_id": "ana_fb_1",
                        "latePostId": "late_sec_1",
                        "platform": "facebook",
                        "content": "Speed Gets Called Out By Chat\n\nFull caption here",
                        "publishedAt": "2026-11-30T18:23:44.000Z",
                        "platforms": [
                            {
                                "platform": "facebook",
                                "platformPostId": "page123_post456",
                                "platformPostUrl": "https://www.facebook.com/reel/1151742/",
                                "analytics": {"views": 210, "likes": 8, "comments": 1, "shares": 1},
                            }
                        ],
                    },
                ],
                "pagination": {"page": 1, "limit": 100, "total": 3, "pages": 1},
            },
        )

    def _make_pub(*a, **kw):
        return MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_pri_handler)),
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_sec_handler)),
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)

    with TestClient(app) as client:
        resp = client.get("/api/analytics?days=30&refresh=true")
        assert resp.status_code == 200
        data = resp.json()

    assert data["platforms"]["youtube"]["posts_count"] == 2
    assert data["platforms"]["youtube"]["views"] == 55
    assert data["platforms"]["facebook"]["posts_count"] == 1
    assert data["platforms"]["facebook"]["views"] == 210
    assert data["platforms"]["tiktok"]["posts_count"] == 2
    assert data["platforms"]["tiktok"]["views"] == 70
    assert data["platforms"]["instagram"]["posts_count"] == 2
    assert data["platforms"]["instagram"]["views"] == 110

    videos = data["videos"]
    assert len(videos) == 3
    matched_row = next(v for v in videos if v["clip_id"] == "clip-gta-merge")
    assert matched_row["matched_sqlite"] is True
    assert set(matched_row["platforms"].keys()) == {"youtube", "facebook", "tiktok", "instagram"}
    assert matched_row["totals"]["views"] == 330

    unmatched_merged = next(v for v in videos if "Awesome Flattened Title Here" in v["title"])
    assert unmatched_merged["matched_sqlite"] is False
    assert unmatched_merged["title"] == "Awesome Flattened Title Here"
    assert set(unmatched_merged["platforms"].keys()) == {"instagram", "tiktok"}
    assert unmatched_merged["totals"]["views"] == 100


def test_immediate_per_clip_enqueue_and_scheduler_trigger_without_step5_duplicates(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from datetime import datetime, timedelta, timezone

    from app.service import PipelineService

    settings = _make_settings(tmp_path).model_copy(
        update={
            "DRY_RUN": False,
            "PREFER_QSV": False,
        }
    )
    svc = PipelineService(settings)

    words = [
        TranscriptWord(word="Clip", start=1.0, end=2.0),
        TranscriptWord(word="one", start=2.1, end=3.0),
        TranscriptWord(word="Clip", start=60.0, end=61.0),
        TranscriptWord(word="two", start=61.1, end=62.0),
    ]
    tx = TranscriptResult(
        language="en",
        duration=150.0,
        text="Clip one Clip two",
        segments=[
            TranscriptSegment(id=0, start=0.0, end=45.0, text="Clip one", words=words[:2]),
            TranscriptSegment(id=1, start=55.0, end=105.0, text="Clip two", words=words[2:]),
        ],
        words=words,
    )

    def fake_ingest(source: str, work_dir: Path, *, settings=None) -> AudioIngestResult:
        audio = work_dir / "ingest_audio.mp3"
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"ID3")
        return AudioIngestResult(
            source=source,
            is_remote=False,
            audio_path=audio,
            duration=150.0,
            title="VOD",
            creator="Tester",
            game="Valorant",
            metadata={"title": "VOD"},
        )

    def fake_select(transcript, metadata, cfg, max_clips=None, *, warnings_out=None):
        return [
            ClipCandidate(
                clip_id="clip_01",
                title="First Viral Clip",
                hook="Look!",
                start=0.0,
                end=45.0,
                duration=45.0,
                viral_score=96.0,
                reason="Peak 1",
                creator="Tester",
                game="Valorant",
                tags=["valorant"],
            ),
            ClipCandidate(
                clip_id="clip_02",
                title="Second Viral Clip",
                hook="Wait!",
                start=55.0,
                end=100.0,
                duration=45.0,
                viral_score=92.0,
                reason="Peak 2",
                creator="Tester",
                game="Valorant",
                tags=["valorant"],
            ),
        ]

    def fake_download(source, start, end, output_path: Path, *, settings=None) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"raw")
        return output_path

    def fake_framing(video_path: Path, sample_fps: float = 1.0):
        return [FramingDecision(start=0.0, end=45.0, mode="full_screen")]

    def fake_ass(words, clip_start, clip_end, output_ass_path: Path, framing_mode="full_screen") -> Path:
        output_ass_path.parent.mkdir(parents=True, exist_ok=True)
        output_ass_path.write_text("[Script Info]\n", encoding="utf-8")
        return output_ass_path

    observed_during_clip2: dict[str, object] = {}
    trigger_calls: list[bool] = []
    real_trigger = svc.trigger_publish_scheduler

    def tracked_trigger(*, now=None) -> bool:
        res = real_trigger(now=now)
        trigger_calls.append(res)
        return res

    monkeypatch.setattr(svc, "trigger_publish_scheduler", tracked_trigger)

    render_count = {"n": 0}

    def fake_render(input_path, output_path: Path, framing_decisions, ass_path=None, **kwargs) -> RenderResult:
        render_count["n"] += 1
        clip_id = kwargs.get("clip_id") or output_path.stem
        if render_count["n"] == 2:
            # Clip 1 MUST already be in publish_queue & scheduler triggered BEFORE Clip 2 renders!
            queued_now = svc.queue.list_items()
            observed_during_clip2["queue_len"] = len(queued_now)
            observed_during_clip2["first_clip_id"] = queued_now[0].clip_id if queued_now else None
            observed_during_clip2["trigger_count"] = len(trigger_calls)
            cur_job = svc.get_job(clip_id.rsplit("_clip_", 1)[0])
            observed_during_clip2["job_status"] = cur_job.status if cur_job else None
            observed_during_clip2["job_pub_count"] = len(cur_job.publish_jobs) if cur_job else 0

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"rendered-mp4")
        return RenderResult(
            clip_id=clip_id,
            output_path=str(output_path),
            ass_path=str(ass_path) if ass_path else None,
            width=1080,
            height=1920,
            duration=45.0,
            encoder_used="libx264",
            framing_mode="full_screen",
            preview_frames=[],
        )

    monkeypatch.setattr("app.service.ingest_audio", fake_ingest)
    monkeypatch.setattr("app.service.transcribe_audio", lambda *a, **kw: tx)
    monkeypatch.setattr("app.service.select_viral_clips", fake_select)
    monkeypatch.setattr("app.service.download_clip_section", fake_download)
    monkeypatch.setattr("app.service.analyze_framing", fake_framing)
    monkeypatch.setattr("app.service.generate_ass_subtitles", fake_ass)
    monkeypatch.setattr("app.service.render_vertical_clip", fake_render)

    job = svc.create_job(PipelineRequest(source="vod.mp4", max_clips=2, dry_run=False, prefer_qsv=False))
    completed = svc.run_job(job.job_id)

    assert completed.status == "completed"
    assert observed_during_clip2["queue_len"] == 1
    assert observed_during_clip2["first_clip_id"] == f"{job.job_id}_clip_01"
    assert observed_during_clip2["trigger_count"] == 1
    assert observed_during_clip2["job_status"] == "running"
    assert observed_during_clip2["job_pub_count"] == 1

    # Step 5 deduplicates cleanly: strictly 2 queue items total, no duplicates
    all_q = svc.queue.list_items()
    assert len(all_q) == 2
    assert len(completed.publish_jobs) == 2
    assert len(trigger_calls) == 2
    assert trigger_calls == [True, True]

    # Cooldown and pause checks on trigger_publish_scheduler
    t0 = datetime(2026, 3, 1, 12, 0, 0, tzinfo=timezone.utc)
    svc.queue.schedule_next_pending(1800, now=t0)
    svc._scheduler_wake_event.clear()
    assert svc.trigger_publish_scheduler(now=t0 + timedelta(minutes=5)) is False
    assert svc._scheduler_wake_event.is_set() is False

    assert svc.trigger_publish_scheduler(now=t0 + timedelta(minutes=30)) is True
    assert svc._scheduler_wake_event.is_set() is True

    svc.queue.pause_publishing(platform="youtube", reason="Daily quota")
    svc._scheduler_wake_event.clear()
    assert svc.trigger_publish_scheduler(now=t0 + timedelta(minutes=31)) is False


def test_daily_cap_queue_state_and_best_times_endpoint(tmp_path: Path, monkeypatch) -> None:
    from datetime import datetime, timedelta

    import httpx

    from app.publisher import MultiPlatformPublisher, ZernioClient

    settings = _make_settings(tmp_path).model_copy(
        update={
            "DRY_RUN": False,
            "PUBLISH_MAX_PER_DAY": 14,
            "SMART_SCHEDULER_ENABLED": True,
            "SMART_SCHEDULER_MIN_SAMPLES": 12,
            "ZERNIO_API_KEY": "z_pri",
            "ZERNIO_API_KEY_2": "z_sec",
        }
    )
    app = create_app(settings)
    svc = app.state.service

    local_now = datetime.now().astimezone()
    local_morning = local_now.replace(hour=1, minute=0, second=0, microsecond=0)
    for idx in range(1, 15):
        item = svc.queue.enqueue(
            clip_id=f"api-cap-{idx:02d}",
            video_path=str(settings.OUTPUT_DIR / f"api_cap_{idx:02d}.mp4"),
            caption=f"Published {idx}",
            platforms=["youtube", "facebook", "tiktok", "instagram"],
            dry_run=False,
        )
        svc.queue.mark_succeeded(
            item.job_id,
            external_post_id=f"ext_{idx}",
            dry_run=False,
            now=local_morning + timedelta(minutes=idx * 10),
        )

    pending_item = svc.queue.enqueue(
        clip_id="api-cap-15",
        video_path=str(settings.OUTPUT_DIR / "api_cap_15.mp4"),
        caption="Pending 15",
        platforms=["youtube", "facebook", "tiktok", "instagram"],
        dry_run=False,
    )

    pri_posts = []
    sec_posts = []
    for idx in range(12):
        pub_iso = f"2026-03-01T{20 if idx < 6 else 10:02d}:15:00Z"
        sec_posts.append(
            {
                "_id": f"shared_{idx}",
                "publishedAt": pub_iso,
                "platforms": [
                    {
                        "platform": "youtube",
                        "platformPostId": f"yt_{idx}",
                        "analytics": {"views": 2500 if idx < 6 else 250},
                    },
                    {
                        "platform": "facebook",
                        "platformPostId": f"fb_{idx}",
                        "analytics": {"views": 1200 if idx < 6 else 120},
                    },
                ],
            }
        )
        pri_posts.append(
            {
                "_id": f"shared_{idx}",
                "publishedAt": pub_iso,
                "platforms": [
                    {
                        "platform": "tiktok",
                        "platformPostId": f"tt_{idx}",
                        "analytics": {"views": 9000 if idx < 6 else 10000},
                    },
                    {
                        "platform": "instagram",
                        "platformPostId": f"ig_{idx}",
                        "analytics": {"views": 3000 if idx < 6 else 300},
                    },
                ],
            }
        )

    state_flags = {"with_samples": False}

    def _pri_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/analytics/dashboard"):
            return httpx.Response(200, json={"totals": {}})
        return httpx.Response(200, json={"posts": pri_posts if state_flags["with_samples"] else []})

    def _sec_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/analytics/dashboard"):
            return httpx.Response(200, json={"totals": {}})
        return httpx.Response(200, json={"posts": sec_posts if state_flags["with_samples"] else []})

    def _make_pub(*a, **kw):
        return MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_pri_handler)),
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_sec_handler)),
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)

    with TestClient(app) as client:
        cfg_data = client.get("/api/config").json()
        assert cfg_data["publish_max_per_day"] == 14
        assert cfg_data["smart_scheduler_enabled"] is True

        # 1. Queue process enforces cap=14, keeps clip 15 pending, and sets next_scheduled_at for tomorrow.
        proc = client.post("/api/queue/process", json={"max_items": 5, "dry_run": False})
        assert proc.status_code == 200
        assert proc.json()["count"] == 0
        assert svc.queue.get(pending_item.job_id).status == "pending"  # type: ignore[union-attr]

        # Rendering / enqueuing continues uninterrupted even after daily cap is reached.
        extra_item = svc.queue.enqueue(
            clip_id="api-cap-16",
            video_path=str(settings.OUTPUT_DIR / "api_cap_16.mp4"),
            caption="Pending 16",
            platforms=["youtube", "facebook", "tiktok", "instagram"],
            dry_run=False,
        )
        assert extra_item.status == "pending"

        q_state = client.get("/api/queue/state").json()
        assert q_state["daily_cap_reached"] is True
        assert q_state["published_today"] == 14
        assert q_state["publish_max_per_day"] == 14
        assert q_state["next_scheduled_at"] is not None

        # 2. Cold-start learning response from /api/analytics/best-times
        cold_resp = client.get("/api/analytics/best-times?refresh=true")
        assert cold_resp.status_code == 200
        cold_data = cold_resp.json()
        assert cold_data["mode"] == "learning"
        assert cold_data["sample_count"] == 0
        assert cold_data["min_samples"] == 12
        assert cold_data["top_hours"] == [11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23]
        assert len(cold_data["hourly_breakdown"]) == 24
        assert {
            "hour",
            "normalized_score",
            "avg_views",
            "posts_count",
            "platform_breakdown",
        }.issubset(cold_data["hourly_breakdown"][0].keys())

        # 3. Active cross-platform peak-hour learning once >= 12 samples exist
        state_flags["with_samples"] = True
        active_resp = client.get("/api/analytics/best-times?refresh=true")
        assert active_resp.status_code == 200
        active_data = active_resp.json()
        assert active_data["mode"] == "active"
        assert active_data["sample_count"] == 12
        winning_hour = datetime.fromisoformat("2026-03-01T20:15:00+00:00").astimezone().hour
        losing_hour = datetime.fromisoformat("2026-03-01T10:15:00+00:00").astimezone().hour
        assert winning_hour in active_data["top_hours"]
        assert losing_hour not in active_data["top_hours"]
        assert len(active_data["hourly_breakdown"]) == 24


def test_single_clip_render_failure_does_not_abort_remaining_clips(tmp_path: Path, monkeypatch) -> None:
    from app.service import PipelineService

    settings = _make_settings(tmp_path).model_copy(update={"DRY_RUN": True, "PREFER_QSV": False})
    svc = PipelineService(settings)

    tx = TranscriptResult(
        language="en",
        duration=220.0,
        text="One Two Three",
        segments=[TranscriptSegment(id=0, start=0.0, end=200.0, text="One Two Three")],
        words=[
            TranscriptWord(word="One", start=1.0, end=2.0),
            TranscriptWord(word="Two", start=65.0, end=66.0),
            TranscriptWord(word="Three", start=130.0, end=131.0),
        ],
    )

    def fake_ingest(source: str, work_dir: Path, *, settings=None) -> AudioIngestResult:
        audio = work_dir / "ingest_audio.mp3"
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"ID3")
        return AudioIngestResult(source=source, is_remote=False, audio_path=audio, duration=220.0, title="VOD")

    def fake_select(transcript, metadata, cfg, max_clips=None, *, warnings_out=None):
        return [
            ClipCandidate(
                clip_id=f"clip_0{i}",
                title=f"Clip {i}",
                hook=f"Hook {i}",
                start=(i - 1) * 60.0,
                end=(i - 1) * 60.0 + 45.0,
                duration=45.0,
                viral_score=95.0 - i,
                reason="Peak",
            )
            for i in (1, 2, 3)
        ]

    def fake_download(source, start, end, output_path: Path, *, settings=None) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"raw")
        return output_path

    def fake_framing(video_path: Path, sample_fps: float = 1.0):
        return [FramingDecision(start=0.0, end=45.0, mode="full_screen")]

    def fake_ass(words, clip_start, clip_end, output_ass_path: Path, framing_mode="full_screen") -> Path:
        output_ass_path.parent.mkdir(parents=True, exist_ok=True)
        output_ass_path.write_text("[Script Info]\n", encoding="utf-8")
        return output_ass_path

    def fake_render(input_path, output_path: Path, framing_decisions, ass_path=None, **kwargs) -> RenderResult:
        clip_id = str(kwargs.get("clip_id") or output_path.stem)
        if clip_id.endswith("_clip_02"):
            raise OSError(206, "The filename or extension is too long")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mp4")
        return RenderResult(
            clip_id=clip_id,
            output_path=str(output_path),
            ass_path=str(ass_path) if ass_path else None,
            width=1080,
            height=1920,
            duration=45.0,
            encoder_used="libx264",
            framing_mode="full_screen",
            preview_frames=[],
        )

    monkeypatch.setattr("app.service.ingest_audio", fake_ingest)
    monkeypatch.setattr("app.service.transcribe_audio", lambda *a, **kw: tx)
    monkeypatch.setattr("app.service.select_viral_clips", fake_select)
    monkeypatch.setattr("app.service.download_clip_section", fake_download)
    monkeypatch.setattr("app.service.analyze_framing", fake_framing)
    monkeypatch.setattr("app.service.generate_ass_subtitles", fake_ass)
    monkeypatch.setattr("app.service.render_vertical_clip", fake_render)

    job = svc.create_job(PipelineRequest(source="vod.mp4", max_clips=3, dry_run=True, prefer_qsv=False))
    completed = svc.run_job(job.job_id)

    assert completed.status == "completed"
    assert [r.clip_id for r in completed.rendered_clips] == [f"{job.job_id}_clip_01", f"{job.job_id}_clip_03"]
    # Step 5 must pair candidate metadata by clip_id cleanly (clip_03 keeps Title "Clip 3", not "Clip 2")!
    assert [p.clip_id for p in completed.publish_jobs] == [f"{job.job_id}_clip_01", f"{job.job_id}_clip_03"]
    assert [p.title for p in completed.publish_jobs] == ["Clip 1", "Clip 3"]
    assert any("clip_02" in w and "skipped" in w for w in completed.warnings)


def test_youtube_source_dedup_skips_existing_clips_across_tracking_params(
    tmp_path: Path, monkeypatch
) -> None:
    from app.pipeline import canonical_source_key
    from app.publisher import clips_overlap
    from app.service import PipelineService

    yt_watch = "https://www.youtube.com/watch?v=dQw4w9WgXcQ&si=first_token&t=42"
    yt_live = "https://youtube.com/live/dQw4w9WgXcQ?feature=share&si=live_token"
    yt_short_url = "https://youtu.be/dQw4w9WgXcQ?si=second_token"
    yt_shorts = "https://www.youtube.com/shorts/dQw4w9WgXcQ?si=shorts_token"
    assert canonical_source_key(yt_watch) == "yt:dQw4w9WgXcQ"
    assert canonical_source_key(yt_live) == "yt:dQw4w9WgXcQ"
    assert canonical_source_key(yt_short_url) == "yt:dQw4w9WgXcQ"
    assert canonical_source_key(yt_shorts) == "yt:dQw4w9WgXcQ"
    assert canonical_source_key("https://example.com/vod.mp4?si=abc") == canonical_source_key(
        "https://example.com/vod.mp4?utm_source=x"
    )
    assert clips_overlap(10.0, 40.0, 22.0, 52.0) is True
    assert clips_overlap(10.0, 20.0, 19.0, 29.0) is True
    assert clips_overlap(10.0, 40.0, 70.0, 100.0) is False

    base_settings = _make_settings(tmp_path).model_copy(update={"DRY_RUN": False, "PREFER_QSV": False})
    svc = PipelineService(base_settings)

    tx = TranscriptResult(
        language="en",
        duration=260.0,
        text="Alpha Beta Gamma",
        segments=[TranscriptSegment(id=0, start=0.0, end=250.0, text="Alpha Beta Gamma")],
        words=[
            TranscriptWord(word="Alpha", start=12.0, end=13.0),
            TranscriptWord(word="Beta", start=105.0, end=106.0),
            TranscriptWord(word="Gamma", start=205.0, end=206.0),
        ],
    )

    candidate_specs: list[tuple[str, float, float]] = [
        ("clip_01", 10.0, 40.0),
        ("clip_02", 100.0, 130.0),
    ]
    fail_ranges: set[tuple[float, float]] = {(100.0, 130.0)}
    download_calls: list[tuple[float, float]] = []
    render_calls: list[str] = []

    def fake_ingest(source: str, work_dir: Path, *, settings=None) -> AudioIngestResult:
        audio = work_dir / "ingest_audio.mp3"
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"ID3")
        return AudioIngestResult(source=source, is_remote=True, audio_path=audio, duration=260.0, title="YT VOD")

    def fake_select(transcript, metadata, cfg, max_clips=None, *, warnings_out=None):
        return [
            ClipCandidate(
                clip_id=cid,
                title=f"Title {cid}",
                hook=f"Hook {cid}",
                start=s,
                end=e,
                duration=e - s,
                viral_score=90.0,
                reason="Peak",
            )
            for cid, s, e in candidate_specs
        ]

    def fake_download(source, start, end, output_path: Path, *, settings=None) -> Path:
        download_calls.append((float(start), float(end)))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"raw")
        return output_path

    def fake_framing(video_path: Path, sample_fps: float = 1.0):
        return [FramingDecision(start=0.0, end=30.0, mode="full_screen")]

    def fake_ass(words, clip_start, clip_end, output_ass_path: Path, framing_mode="full_screen") -> Path:
        output_ass_path.parent.mkdir(parents=True, exist_ok=True)
        output_ass_path.write_text("[Script Info]\n", encoding="utf-8")
        return output_ass_path

    def fake_render(input_path, output_path: Path, framing_decisions, ass_path=None, **kwargs) -> RenderResult:
        clip_id = str(kwargs.get("clip_id") or output_path.stem)
        start, end = download_calls[-1]
        if (start, end) in fail_ranges:
            raise RuntimeError("Simulated mid-stream render failure")
        render_calls.append(clip_id)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mp4")
        return RenderResult(
            clip_id=clip_id,
            output_path=str(output_path),
            ass_path=str(ass_path) if ass_path else None,
            width=1080,
            height=1920,
            duration=end - start,
            encoder_used="libx264",
            framing_mode="full_screen",
            preview_frames=[],
        )

    monkeypatch.setattr("app.service.ingest_audio", fake_ingest)
    monkeypatch.setattr("app.service.transcribe_audio", lambda *a, **kw: tx)
    monkeypatch.setattr("app.service.select_viral_clips", fake_select)
    monkeypatch.setattr("app.service.download_clip_section", fake_download)
    monkeypatch.setattr("app.service.analyze_framing", fake_framing)
    monkeypatch.setattr("app.service.generate_ass_subtitles", fake_ass)
    monkeypatch.setattr("app.service.render_vertical_clip", fake_render)

    # Prior dry_run=True execution must NOT block live (dry_run=False) rendering of the same ranges.
    candidate_specs = [("clip_01", 10.0, 40.0)]
    fail_ranges = set()
    dry_job = svc.create_job(PipelineRequest(source=yt_watch, max_clips=3, dry_run=True, prefer_qsv=False))
    dry_done = svc.run_job(dry_job.job_id)
    assert dry_done.status == "completed"
    assert len(dry_done.rendered_clips) == 1

    # Live Run 1: clip_01 [10-40] succeeds & queues; clip_02 [100-130] fails before rendering.
    download_calls.clear()
    render_calls.clear()
    candidate_specs = [("clip_01", 10.0, 40.0), ("clip_02", 100.0, 130.0)]
    fail_ranges = {(100.0, 130.0)}
    live_job1 = svc.create_job(PipelineRequest(source=yt_watch, max_clips=3, dry_run=False, prefer_qsv=False))
    live_done1 = svc.run_job(live_job1.job_id)
    assert live_done1.status == "completed"
    assert [r.clip_id for r in live_done1.rendered_clips] == [f"{live_job1.job_id}_clip_01"]
    assert live_done1.publish_jobs[0].source_key == "yt:dQw4w9WgXcQ"
    assert live_done1.publish_jobs[0].clip_start == 10.0
    assert live_done1.publish_jobs[0].clip_end == 40.0

    # Mark Run 1's clip_01 as published and recreate service to test SQLite/disk persistence across restarts.
    svc.queue.mark_succeeded(live_done1.publish_jobs[0].job_id, external_post_id="ext_1", dry_run=False)
    svc_reloaded = PipelineService(base_settings)

    # Live Run 2: same video via youtu.be with new ?si= param; clip_01 [12-41] overlaps [10-40] and must skip.
    download_calls.clear()
    render_calls.clear()
    candidate_specs = [
        ("clip_01", 12.0, 41.0),
        ("clip_02", 100.0, 130.0),
        ("clip_03", 200.0, 230.0),
    ]
    fail_ranges = set()
    live_job2 = svc_reloaded.create_job(
        PipelineRequest(source=yt_short_url, max_clips=3, dry_run=False, prefer_qsv=False)
    )
    live_done2 = svc_reloaded.run_job(live_job2.job_id)

    assert live_done2.status == "completed"
    assert download_calls == [(100.0, 130.0), (200.0, 230.0)]
    assert render_calls == [f"{live_job2.job_id}_clip_02", f"{live_job2.job_id}_clip_03"]
    assert [p.clip_id for p in live_done2.publish_jobs] == [
        f"{live_job2.job_id}_clip_02",
        f"{live_job2.job_id}_clip_03",
    ]
    assert any(
        "Skipped duplicate clip [" in line and "(already rendered/published for this video)" in line
        for line in live_done2.logs
    )

    # Live Run 3: all candidates overlap previously published/queued ranges -> skip all & complete cleanly.
    download_calls.clear()
    render_calls.clear()
    candidate_specs = [
        ("clip_01", 10.0, 40.0),
        ("clip_02", 102.0, 131.0),
        ("clip_03", 200.0, 230.0),
    ]
    live_job3 = svc_reloaded.create_job(PipelineRequest(source=yt_live, max_clips=3, dry_run=False, prefer_qsv=False))
    live_done3 = svc_reloaded.run_job(live_job3.job_id)
    assert live_done3.status == "completed"
    assert download_calls == []
    assert render_calls == []
    assert live_done3.rendered_clips == []
    assert live_done3.publish_jobs == []

    all_queue_items = svc_reloaded.queue.list_items(limit=50)
    live_items = [item for item in all_queue_items if not item.dry_run]
    assert len(live_items) == 3
    assert {item.source_key for item in live_items} == {"yt:dQw4w9WgXcQ"}

    # Interrupted/failed job with a rendered clip not yet in publish_queue must also trigger dedup.
    crashed_job = PipelineJobStatus(
        job_id="job_crashed1",
        source=yt_shorts,
        stage="render",
        status="failed",
        dry_run=False,
        candidates=[
            ClipCandidate(
                clip_id="job_crashed1_clip_01",
                title="Crashed Clip",
                hook="Hook",
                start=240.0,
                end=270.0,
                duration=30.0,
                viral_score=88.0,
                reason="Peak",
            )
        ],
        rendered_clips=[
            RenderResult(
                clip_id="job_crashed1_clip_01",
                output_path=str(tmp_path / "crashed.mp4"),
                width=1080,
                height=1920,
                duration=30.0,
                encoder_used="libx264",
                framing_mode="full_screen",
            )
        ],
        error="Simulated crash before enqueue",
    )
    with svc_reloaded._lock:
        svc_reloaded._jobs[crashed_job.job_id] = crashed_job
    assert svc_reloaded.has_overlapping_clip("yt:dQw4w9WgXcQ", 242.0, 268.0, dry_run=False) is True


def test_clear_finished_source_queue_preserves_active_and_history(tmp_path: Path, monkeypatch) -> None:
    app = create_app(_make_settings(tmp_path))
    svc = app.state.service
    # Prevent background workers from reconciling/processing dummy URLs during deterministic queue assertions.
    monkeypatch.setattr(svc, "start_background_workers", lambda **kw: None)
    monkeypatch.setattr(svc, "stop_background_workers", lambda: None)

    queued_items = svc.queue.enqueue_sources(
        [
            "https://youtube.com/watch?v=done1",
            "https://youtube.com/watch?v=fail1",
            "https://youtube.com/watch?v=proc1",
            "https://youtube.com/watch?v=wait1",
        ]
    )
    svc.queue.update_source_status(
        queued_items[0].id,
        status="completed",
        job_id="job_done1",
    )
    svc.queue.update_source_status(
        queued_items[1].id,
        status="failed",
        job_id="job_fail1",
        error="Full multi-line error detail that only shows in active monitor",
    )
    svc.queue.update_source_status(
        queued_items[2].id,
        status="processing",
        job_id="job_proc1",
    )

    svc._save_job(
        PipelineJobStatus(
            job_id="job_done1",
            source="https://youtube.com/watch?v=done1",
            stage="queue",
            status="completed",
            dry_run=True,
        )
    )
    pub_item = svc.queue.enqueue(
        clip_id="clip_keep_1",
        pipeline_job_id="job_done1",
        video_path=str(tmp_path / "output" / "keep.mp4"),
        title="Kept Clip",
        caption="Kept Clip",
        platforms=["tiktok"],
        dry_run=True,
    )

    with TestClient(app) as client:
        before = client.get("/api/source-queue").json()
        assert len(before) == 4

        clear_resp = client.post("/api/source-queue/clear-finished")
        assert clear_resp.status_code == 200
        clear_data = clear_resp.json()
        assert clear_data["cleared"] == 2
        assert clear_data["remaining"] == 2

        after = client.get("/api/source-queue").json()
        assert [item["url"] for item in after] == [
            "https://youtube.com/watch?v=proc1",
            "https://youtube.com/watch?v=wait1",
        ]
        assert [item["status"] for item in after] == ["processing", "queued"]

        # Calling DELETE alias on empty finished set succeeds idempotently with cleared == 0.
        del_resp = client.delete("/api/source-queue/finished")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"cleared": 0, "remaining": 2}

        # Job & publish queue history must remain completely intact.
        assert [j["job_id"] for j in client.get("/api/jobs").json()] == ["job_done1"]
        assert [q["job_id"] for q in client.get("/api/queue").json()] == [pub_item.job_id]


def test_api_force_publish_next_endpoint_cap_override_drip_and_quota_pause(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from datetime import datetime, timedelta, timezone

    import httpx

    from app.publisher import MultiPlatformPublisher, ZernioClient

    settings = _make_settings(tmp_path).model_copy(
        update={
            "DRY_RUN": False,
            "DELETE_AFTER_PUBLISH": True,
            "PUBLISH_MAX_PER_DAY": 14,
            "FORCE_PUBLISH_MIN_DELAY_MINUTES": 30,
            "FORCE_PUBLISH_MAX_DELAY_MINUTES": 120,
            "ZERNIO_API_KEY": "z_pri",
            "ZERNIO_API_KEY_2": "z_sec",
            "ZERNIO_API_URL": "https://zernio.com/api/v1",
            "ZERNIO_TIKTOK_ID": "acc_tt",
            "ZERNIO_INSTAGRAM_ID": "acc_ig",
            "ZERNIO_YOUTUBE_ID": "acc_yt",
            "ZERNIO_FACEBOOK_ID": "acc_fb",
        }
    )
    app = create_app(settings)
    svc = app.state.service
    monkeypatch.setattr(svc, "start_background_workers", lambda **kw: None)
    monkeypatch.setattr(svc, "stop_background_workers", lambda: None)

    out_dir = settings.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    # Seed timestamps cleanly within today's local date so real wall-clock endpoint checks count today's 14.
    local_today_start = datetime.now().astimezone().replace(hour=0, minute=0, second=5, microsecond=0)
    seed_utc = local_today_start.astimezone(timezone.utc)

    with TestClient(app) as client:
        # Empty queue returns HTTP 409 cleanly.
        empty_resp = client.post("/api/queue/force-publish-next")
        assert empty_resp.status_code == 409

        for idx in range(1, 15):
            vp = out_dir / f"api_f_{idx:02d}.mp4"
            vp.write_bytes(b"mp4")
            seeded = svc.queue.enqueue(
                clip_id=f"api-force-{idx:02d}",
                video_path=str(vp),
                caption=f"Seed {idx}",
                platforms=["youtube", "facebook", "tiktok", "instagram"],
                dry_run=False,
            )
            svc.queue.mark_succeeded(
                seeded.job_id,
                external_post_id=f"af_ext_{idx}",
                dry_run=False,
                now=seed_utc + timedelta(seconds=idx),
            )

        v15 = out_dir / "api_f_15.mp4"
        v16 = out_dir / "api_f_16.mp4"
        v15.write_bytes(b"mp4-15")
        v16.write_bytes(b"mp4-16")
        svc.queue.enqueue(
            clip_id="api-force-15",
            video_path=str(v15),
            caption="Force 15",
            platforms=["youtube", "facebook", "tiktok", "instagram"],
            dry_run=False,
        )
        c16 = svc.queue.enqueue(
            clip_id="api-force-16",
            video_path=str(v16),
            caption="Force 16",
            platforms=["youtube", "facebook", "tiktok", "instagram"],
            dry_run=False,
        )

        # Daily cap is reached before forcing.
        st_before = client.get("/api/queue/state").json()
        assert st_before["daily_cap_reached"] is True
        assert st_before["published_today"] == 14

        mode = {"quota_stop": False}

        def _pri(request: httpx.Request) -> httpx.Response:
            if str(request.url).endswith("/media/presign"):
                return httpx.Response(
                    200, json={"uploadUrl": "https://r2.pri/up", "publicUrl": "https://cdn.zernio.com/p.mp4"}
                )
            if request.method == "PUT":
                return httpx.Response(200)
            if mode["quota_stop"]:
                return httpx.Response(429, json={"error": "Daily limit reached on TikTok"})
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "p_ok",
                        "platforms": [
                            {"platform": "tiktok", "status": "published", "platformPostId": "tt_ok"},
                            {"platform": "instagram", "status": "published", "platformPostId": "ig_ok"},
                        ],
                    }
                },
            )

        def _sec(request: httpx.Request) -> httpx.Response:
            if str(request.url).endswith("/media/presign"):
                return httpx.Response(
                    200, json={"uploadUrl": "https://r2.sec/up", "publicUrl": "https://cdn.zernio.com/s.mp4"}
                )
            if request.method == "PUT":
                return httpx.Response(200)
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "s_ok",
                        "platforms": [
                            {"platform": "youtube", "status": "published", "platformPostId": "yt_ok"},
                            {"platform": "facebook", "status": "published", "platformPostId": "fb_ok"},
                        ],
                    }
                },
            )

        def _make_pub(*a, **kw):
            return MultiPlatformPublisher(
                settings=settings,
                zernio_client=ZernioClient(
                    settings=settings,
                    client=httpx.Client(transport=httpx.MockTransport(_pri)),
                    api_key=settings.ZERNIO_API_KEY,
                    provider_label="zernio",
                ),
                zernio_secondary_client=ZernioClient(
                    settings=settings,
                    client=httpx.Client(transport=httpx.MockTransport(_sec)),
                    api_key=settings.ZERNIO_API_KEY_2,
                    provider_label="zernio_2",
                ),
            )

        monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)

        local_tomorrow_str = (local_today_start + timedelta(days=1)).date().isoformat()

        # 1. Force publish clip 15 succeeds across 4 platforms, grants single-use +1 bonus,
        # consumes that slot immediately (daily_cap_reached stays True at 15/15), and schedules tomorrow.
        resp1 = client.post("/api/queue/force-publish-next")
        assert resp1.status_code == 200
        d1 = resp1.json()
        assert d1["count"] == 1
        assert d1["processed"][0]["clip_id"] == "api-force-15"
        assert d1["processed"][0]["status"] == "published"
        assert not v15.exists()
        assert d1["state"]["daily_cap_bonus_today"] == 1
        assert d1["state"]["daily_cap_reached"] is True
        assert d1["state"]["published_today"] == 15
        next_dt = datetime.fromisoformat(d1["state"]["next_scheduled_at"]).astimezone()
        assert next_dt.date().isoformat() == local_tomorrow_str

        # Automatic process_queue later today must respect the consumed +1 bonus cap and leave clip 16 pending.
        auto_after_force = client.post("/api/queue/process", json={"max_items": 1, "dry_run": False})
        assert auto_after_force.status_code == 200
        assert auto_after_force.json()["count"] == 0

        # 2. Second forced publish encounters platform 429 quota stop -> keeps clip 16 intact, pauses queue,
        # and does NOT increment daily_cap_bonus_today.
        mode["quota_stop"] = True
        resp2 = client.post("/api/queue/force-publish-next")
        assert resp2.status_code == 200
        d2 = resp2.json()
        assert d2["processed"][0]["job_id"] == c16.job_id
        assert d2["processed"][0]["status"] == "partial"
        assert d2["state"]["publish_paused"] is True
        assert d2["state"]["daily_cap_bonus_today"] == 1
        assert v16.is_file()

        # 3. Calling force-publish-next while already quota-paused returns HTTP 409.
        blocked_resp = client.post("/api/queue/force-publish-next")
        assert blocked_resp.status_code == 409


def test_api_adaptive_cap_207_restriction_and_reset_endpoint(tmp_path: Path, monkeypatch) -> None:
    from datetime import datetime, timedelta, timezone

    import httpx

    from app.publisher import MultiPlatformPublisher, ZernioClient

    settings = _make_settings(tmp_path).model_copy(
        update={
            "DRY_RUN": False,
            "DELETE_AFTER_PUBLISH": True,
            "PUBLISH_MAX_PER_DAY": 14,
            "ADAPTIVE_CAP_ENABLED": True,
            "ADAPTIVE_CAP_MIN_DAILY": 3,
            "ZERNIO_API_KEY": "z_pri",
            "ZERNIO_API_KEY_2": "z_sec",
            "ZERNIO_API_URL": "https://zernio.com/api/v1",
            "ZERNIO_TIKTOK_ID": "acc_tt",
            "ZERNIO_INSTAGRAM_ID": "acc_ig",
            "ZERNIO_YOUTUBE_ID": "acc_yt",
            "ZERNIO_FACEBOOK_ID": "acc_fb",
        }
    )
    app = create_app(settings)
    svc = app.state.service
    monkeypatch.setattr(svc, "start_background_workers", lambda **kw: None)
    monkeypatch.setattr(svc, "stop_background_workers", lambda: None)

    out_dir = settings.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    local_today_start = datetime.now().astimezone().replace(hour=0, minute=0, second=5, microsecond=0)
    seed_utc = local_today_start.astimezone(timezone.utc)

    for idx in range(1, 6):
        vp = out_dir / f"ac_api_{idx}.mp4"
        vp.write_bytes(b"mp4")
        seeded = svc.queue.enqueue(
            clip_id=f"ac-api-{idx}",
            video_path=str(vp),
            caption=f"Seed {idx}",
            platforms=["youtube", "facebook", "tiktok", "instagram"],
            dry_run=False,
        )
        svc.queue.mark_succeeded(
            seeded.job_id,
            external_post_id=f"ac_ext_{idx}",
            dry_run=False,
            platform_results={
                p: {"provider": "zernio", "status": "published", "post_id": f"{p}_{idx}"}
                for p in ("youtube", "facebook", "tiktok", "instagram")
            },
            now=seed_utc + timedelta(seconds=idx),
        )

    v6 = out_dir / "ac_api_6.mp4"
    v6.write_bytes(b"mp4-6")
    c6 = svc.queue.enqueue(
        clip_id="ac-api-6",
        video_path=str(v6),
        caption="Adaptive 6",
        platforms=["youtube", "facebook", "tiktok", "instagram"],
        dry_run=False,
    )

    scenario = {"mode": "spam"}

    def _pri(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200, json={"uploadUrl": "https://r2.pri/up", "publicUrl": "https://cdn.zernio.com/p.mp4"}
            )
        if request.method == "PUT":
            return httpx.Response(200)
        err_msg = (
            "spam_risk_too_many_posts: daily upload limit"
            if scenario["mode"] == "spam"
            else "This TikTok account has been restricted from posting"
        )
        return httpx.Response(
            207,
            json={
                "post": {
                    "_id": "z1_207",
                    "platforms": [
                        {"platform": "instagram", "status": "published", "platformPostId": "ig_6"},
                        {"platform": "tiktok", "status": "failed", "error": err_msg},
                    ],
                }
            },
        )

    def _sec(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200, json={"uploadUrl": "https://r2.sec/up", "publicUrl": "https://cdn.zernio.com/s.mp4"}
            )
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(
            201,
            json={
                "post": {
                    "_id": "z2_ok",
                    "platforms": [
                        {"platform": "youtube", "status": "published", "platformPostId": "yt_6"},
                        {"platform": "facebook", "status": "published", "platformPostId": "fb_6"},
                    ],
                }
            },
        )

    def _make_pub(*a, **kw):
        return MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_pri)),
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_sec)),
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)

    with TestClient(app) as client:
        r1 = client.post("/api/queue/force-publish-next")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["processed"][0]["job_id"] == c6.job_id
        assert d1["processed"][0]["status"] == "partial"
        assert d1["state"]["publish_paused"] is True
        assert d1["state"]["pause_kind"] == "quota"
        assert d1["state"]["effective_daily_cap"] == 5
        assert d1["state"]["throttled_by_platform"] == "tiktok"
        assert v6.is_file()

        reset_resp = client.post("/api/queue/reset-adaptive-cap")
        assert reset_resp.status_code == 200
        reset_data = reset_resp.json()
        assert reset_data["effective_daily_cap"] == 14
        assert reset_data["throttled_by_platform"] is None
        assert reset_data["throttle_reason"] is None

        # Resume and encounter HTTP 207 account restriction -> pause_kind="account_restricted".
        scenario["mode"] = "restricted"
        res_resp = client.post("/api/queue/resume")
        assert res_resp.status_code == 200
        r2 = client.post("/api/queue/force-publish-next")
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["state"]["publish_paused"] is True
        assert d2["state"]["pause_kind"] == "account_restricted"
        assert v6.is_file()

        # Subsequent forced publish returns HTTP 409 cleanly until resumed.
        assert client.post("/api/queue/force-publish-next").status_code == 409


def test_shorts_tab_pending_filter_statuses_and_count_endpoint(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    svc = app.state.service

    out_dir = settings.OUTPUT_DIR / "shorts_filter"
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_specs = [
        ("clip-pub", "Published Clip"),
        ("clip-pending", "Pending Clip"),
        ("clip-partial", "Partial Clip"),
        ("clip-failed", "Failed Clip"),
        ("clip-processing", "Processing Clip"),
        ("clip-unqueued", "Unqueued Clip"),
    ]
    renders: list[RenderResult] = []
    candidates: list[ClipCandidate] = []
    paths_by_id: dict[str, Path] = {}
    for idx, (cid, title) in enumerate(clip_specs):
        mp4 = out_dir / f"{cid}.mp4"
        mp4.write_bytes(b"mp4bytes")
        paths_by_id[cid] = mp4
        candidates.append(
            ClipCandidate(
                clip_id=cid,
                start=float(idx * 50),
                end=float(idx * 50 + 40),
                duration=40.0,
                title=title,
                hook=title,
                reason="Test clip",
                viral_score=90.0 - idx,
                tags=["gaming"],
            )
        )
        renders.append(
            RenderResult(
                clip_id=cid,
                output_path=str(mp4),
                width=1080,
                height=1920,
                duration=40.0,
                encoder_used="libx264",
                framing_mode="split_screen",
            )
        )

    svc._save_job(
        PipelineJobStatus(
            job_id="job_shorts_filter",
            source="https://youtube.com/watch?v=shorts1",
            stage="queue",
            status="completed",
            candidates=candidates,
            rendered_clips=renders,
            dry_run=False,
        )
    )

    pub_item = svc.queue.enqueue(
        clip_id="clip-pub",
        pipeline_job_id="job_shorts_filter",
        video_path=str(paths_by_id["clip-pub"]),
        title="Published Clip",
        caption="Published Clip",
        platforms=["youtube", "tiktok"],
        dry_run=False,
    )
    svc.queue.mark_succeeded(pub_item.job_id, external_post_id="z_pub", dry_run=False)

    svc.queue.enqueue(
        clip_id="clip-pending",
        pipeline_job_id="job_shorts_filter",
        video_path=str(paths_by_id["clip-pending"]),
        title="Pending Clip",
        caption="Pending Clip",
        platforms=["youtube", "tiktok"],
        dry_run=False,
    )

    partial_item = svc.queue.enqueue(
        clip_id="clip-partial",
        pipeline_job_id="job_shorts_filter",
        video_path=str(paths_by_id["clip-partial"]),
        title="Partial Clip",
        caption="Partial Clip",
        platforms=["youtube", "tiktok"],
        dry_run=False,
    )
    svc.queue.mark_partial(
        partial_item.job_id,
        external_post_id="zernio:tt_part",
        error="youtube limit",
        retryable=True,
        platform_results={"tiktok": {"status": "published"}, "youtube": {"status": "failed"}},
    )

    failed_item = svc.queue.enqueue(
        clip_id="clip-failed",
        pipeline_job_id="job_shorts_filter",
        video_path=str(paths_by_id["clip-failed"]),
        title="Failed Clip",
        caption="Failed Clip",
        platforms=["youtube", "tiktok"],
        dry_run=False,
    )
    svc.queue.mark_failed_or_retry(failed_item.job_id, "terminal error", retryable=False)

    proc_item = svc.queue.enqueue(
        clip_id="clip-processing",
        pipeline_job_id="job_shorts_filter",
        video_path=str(paths_by_id["clip-processing"]),
        title="Processing Clip",
        caption="Processing Clip",
        platforms=["youtube", "tiktok"],
        dry_run=False,
    )
    with svc.queue._connection() as conn:
        conn.execute(
            "UPDATE publish_queue SET status = 'processing' WHERE job_id = ?",
            (proc_item.job_id,),
        )
        # Insert >500 newer unrelated rows so older published status isn't dropped by list_items(limit=500).
        conn.executemany(
            """
            INSERT INTO publish_queue (
                job_id, clip_id, video_path, title, caption, tags_json, platforms_json,
                status, attempts, max_attempts, dry_run, created_at, updated_at
            ) VALUES (
                ?, ?, ?, ?, ?, '[]', '[]', 'dry_run', 1, 3, 1,
                '2099-01-01T00:00:00+00:00', '2099-01-01T00:00:00+00:00'
            )
            """,
            [(f"filler_{i}", f"filler_clip_{i}", "/tmp/f.mp4", "F", "F") for i in range(510)],
        )

    with TestClient(app) as client:
        pending_clips = client.get("/api/clips").json()
        pending_ids = [c["clip_id"] for c in pending_clips]
        assert pending_ids == [
            "clip-pending",
            "clip-partial",
            "clip-failed",
            "clip-processing",
            "clip-unqueued",
        ]
        assert "clip-pub" not in pending_ids

        count_resp = client.get("/api/clips/count")
        assert count_resp.status_code == 200
        assert count_resp.json() == {"count": 5}

        all_count_resp = client.get("/api/clips/count?include_published=true")
        assert all_count_resp.status_code == 200
        assert all_count_resp.json() == {"count": 6}


def test_queue_priority_order_and_platform_health_endpoint(tmp_path: Path, monkeypatch) -> None:
    import httpx

    from app.publisher import MultiPlatformPublisher, ZernioClient

    settings = _make_settings(tmp_path).model_copy(
        update={
            "DRY_RUN": False,
            "ZERNIO_API_KEY": "z_pri_health",
            "ZERNIO_API_KEY_2": "z_sec_health",
        }
    )
    app = create_app(settings)
    svc = app.state.service

    out_dir = settings.OUTPUT_DIR / "priority_api"
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(("c82.mp4", "c95_long.mp4", "c95_short.mp4", "c60_part.mp4")):
        (out_dir / name).write_bytes(b"mp4")

    svc.queue.enqueue(
        clip_id="clip-82",
        video_path=str(out_dir / "c82.mp4"),
        caption="82 clip",
        viral_score=82.0,
        duration=45.0,
        dry_run=False,
    )
    svc.queue.enqueue(
        clip_id="clip-95-long",
        video_path=str(out_dir / "c95_long.mp4"),
        caption="95 long",
        viral_score=95.0,
        duration=50.0,
        dry_run=False,
    )
    svc.queue.enqueue(
        clip_id="clip-95-short",
        video_path=str(out_dir / "c95_short.mp4"),
        caption="95 short",
        viral_score=95.0,
        duration=30.0,
        dry_run=False,
    )
    part_item = svc.queue.enqueue(
        clip_id="clip-60-partial",
        video_path=str(out_dir / "c60_part.mp4"),
        caption="60 partial",
        viral_score=60.0,
        duration=60.0,
        dry_run=False,
    )
    svc.queue.mark_partial(
        part_item.job_id,
        external_post_id="z_part",
        error="youtube: uploadLimitExceeded",
        retryable=True,
        platform_results={
            "tiktok": {"status": "published"},
            "youtube": {"status": "failed", "error": "uploadLimitExceeded: Daily quota limit reached"},
        },
    )
    svc.queue.pause_publishing(platform="youtube", reason="Daily quota limit reached", pause_kind="quota")

    health_calls = {"pri": 0, "sec": 0}

    def _pri_health(request: httpx.Request) -> httpx.Response:
        health_calls["pri"] += 1
        return httpx.Response(
            200,
            json={
                "summary": {"total": 2, "healthy": 1, "warning": 1, "error": 0},
                "accounts": [
                    {
                        "accountId": "ig_1",
                        "platform": "instagram",
                        "username": "clipper.ig",
                        "status": "healthy",
                        "tokenValid": True,
                        "needsReconnect": False,
                        "canPost": True,
                        "issues": [],
                    },
                    {
                        "accountId": "tt_1",
                        "platform": "tiktok",
                        "username": "clipper.tt",
                        "status": "warning",
                        "tokenValid": True,
                        "needsReconnect": False,
                        "canPost": True,
                        "issues": ["Posting cooldown active"],
                        "recommendations": ["Space uploads further apart"],
                    },
                ],
            },
        )

    def _sec_health(request: httpx.Request) -> httpx.Response:
        health_calls["sec"] += 1
        return httpx.Response(
            200,
            json={
                "summary": {"total": 2, "healthy": 1, "warning": 0, "error": 1},
                "accounts": [
                    {
                        "accountId": "yt_1",
                        "platform": "youtube",
                        "username": "clipper.yt",
                        "status": "healthy",
                        "tokenValid": True,
                        "needsReconnect": False,
                        "canPost": True,
                        "issues": [],
                    },
                    {
                        "accountId": "fb_1",
                        "platform": "facebook",
                        "username": "Clipper FB",
                        "status": "error",
                        "tokenValid": False,
                        "needsReconnect": True,
                        "canPost": False,
                        "disconnectReason": "Page token revoked",
                        "issues": ["Reconnect Facebook page in Zernio"],
                    },
                ],
            },
        )

    def _make_pub(*a, **kw):
        return MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_pri_health)),
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=httpx.Client(transport=httpx.MockTransport(_sec_health)),
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)

    with TestClient(app) as client:
        q_items = client.get("/api/queue?active_only=true").json()
        assert [q["clip_id"] for q in q_items] == [
            "clip-60-partial",
            "clip-95-short",
            "clip-95-long",
            "clip-82",
        ]
        assert [q["viral_score"] for q in q_items] == [60.0, 95.0, 95.0, 82.0]
        assert [q["duration"] for q in q_items] == [60.0, 30.0, 50.0, 45.0]

        h1 = client.get("/api/platform-health")
        assert h1.status_code == 200
        d1 = h1.json()
        assert d1["cached"] is False
        assert health_calls == {"pri": 1, "sec": 1}

        plats = d1["platforms"]
        assert set(plats.keys()) == {"youtube", "facebook", "tiktok", "instagram"}
        assert plats["instagram"]["status"] == "healthy"
        assert plats["instagram"]["tokenStatus"] == "valid"
        assert plats["instagram"]["issues"] == []

        assert plats["tiktok"]["status"] == "warning"
        assert "Posting cooldown active" in plats["tiktok"]["issues"]
        assert "Space uploads further apart" in plats["tiktok"]["recommendations"]

        assert plats["facebook"]["status"] == "error"
        assert plats["facebook"]["tokenStatus"] == "invalid"
        assert plats["facebook"]["needsReconnect"] is True
        assert any("Page token revoked" in msg for msg in plats["facebook"]["issues"])

        # YouTube was healthy remotely, but local quota pause + queue error elevate it to warning with details.
        assert plats["youtube"]["status"] == "warning"
        assert plats["youtube"]["paused"] is True
        assert any("Daily quota limit reached" in msg for msg in plats["youtube"]["issues"])
        assert len(plats["youtube"]["recentErrors"]) == 1

        # Second call within 60s reuses remote health cache while merging live SQLite state.
        h2 = client.get("/api/platform-health").json()
        assert h2["cached"] is True
        assert health_calls == {"pri": 1, "sec": 1}

        # Resuming publishing clears YouTube pause immediately without invalidating remote cache.
        client.post("/api/queue/resume")
        h3 = client.get("/api/platform-health").json()
        assert h3["platforms"]["youtube"]["paused"] is False

        # Explicit refresh=true forces fresh remote /accounts/health fetch.
        h4 = client.get("/api/platform-health?refresh=true").json()
        assert h4["cached"] is False
        assert health_calls == {"pri": 2, "sec": 2}


def test_batch1_startup_crash_recovery_retry_409_and_queue_total_header(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = _make_settings(tmp_path)
    jobs_dir = settings.DATA_DIR / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    for jid, st_val in (("job_crash_run", "running"), ("job_crash_q", "queued"), ("job_ok", "completed")):
        job_obj = PipelineJobStatus(job_id=jid, source="vod.mp4", stage="select", status=st_val)
        (jobs_dir / f"{jid}.json").write_text(job_obj.model_dump_json(), encoding="utf-8")

    app = create_app(settings)
    svc = app.state.service
    monkeypatch.setattr(svc, "_source_worker_loop", lambda: None)
    monkeypatch.setattr(svc, "_scheduler_worker_loop", lambda *a: None)

    # Persisted running/queued jobs must be reconciled to failed on startup.
    for crashed_id in ("job_crash_run", "job_crash_q"):
        rec = svc.get_job(crashed_id)
        assert rec is not None
        assert rec.status == "failed"
        assert rec.error == "Interrupted by server restart"
        reloaded = PipelineJobStatus.model_validate_json((jobs_dir / f"{crashed_id}.json").read_text(encoding="utf-8"))
        assert reloaded.status == "failed"
    assert svc.get_job("job_ok").status == "completed"  # type: ignore[union-attr]

    # Seed processing item + 6 total active queue items (limit test + 409 retry guard + startup pub recovery)
    proc_item = svc.queue.enqueue(clip_id="crash-proc", video_path=str(settings.OUTPUT_DIR / "p.mp4"), caption="p")
    assert svc.queue.claim_next_due() is not None
    for idx in range(5):
        svc.queue.enqueue(clip_id=f"extra-{idx}", video_path=str(settings.OUTPUT_DIR / f"e_{idx}.mp4"), caption="e")

    # Pre-lifespan: retrying an active 'processing' item returns HTTP 409 Conflict.
    raw_retry = TestClient(app)
    resp_409 = raw_retry.post(f"/api/queue/{proc_item.job_id}/retry")
    assert resp_409.status_code == 409

    # Test X-Total-Count header + lifespan start_background_workers reconciling processing -> retry.
    with TestClient(app) as client:
        q_resp = client.get("/api/queue?active_only=true&limit=2")
        assert q_resp.status_code == 200
        assert len(q_resp.json()) == 2
        assert q_resp.headers.get("X-Total-Count") == "6"

        reconciled = svc.queue.get(proc_item.job_id)
        assert reconciled is not None and reconciled.status == "retry"

        retry_ok = client.post(f"/api/queue/{proc_item.job_id}/retry")
        assert retry_ok.status_code == 200
        assert retry_ok.json()["status"] == "pending"

        js_src = client.get("/static/app.js").text
        assert "Promise.allSettled(initialLoads)" in js_src
        assert "/api/queue?active_only=true&limit=500" in js_src
        assert "X-Total-Count" in js_src
        assert "daily_cap_bonus_today" in js_src
        assert "catch (err)" in js_src


def test_per_clip_temp_intermediates_cleaned_after_render(tmp_path: Path, monkeypatch) -> None:
    from app.service import PipelineService

    settings = _make_settings(tmp_path).model_copy(update={"DRY_RUN": True, "PREFER_QSV": False})
    svc = PipelineService(settings)

    def fake_ingest(source: str, work_dir: Path, *, settings=None) -> AudioIngestResult:
        audio = work_dir / "ingest_audio.mp3"
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"ID3")
        return AudioIngestResult(source=source, is_remote=False, audio_path=audio, duration=90.0, title="VOD")

    tx = TranscriptResult(
        language="en",
        duration=90.0,
        text="Clip one words",
        segments=[TranscriptSegment(id=0, start=0.0, end=50.0, text="Clip one words")],
        words=[TranscriptWord(word="Clip", start=1.0, end=1.5)],
    )

    def fake_select(*a, **kw):
        return [
            ClipCandidate(
                clip_id="clip_01",
                title="Test Clip",
                hook="Hook",
                start=0.0,
                end=40.0,
                duration=40.0,
                viral_score=88.0,
                reason="Peak",
            )
        ]

    created_raws: list[Path] = []
    created_aligns: list[Path] = []

    def fake_download(source, start, end, output_path: Path, *, settings=None) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"raw-bytes")
        created_raws.append(output_path)
        # Simulate sibling align audio & partial yt-dlp temp artifacts created during clip pass
        align = output_path.parent / f"{output_path.stem}_align.mp3"
        align.write_bytes(b"align-mp3")
        created_aligns.append(align)
        part_tmp = output_path.parent / f"{output_path.stem}.mp4.part"
        part_tmp.write_bytes(b"part")
        return output_path

    def fake_render(input_path, output_path: Path, framing_decisions, ass_path=None, **kwargs) -> RenderResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"rendered-mp4")
        return RenderResult(
            clip_id=str(kwargs.get("clip_id") or output_path.stem),
            output_path=str(output_path),
            ass_path=str(ass_path) if ass_path else None,
            width=1080,
            height=1920,
            duration=40.0,
            encoder_used="libx264",
            framing_mode="full_screen",
            preview_frames=[],
        )

    def fake_ass(words, s, e, p: Path, framing_mode: str = "full_screen") -> Path:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("[Script Info]\n", encoding="utf-8")
        return p

    monkeypatch.setattr("app.service.ingest_audio", fake_ingest)
    monkeypatch.setattr("app.service.transcribe_audio", lambda *a, **kw: tx)
    monkeypatch.setattr("app.service.select_viral_clips", fake_select)
    monkeypatch.setattr("app.service.download_clip_section", fake_download)
    monkeypatch.setattr(
        "app.service.analyze_framing",
        lambda *a, **kw: [FramingDecision(start=0.0, end=40.0, mode="full_screen")],
    )
    monkeypatch.setattr("app.service.generate_ass_subtitles", fake_ass)
    monkeypatch.setattr("app.service.render_vertical_clip", fake_render)

    job = svc.create_job(PipelineRequest(source="vod.mp4", max_clips=1, dry_run=True))
    completed = svc.run_job(job.job_id)
    assert completed.status == "completed"
    assert created_raws and not created_raws[0].exists()
    assert created_aligns and not created_aligns[0].exists()
    assert not list((settings.TEMP_DIR / job.job_id).glob("*_raw*"))


def test_vps_security_admin_token_upload_limit_and_path_allowlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings(tmp_path).model_copy(
        update={
            "ADMIN_TOKEN": "secret-vps-token",
            "UPLOAD_MAX_BYTES": 1024,
        }
    )
    app = create_app(settings)
    monkeypatch.setattr(app.state.service, "run_job", lambda job_id: app.state.service.get_job(job_id))

    with TestClient(app) as client:
        # Read endpoints stay accessible; mutating /api/* routes require auth token.
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/queue").status_code == 200
        assert client.post("/api/jobs", json={"source": "https://example.com/v.mp4"}).status_code == 401
        assert client.post("/api/source-queue", json={"urls": ["https://example.com/v.mp4"]}).status_code == 401

        auth_headers = {"Authorization": "Bearer secret-vps-token"}

        # Outside local paths and dangerous schemes must be rejected cleanly with 400.
        outside_file = tmp_path / "outside.mp4"
        outside_file.write_bytes(b"mp4")
        bad_local = client.post("/api/jobs", json={"source": str(outside_file)}, headers=auth_headers)
        assert bad_local.status_code == 400
        bad_scheme = client.post("/api/jobs", json={"source": "file:///etc/passwd"}, headers=auth_headers)
        assert bad_scheme.status_code == 400
        bad_sq = client.post("/api/source-queue", json={"urls": [str(outside_file)]}, headers=auth_headers)
        assert bad_sq.status_code == 400

        # Oversized upload returns 413 and deletes partial temp upload file.
        big_resp = client.post(
            "/api/upload",
            files={"file": ("too_big.mp4", b"A" * 2048, "video/mp4")},
            headers=auth_headers,
        )
        assert big_resp.status_code == 413
        uploads_dir = settings.TEMP_DIR / "uploads"
        assert not list(uploads_dir.glob("*too_big*"))

        # Valid upload within UPLOAD_MAX_BYTES succeeds and is accepted by /api/jobs.
        ok_upload = client.post(
            "/api/upload",
            files={"file": ("small.mp4", b"A" * 512, "video/mp4")},
            headers={"X-Admin-Token": "secret-vps-token"},
        )
        assert ok_upload.status_code == 200
        uploaded_source = ok_upload.json()["source"]
        ok_job = client.post("/api/jobs", json={"source": uploaded_source}, headers=auth_headers)
        assert ok_job.status_code == 202


def test_frontend_safe_http_url_helper_rejects_non_http_schemes() -> None:
    import subprocess

    app_js = Path("app/static/app.js").read_text(encoding="utf-8")
    assert "function safeHttpUrl(" in app_js
    assert "safeHttpUrl(info.platform_post_url)" in app_js
    assert "safeHttpUrl(info.post_url)" in app_js

    node_script = (
        app_js[app_js.index("function safeHttpUrl(") : app_js.index("\nfunction formatTimestamp(")]
        + "\nif (safeHttpUrl('https://youtu.be/abc') !== 'https://youtu.be/abc') process.exit(1);"
        + "\nif (safeHttpUrl('http://example.com/x') !== 'http://example.com/x') process.exit(1);"
        + "\nif (safeHttpUrl('javascript:alert(1)') !== '') process.exit(1);"
        + "\nif (safeHttpUrl('data:text/html,hi') !== '') process.exit(1);"
    )
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_safety_gate_approve_reject_and_startup_audit_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.service import PipelineService

    settings = _make_settings(tmp_path).model_copy(
        update={
            "SAFETY_GATE_ENABLED": True,
            "REQUIRE_MANUAL_APPROVAL": False,
        }
    )
    app = create_app(settings)
    svc: PipelineService = app.state.service

    out_dir = settings.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_a = out_dir / "clip_audit_approve.mp4"
    ass_a = out_dir / "clip_audit_approve.ass"
    mp4_b = out_dir / "clip_audit_reject.mp4"
    ass_b = out_dir / "clip_audit_reject.ass"
    mp4_clean = out_dir / "clip_audit_clean.mp4"
    for p in (mp4_a, mp4_b, mp4_clean):
        p.write_bytes(b"mp4-bytes")
    for p in (ass_a, ass_b):
        p.write_text("[Script Info]\n", encoding="utf-8")

    # Seed legacy-style pre-existing pending rows (one with triggers, one toxic, one clean)
    item_a = svc.queue.enqueue(
        clip_id="clip_audit_approve",
        video_path=str(mp4_a),
        title="Wild Scene with NPC at Night",
        caption="Wild scene with an npc outside the club",
        viral_score=95.0,
        dry_run=True,
    )
    item_b = svc.queue.enqueue(
        clip_id="clip_audit_reject",
        video_path=str(mp4_b),
        title="Cocaine Bag & Gunpoint Ambush",
        caption="Found coke during gunpoint shooting",
        viral_score=92.0,
        dry_run=True,
    )
    item_clean = svc.queue.enqueue(
        clip_id="clip_audit_clean",
        video_path=str(mp4_clean),
        title="Clean Racing Finish",
        caption="Photo finish lap 3",
        viral_score=80.0,
        dry_run=True,
    )

    # Mock pipeline job history containing an extra clip where REQUIRE_MANUAL_APPROVAL=True is also verified
    monkeypatch.setattr(svc, "_scheduler_worker_loop", lambda *a, **kw: None)
    monkeypatch.setattr(svc, "_source_worker_loop", lambda *a, **kw: None)

    with TestClient(app) as client:
        # Startup audit ran inside start_background_workers() -> flagged item_a & item_b, kept item_clean pending
        q_items = client.get("/api/queue?active_only=true").json()
        by_id = {row["job_id"]: row for row in q_items}
        assert by_id[item_a.job_id]["status"] == "needs_review"
        assert "mature_npc:npc" in by_id[item_a.job_id]["safety_flags"]
        assert by_id[item_b.job_id]["status"] == "needs_review"
        assert "drugs:cocaine" in by_id[item_b.job_id]["safety_flags"]
        assert by_id[item_clean.job_id]["status"] == "pending"

        # Cannot force publish when actionable queue contains only needs_review items vs processing clean first
        proc_clean = client.post("/api/queue/process").json()
        assert proc_clean["count"] == 1
        assert proc_clean["processed"][0]["job_id"] == item_clean.job_id

        # Now only needs_review clips remain -> process & force-publish must NOT touch them
        assert client.post("/api/queue/process").json()["count"] == 0
        assert client.post("/api/queue/force-publish-next").status_code == 409

        # Approve item_a -> moves back to 'pending' and keeps approved safety_status across re-audits
        app_resp = client.post(f"/api/queue/{item_a.job_id}/approve")
        assert app_resp.status_code == 200
        assert app_resp.json()["status"] == "pending"
        assert app_resp.json()["safety_status"] == "approved"
        assert client.post(f"/api/queue/{item_a.job_id}/approve").status_code == 409
        assert client.post("/api/queue/missing_id/approve").status_code == 404

        audit_again = client.post("/api/queue/audit-safety")
        assert audit_again.status_code == 200
        assert audit_again.json()["flagged_count"] == 0
        assert svc.queue.get(item_a.job_id).status == "pending"  # type: ignore[union-attr]

        # Reject item_b -> transitions to 'rejected' and deletes local MP4 & ASS immediately
        rej_resp = client.post(f"/api/queue/{item_b.job_id}/reject")
        assert rej_resp.status_code == 200
        assert rej_resp.json()["status"] == "rejected"
        assert not mp4_b.exists()
        assert not ass_b.exists()
        assert client.post(f"/api/queue/{item_b.job_id}/reject").status_code == 409

        # Rejected item no longer clutters active queue
        active_ids = {row["job_id"] for row in client.get("/api/queue?active_only=true").json()}
        assert item_b.job_id not in active_ids
        assert item_a.job_id in active_ids

        # Verify REQUIRE_MANUAL_APPROVAL holds even safe clips in needs_review when enabled
        svc.settings = svc.settings.model_copy(update={"REQUIRE_MANUAL_APPROVAL": True})
        held_safe = svc._enqueue_rendered_clip(
            pipeline_job_id="job_manual",
            candidate=ClipCandidate(
                clip_id="clip_manual_hold",
                title="Safe Victory Clip",
                hook="Nice finish",
                start=0.0,
                end=38.0,
                duration=38.0,
                viral_score=85.0,
                reason="Peak",
            ),
            render_res=RenderResult(
                clip_id="clip_manual_hold",
                output_path=str(mp4_a),
                width=1080,
                height=1920,
                duration=38.0,
                encoder_used="libx264",
                framing_mode="full_screen",
            ),
            platforms=["youtube"],
            dry_run=True,
        )
        assert held_safe.status == "needs_review"
        assert "manual_approval_required" in held_safe.safety_flags

        # Check Dashboard UI static markers for review badge & buttons
        js_text = client.get("/static/app.js").text
        css_text = client.get("/static/styles.css").text
        assert "NEEDS REVIEW" in js_text
        assert "/approve" in js_text
        assert "/reject" in js_text
        assert "safety-flag-chip" in js_text
        assert ".status-needs_review" in css_text
