"""End-to-end smoke tests exercising yt-dlp CLI dry-run, FastAPI lifecycle, ffprobe A/V sync, and SQLite queue."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.render import probe_qsv_support
from scripts.verify_e2e import (
    create_smoke_video,
    run_fastapi_e2e_pipeline,
    verify_ytdlp_cli_dry_run,
)


def test_ytdlp_version_and_cli_dry_run_path(tmp_path: Path) -> None:
    smoke_video = create_smoke_video(tmp_path / "ytdlp_fixture.mp4", duration=16.5, fps=24)
    report = verify_ytdlp_cli_dry_run(smoke_video)

    assert report["ytdlp_version"]
    assert report["ingest_cmd_flags_ok"] is True
    assert report["section_cmd_flags_ok"] is True
    assert report["simulated_ext"] == "mp4"


def test_e2e_dry_run_smoke_pipeline_and_ffprobe_metrics(tmp_path: Path) -> None:
    smoke_video = create_smoke_video(tmp_path / "smoke_split_38s.mp4", duration=38.0, fps=30)
    preview_dir = tmp_path / "preview_pngs"

    report = run_fastapi_e2e_pipeline(
        smoke_video,
        tmp_path / "server_run",
        prefer_qsv=True,
        preview_dir=preview_dir,
    )

    assert report["health"]["status"] == "ok"
    assert report["health"]["dry_run"] is True
    assert report["health"]["ytdlp_available"] is True
    assert report["queue_processed"]["count"] == 1
    assert report["queue_processed"]["dry_run"] is True
    assert report["queue_processed"]["processed"][0]["status"] == "dry_run"
    assert len(report["warnings"]) >= 2

    assert len(report["rendered_metrics"]) == 1
    metrics = report["rendered_metrics"][0]
    assert metrics["width"] == 1080
    assert metrics["height"] == 1920
    assert metrics["video_codec"] == "h264"
    assert metrics["audio_codec"] == "aac"
    assert 35.0 <= metrics["video_duration"] <= 120.0
    assert 35.0 <= metrics["audio_duration"] <= 120.0
    assert metrics["ass_dialogue_count"] >= 40
    assert metrics["av_duration_delta"] <= 0.15
    assert metrics["av_start_delta"] <= 0.10
    assert metrics["framing_mode"] == "split_screen"

    expected_encoder = "h264_qsv" if probe_qsv_support() else "libx264"
    assert metrics["encoder_used"] == expected_encoder

    assert len(report["preview_frames"]) >= 3
    for frame in report["preview_frames"]:
        assert Path(frame).is_file()

    # Re-open SQLite DB through a fresh FastAPI instance to confirm queue persistence across restarts.
    reopened_settings = Settings(
        DRY_RUN=True,
        DATA_DIR=tmp_path / "server_run" / "data",
        OUTPUT_DIR=tmp_path / "server_run" / "output",
        TEMP_DIR=tmp_path / "server_run" / "temp",
        SQLITE_DB_PATH=Path(report["db_path"]),
    )
    reopened_app = create_app(reopened_settings)
    with TestClient(reopened_app) as client:
        persisted_queue = client.get("/api/queue")
        assert persisted_queue.status_code == 200
        items = persisted_queue.json()
        assert len(items) == 1
        assert items[0]["status"] == "dry_run"
        assert items[0]["creator"] == "ApexClipper"
        assert items[0]["game"] == "Valorant"
