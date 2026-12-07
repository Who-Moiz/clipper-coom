"""Unit and integration tests for persistent PublishQueue and dual-account Zernio publishing."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.config import Settings
from app.models import ClipCandidate, PipelineJobStatus, PublishItem, RenderResult
from app.publisher import (
    DEFAULT_OPTIMAL_HOURS,
    DEFAULT_PUBLISH_PLATFORMS,
    MultiPlatformPublisher,
    PublishQueue,
    PublishRetryConflictError,
    ZernioClient,
    ZernioPublishError,
    build_post_caption,
    compute_optimal_posting_hours,
    find_next_optimal_slot,
    process_queue_batch,
)
from app.service import PipelineService, PublishForceError


def _create_dummy_video(path: Path, content: bytes = b"fake-mp4-data") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_queue_persistence_and_deduplication_across_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "publisher.db"
    video = _create_dummy_video(tmp_path / "clip1.mp4")

    q1 = PublishQueue(db_path)
    first = q1.enqueue(
        clip_id="clip-001",
        video_path=str(video),
        caption="Crazy endgame play",
        creator="Shroud",
        game="Valorant",
        tags=["clutch", "ace"],
        platforms=["tiktok", "youtube"],
        dry_run=True,
    )
    duplicate = q1.enqueue(
        clip_id="clip-001",
        video_path=str(video),
        caption="Different caption should deduplicate",
    )
    assert duplicate.job_id == first.job_id
    assert len(q1.list_items()) == 1

    conn = sqlite3.connect(str(db_path))
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
    finally:
        conn.close()

    q2 = PublishQueue(db_path)
    loaded = q2.get(first.job_id)
    assert loaded is not None
    assert loaded.clip_id == "clip-001"
    assert loaded.creator == "Shroud"
    assert loaded.game == "Valorant"
    assert loaded.tags == ["clutch", "ace"]
    assert loaded.platforms == ["tiktok", "youtube"]
    assert loaded.status == "pending"
    assert loaded.dry_run is True


def test_queue_retry_exponential_backoff_to_terminal_failure(tmp_path: Path) -> None:
    db_path = tmp_path / "retry.db"
    queue = PublishQueue(db_path)
    item = queue.enqueue(
        clip_id="clip-retry",
        video_path=str(_create_dummy_video(tmp_path / "retry.mp4")),
        caption="Retry test",
        max_attempts=3,
    )

    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    claimed1 = queue.claim_next_due(now=t0)
    assert claimed1 is not None
    assert claimed1.status == "processing"

    retry1 = queue.mark_failed_or_retry(
        item.job_id,
        error="HTTP 429 rate limited",
        retryable=True,
        base_backoff_seconds=5,
        now=t0,
    )
    assert retry1.status == "retry"
    assert retry1.attempts == 1
    assert retry1.next_retry_at is not None
    assert datetime.fromisoformat(retry1.next_retry_at) == t0 + timedelta(seconds=5)

    assert queue.claim_next_due(now=t0 + timedelta(seconds=4)) is None

    claimed2 = queue.claim_next_due(now=t0 + timedelta(seconds=5))
    assert claimed2 is not None
    assert claimed2.job_id == item.job_id

    retry2 = queue.mark_failed_or_retry(
        item.job_id,
        error="HTTP 503 unavailable",
        retryable=True,
        base_backoff_seconds=5,
        now=t0 + timedelta(seconds=5),
    )
    assert retry2.status == "retry"
    assert retry2.attempts == 2
    assert retry2.next_retry_at is not None
    assert datetime.fromisoformat(retry2.next_retry_at) == t0 + timedelta(seconds=15)

    assert queue.claim_next_due(now=t0 + timedelta(seconds=14)) is None
    claimed3 = queue.claim_next_due(now=t0 + timedelta(seconds=15))
    assert claimed3 is not None

    failed = queue.mark_failed_or_retry(
        item.job_id,
        error="HTTP 502 bad gateway",
        retryable=True,
        base_backoff_seconds=5,
        now=t0 + timedelta(seconds=15),
    )
    assert failed.status == "failed"
    assert failed.attempts == 3
    assert failed.next_retry_at is None

    assert queue.claim_next_due(now=t0 + timedelta(hours=1)) is None
    reset_item = queue.reset_for_retry(item.job_id)
    assert reset_item is not None
    assert reset_item.status == "pending"
    assert reset_item.attempts == 0
    assert reset_item.last_error is None
    assert queue.claim_next_due(now=t0 + timedelta(hours=1)) is not None


def test_queue_non_retryable_failure_immediately_terminates(tmp_path: Path) -> None:
    queue = PublishQueue(tmp_path / "non_retry.db")
    item = queue.enqueue(
        clip_id="clip-401",
        video_path=str(_create_dummy_video(tmp_path / "401.mp4")),
        caption="Auth error clip",
        max_attempts=3,
    )

    queue.claim_next_due()
    failed = queue.mark_failed_or_retry(
        item.job_id,
        error="HTTP 401 unauthorized",
        retryable=False,
    )
    assert failed.status == "failed"
    assert failed.attempts == 1
    assert failed.next_retry_at is None
    assert queue.claim_next_due() is None


def test_dry_run_default_enforces_zero_http_requests(tmp_path: Path) -> None:
    video = _create_dummy_video(tmp_path / "dry.mp4", content=b"dry-run-bytes")
    queue = PublishQueue(tmp_path / "dry.db")

    item = queue.enqueue(
        clip_id="clip-dry",
        video_path=str(video),
        title="Winning clip!",
        description="Clutch moment in ranked.",
        caption="Winning clip!",
        creator="AceCreator",
        game="Apex Legends",
        tags=["gaming", "#Winning"],
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    def _forbid_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected outbound HTTP request in DRY_RUN mode: {request.url}")

    transport = httpx.MockTransport(_forbid_network)
    settings = Settings(_env_file=None, DRY_RUN=True)
    assert settings.DRY_RUN is True

    with httpx.Client(transport=transport) as http_client:
        publisher = MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=http_client,
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=http_client,
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )
        processed = process_queue_batch(queue, publisher, max_items=10)

    assert len(processed) == 1
    done = processed[0]
    assert done.job_id == item.job_id
    assert done.status == "dry_run"
    assert done.dry_run is True
    assert done.attempts == 1
    for plat in DEFAULT_PUBLISH_PLATFORMS:
        assert done.platform_results[plat]["status"] == "dry_run"
    assert video.is_file()


def test_missing_video_fails_non_retryably(tmp_path: Path) -> None:
    queue = PublishQueue(tmp_path / "missing.db")
    queue.enqueue(
        clip_id="clip-missing",
        video_path=str(tmp_path / "does_not_exist.mp4"),
        caption="Missing file",
        platforms=["tiktok", "instagram"],
        dry_run=False,
    )
    client = ZernioClient(settings=Settings(_env_file=None, DRY_RUN=False, ZERNIO_API_KEY="z_key"))
    processed = process_queue_batch(queue, client, max_items=10)
    assert len(processed) == 1
    assert processed[0].status == "failed"
    assert processed[0].attempts == 1
    assert "not found" in (processed[0].last_error or "").lower()


def test_build_post_caption_deduplicates_hashtags() -> None:
    caption = build_post_caption(
        "Insane 1v3 clutch #Valorant!",
        creator="TenZ",
        game="Valorant",
        tags=["#tenz", "Clutch Plays", "ace"],
    )
    assert caption.startswith("Insane 1v3 clutch #Valorant!")
    assert "#TenZ" in caption
    assert "#ClutchPlays" in caption
    assert "#ace" in caption
    assert caption.lower().count("#valorant") == 1
    assert caption.lower().count("#tenz") == 1


def test_sanitize_publish_text_softens_triggers_and_preserves_hashtags(tmp_path: Path) -> None:
    from app.publisher import sanitize_publish_text

    raw = "THEY'RE SHOOTING FOR REAL! [ __ ] This Robbery & Cocaine Scam f***s #KillStreak #DeadByDaylight @Creator_1 https://example.com/kill"
    sanitized = sanitize_publish_text(raw)
    assert "FIRING" in sanitized
    assert "Heist" in sanitized
    assert "Contraband" in sanitized
    assert "Trick" in sanitized
    assert "[ __ ]" not in sanitized
    assert "shooting" not in sanitized.lower()
    assert "robbery" not in sanitized.lower()
    assert "cocaine" not in sanitized.lower()
    assert "scam" not in sanitized.lower()
    assert "#KillStreak" in sanitized
    assert "#DeadByDaylight" in sanitized
    assert "@Creator_1" in sanitized
    assert "https://example.com/kill" in sanitized

    video = _create_dummy_video(tmp_path / "sanitized.mp4")
    queue = PublishQueue(tmp_path / "sanitized.db")
    item = queue.enqueue(
        clip_id="clip-sanitized",
        video_path=str(video),
        title="Speed Robs Bank During Gunfight & Murder Plot",
        description="That [ __ ] was crazy! Dying after shooting in the shootout #KillSwitch #GTA6",
        caption="Speed Robs Bank",
        creator="IShowSpeed",
        game="GTA 6",
        tags=["GTA6"],
        platforms=["tiktok", "youtube"],
        dry_run=True,
    )
    client = ZernioClient(settings=Settings(_env_file=None, DRY_RUN=True))
    res = client.publish(item)
    formatted = str(res["formatted_caption"])
    assert "Raids Bank" in formatted
    assert "Showdown" in formatted
    assert "Takedown" in formatted
    assert "[ __ ]" not in formatted
    assert "Fading after firing in the showdown" in formatted
    assert "#KillSwitch" in formatted
    assert "#GTA6" in formatted


def test_zernio_create_post_visibility_and_reel_flags(tmp_path: Path) -> None:
    video = _create_dummy_video(tmp_path / "flags.mp4", content=b"flag-bytes")
    queue = PublishQueue(tmp_path / "flags.db")
    short_item = queue.enqueue(
        clip_id="clip-short-45s",
        clip_start=10.0,
        clip_end=55.0,
        video_path=str(video),
        title="Short 45s Clip",
        description="Clean highlight",
        caption="Short 45s Clip",
        tags=["gaming"],
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    long_item = queue.enqueue(
        clip_id="clip-long-105s",
        clip_start=100.0,
        clip_end=205.0,
        video_path=str(video),
        title="Long 105s Clip",
        description="Extended highlight",
        caption="Long 105s Clip",
        tags=["gaming"],
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    post_bodies: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.test/up", "publicUrl": "https://cdn.zernio.com/v.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if request.method == "POST" and str(request.url).endswith("/posts"):
            post_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(201, json={"post": {"_id": f"p_{len(post_bodies)}", "platforms": []}})
        return httpx.Response(404)

    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        ZERNIO_API_KEY="z_key",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
        ZERNIO_INSTAGRAM_ID="acc_ig",
        ZERNIO_YOUTUBE_ID="acc_yt",
        ZERNIO_FACEBOOK_ID="acc_fb",
    )
    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = ZernioClient(settings=settings, client=http_client)
        client.publish(short_item)
        client.publish(long_item)

    assert len(post_bodies) == 2
    short_plats = {p["platform"]: p["platformSpecificData"] for p in post_bodies[0]["platforms"]}  # type: ignore[index]
    assert short_plats["tiktok"]["tiktokSettings"]["draft"] is False
    assert short_plats["tiktok"]["tiktokSettings"]["privacyLevel"] == "PUBLIC_TO_EVERYONE"
    assert short_plats["tiktok"]["tiktokSettings"]["contentPreviewConfirmed"] is True
    assert short_plats["tiktok"]["tiktokSettings"]["expressConsentGiven"] is True
    assert short_plats["instagram"] == {"shareToFeed": True}
    assert short_plats["youtube"]["visibility"] == "public"
    assert short_plats["youtube"]["madeForKids"] is False
    assert short_plats["youtube"]["containsSyntheticMedia"] is False
    assert short_plats["facebook"] == {"contentType": "reel"}

    long_plats = {p["platform"]: p["platformSpecificData"] for p in post_bodies[1]["platforms"]}  # type: ignore[index]
    assert long_plats["facebook"] == {}


@pytest.mark.parametrize(
    ("status_code", "expected_status", "expected_retryable"),
    [
        (429, "retry", True),
        (500, "retry", True),
        (503, "retry", True),
        (400, "failed", False),
        (401, "failed", False),
        (403, "failed", False),
        (404, "failed", False),
    ],
)
def test_zernio_http_error_classification(
    tmp_path: Path,
    status_code: int,
    expected_status: str,
    expected_retryable: bool,
) -> None:
    video = _create_dummy_video(tmp_path / f"err_{status_code}.mp4")
    queue = PublishQueue(tmp_path / f"err_{status_code}.db")
    queue.enqueue(
        clip_id=f"clip-{status_code}",
        video_path=str(video),
        caption="Error test",
        platforms=["tiktok"],
        dry_run=False,
        max_attempts=3,
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.test/up", "publicUrl": "https://cdn.zernio/v.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(status_code, json={"error": f"status {status_code}"})

    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        ZERNIO_API_KEY="z_key",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
    )
    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = ZernioClient(settings=settings, client=http_client)
        with pytest.raises(ZernioPublishError) as exc_info:
            client.publish(queue.list_items()[0])
        assert exc_info.value.retryable is expected_retryable

        processed = process_queue_batch(queue, client, max_items=5, base_backoff_seconds=5)

    assert len(processed) == 1
    assert processed[0].status == expected_status
    assert processed[0].attempts == 1


def test_zernio_network_error_is_retryable(tmp_path: Path) -> None:
    video = _create_dummy_video(tmp_path / "neterr.mp4")
    queue = PublishQueue(tmp_path / "neterr.db")
    queue.enqueue(
        clip_id="clip-neterr",
        video_path=str(video),
        caption="Network glitch",
        platforms=["tiktok"],
        dry_run=False,
        max_attempts=3,
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        ZERNIO_API_KEY="z_key",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
    )
    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = ZernioClient(settings=settings, client=http_client)
        processed = process_queue_batch(queue, client, max_items=5, base_backoff_seconds=5)

    assert len(processed) == 1
    assert processed[0].status == "retry"
    assert processed[0].attempts == 1
    assert "network error" in (processed[0].last_error or "").lower()


def test_item_level_dry_run_skips_http_even_when_settings_live(tmp_path: Path) -> None:
    video = _create_dummy_video(tmp_path / "item_dry.mp4")
    queue = PublishQueue(tmp_path / "item_dry.db")
    queue.enqueue(
        clip_id="clip-item-dry",
        video_path=str(video),
        caption="Item dry run",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=True,
    )

    def _forbid_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Should not send HTTP request for item.dry_run=True: {request.url}")

    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        ZERNIO_API_KEY="live-key-1",
        ZERNIO_API_KEY_2="live-key-2",
    )
    with httpx.Client(transport=httpx.MockTransport(_forbid_network)) as http_client:
        publisher = MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(settings=settings, client=http_client, api_key=settings.ZERNIO_API_KEY),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=http_client,
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )
        processed = process_queue_batch(queue, publisher)

    assert len(processed) == 1
    assert processed[0].status == "dry_run"
    assert processed[0].dry_run is True


def test_live_mode_missing_credentials_fails_non_retryably(tmp_path: Path) -> None:
    video = _create_dummy_video(tmp_path / "nocreds.mp4")
    queue = PublishQueue(tmp_path / "nocreds.db")
    queue.enqueue(
        clip_id="clip-nocreds",
        video_path=str(video),
        caption="Missing creds",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    settings = Settings(_env_file=None, DRY_RUN=False, ZERNIO_API_KEY="", ZERNIO_API_KEY_2="")
    publisher = MultiPlatformPublisher(settings=settings)
    processed = process_queue_batch(queue, publisher)
    assert len(processed) == 1
    assert processed[0].status == "failed"
    assert processed[0].attempts == 1
    assert "api key" in (processed[0].last_error or "").lower()


def test_thread_safe_claim_next_due_and_deduplicate_false(tmp_path: Path) -> None:
    video = _create_dummy_video(tmp_path / "concurrent.mp4")
    queue = PublishQueue(tmp_path / "concurrent.db")

    first = queue.enqueue(clip_id="same-clip", video_path=str(video), caption="First", deduplicate=False)
    second = queue.enqueue(clip_id="same-clip", video_path=str(video), caption="Second", deduplicate=False)
    assert first.job_id != second.job_id

    for idx in range(10):
        queue.enqueue(clip_id=f"thread-clip-{idx}", video_path=str(video), caption=f"Clip {idx}")

    def _claim_worker(_: int) -> list[str]:
        claimed_ids: list[str] = []
        while True:
            claimed = queue.claim_next_due()
            if claimed is None:
                break
            claimed_ids.append(claimed.job_id)
        return claimed_ids

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_claim_worker, range(4)))

    all_claimed = [job_id for sub in results for job_id in sub]
    assert len(all_claimed) == 12
    assert len(set(all_claimed)) == 12


def test_zernio_tiktok_and_instagram_presign_upload_and_post(tmp_path: Path) -> None:
    video = _create_dummy_video(tmp_path / "zernio_clip.mp4", content=b"zernio-bytes")
    queue = PublishQueue(tmp_path / "zernio.db")
    item = queue.enqueue(
        clip_id="clip-zernio",
        video_path=str(video),
        title="Wild 1v4 Clutch",
        description="Watch until the final second!",
        caption="Wild 1v4 Clutch",
        creator="TenZ",
        game="Valorant",
        tags=["valorant", "clutch"],
        platforms=["tiktok", "instagram"],
        dry_run=False,
    )

    calls: list[tuple[str, str]] = []
    post_bodies: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.method == "GET" and str(request.url) == "https://zernio.com/api/v1/accounts":
            assert request.headers.get("authorization") == "Bearer z_secret_key"
            return httpx.Response(
                200,
                json={
                    "accounts": [
                        {"_id": "acc_ig_1", "platform": "instagram", "username": "clipper.coom"},
                        {"_id": "acc_tt_2", "platform": "tiktok", "username": "clipper.coomm"},
                    ]
                },
            )
        if request.method == "POST" and str(request.url) == "https://zernio.com/api/v1/media/presign":
            presign_req = json.loads(request.content.decode("utf-8"))
            assert presign_req["filename"] == "zernio_clip.mp4"
            assert presign_req["contentType"] == "video/mp4"
            assert presign_req["size"] == len(b"zernio-bytes")
            return httpx.Response(
                200,
                json={
                    "uploadUrl": "https://r2.example.test/presigned/zernio_clip.mp4",
                    "publicUrl": "https://cdn.zernio.com/zernio_clip.mp4",
                },
            )
        if request.method == "PUT" and str(request.url) == "https://r2.example.test/presigned/zernio_clip.mp4":
            assert "authorization" not in {k.lower() for k in request.headers.keys()}
            assert request.headers.get("content-type") == "video/mp4"
            assert request.content == b"zernio-bytes"
            return httpx.Response(200, headers={"ETag": '"etag123"'})
        if request.method == "POST" and str(request.url) == "https://zernio.com/api/v1/posts":
            body = json.loads(request.content.decode("utf-8"))
            post_bodies.append(body)
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "zernio_post_77",
                        "status": "published",
                        "platforms": [
                            {"platform": "tiktok", "status": "published", "platformPostId": "tt_99"},
                            {"platform": "instagram", "status": "published", "platformPostId": "ig_88"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        ZERNIO_API_KEY="z_secret_key",
        ZERNIO_API_URL="https://zernio.com/api/v1",
    )
    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = ZernioClient(settings=settings, client=http_client)
        res = client.publish(item)

    assert len(calls) == 4
    assert res["post_id"] == "zernio_post_77"
    assert res["platform_results"]["tiktok"]["status"] == "published"
    assert res["platform_results"]["tiktok"]["account_id"] == "acc_tt_2"
    assert res["platform_results"]["instagram"]["status"] == "published"
    assert res["platform_results"]["instagram"]["account_id"] == "acc_ig_1"
    body = post_bodies[0]
    assert body["publishNow"] is True
    assert body["mediaItems"] == [{"type": "video", "url": "https://cdn.zernio.com/zernio_clip.mp4"}]
    assert "Wild 1v4 Clutch" in str(body["content"])
    assert "Watch until the final second!" in str(body["content"])
    assert "Creator: TenZ" in str(body["content"])
    assert "#Valorant" in str(body["content"])


def test_two_zernio_routing_for_all_four_platforms_and_side_by_side_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MIN_DELAY_MINUTES=90,
        PUBLISH_MAX_DELAY_MINUTES=140,
        SMART_SCHEDULER_ENABLED=False,
        ZERNIO_API_KEY="z_primary_key",
        ZERNIO_API_KEY_2="z_secondary_key",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    video_1 = _create_dummy_video(settings.OUTPUT_DIR / "dual_1.mp4", content=b"dual-bytes-1")
    video_2 = _create_dummy_video(settings.OUTPUT_DIR / "dual_2.mp4", content=b"dual-bytes-2")
    service.queue.enqueue(
        clip_id="clip-dual-1",
        video_path=str(video_1),
        title="Insane 4-Platform Moment",
        description="Full narrative arc with huge payoff",
        caption="Insane 4-Platform Moment",
        creator="IShowSpeed",
        game="GTA 6",
        tags=["gta6", "#viral", "rage"],
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    service.queue.enqueue(
        clip_id="clip-dual-2",
        video_path=str(video_2),
        title="Second Clip",
        description="Second moment",
        caption="Second Clip",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    events: list[str] = []
    secondary_posts: list[dict[str, object]] = []

    def _primary_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and str(request.url) == "https://zernio.com/api/v1/accounts":
            assert request.headers.get("authorization") == "Bearer z_primary_key"
            return httpx.Response(
                200,
                json=[
                    {"_id": "z_acc_tt", "platform": "tiktok", "isActive": True},
                    {"_id": "z_acc_ig", "platform": "instagram", "isActive": True},
                ],
            )
        if str(request.url) == "https://zernio.com/api/v1/media/presign":
            # When clip 2 starts uploading, clip 1 must ALREADY be deleted side-by-side!
            if "dual_2" in request.content.decode("utf-8"):
                assert not video_1.exists(), "Clip 1 MP4 must be deleted immediately before Clip 2 runs"
                events.append("clip1_deleted_before_clip2")
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.primary.test/up", "publicUrl": "https://cdn.zernio.com/p.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if str(request.url) == "https://zernio.com/api/v1/posts":
            assert request.headers.get("authorization") == "Bearer z_primary_key"
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "z1_post",
                        "platforms": [
                            {"platform": "tiktok", "status": "published", "platformPostId": "tt_1"},
                            {"platform": "instagram", "status": "published", "platformPostId": "ig_1"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    def _secondary_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and str(request.url) == "https://zernio.com/api/v1/accounts":
            assert request.headers.get("authorization") == "Bearer z_secondary_key"
            return httpx.Response(
                200,
                json=[
                    {"_id": "z_acc_yt", "platform": "youtube", "isActive": True},
                    {"_id": "z_acc_fb", "platform": "facebook", "isActive": True},
                ],
            )
        if str(request.url) == "https://zernio.com/api/v1/media/presign":
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.secondary.test/up", "publicUrl": "https://cdn.zernio.com/s.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if str(request.url) == "https://zernio.com/api/v1/posts":
            assert request.headers.get("authorization") == "Bearer z_secondary_key"
            body = json.loads(request.content.decode("utf-8"))
            secondary_posts.append(body)
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "z2_post",
                        "platforms": [
                            {"platform": "youtube", "status": "published", "platformPostId": "yt_1"},
                            {"platform": "facebook", "status": "published", "platformPostId": "fb_1"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    seen_delays: list[int] = []

    def _fixed_drip_delay(lo: int, hi: int) -> int:
        assert lo == 90 * 60
        assert hi == 140 * 60
        seen_delays.append(6000)
        return 6000

    with (
        httpx.Client(transport=httpx.MockTransport(_primary_handler)) as z1_http,
        httpx.Client(transport=httpx.MockTransport(_secondary_handler)) as z2_http,
    ):
        pub = MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=z1_http,
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=z2_http,
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )
        monkeypatch.setattr("app.service.MultiPlatformPublisher", lambda *a, **kw: pub)

        # Cycle 1: strictly ONE clip publishes across all 4 platforms, deletes locally, and schedules Clip 2.
        processed_1, eff_dry = service.process_queue(
            max_items=5,
            dry_run=False,
            now=t0,
            delay_fn=_fixed_drip_delay,
        )
        assert eff_dry is False
        assert len(processed_1) == 1
        assert processed_1[0].clip_id == "clip-dual-1"
        assert not video_1.exists(), "Clip 1 MP4 must be deleted immediately after full publish"
        assert video_2.is_file(), "Clip 2 must still be waiting for randomized drip schedule"
        assert seen_delays == [6000]

        clip2_row = service.queue.list_items(limit=10)[0]
        assert clip2_row.clip_id == "clip-dual-2"
        assert clip2_row.next_attempt_at == (t0 + timedelta(seconds=6000)).isoformat()

        # Premature cycle before drip timer elapses processes nothing.
        premature, _ = service.process_queue(dry_run=False, now=t0 + timedelta(minutes=20))
        assert premature == []

        # Cycle 2 once due: publishes Clip 2 and verifies Clip 1 was already deleted before Clip 2 uploaded.
        processed_2, _ = service.process_queue(
            dry_run=False,
            now=t0 + timedelta(seconds=6000),
            delay_fn=_fixed_drip_delay,
        )

    assert len(processed_2) == 1
    assert processed_2[0].clip_id == "clip-dual-2"
    assert "clip1_deleted_before_clip2" in events
    assert not video_1.exists()
    assert not video_2.exists()
    done = processed_1[0]
    assert done.status == "published"
    assert done.platform_results["tiktok"]["provider"] == "zernio"
    assert done.platform_results["instagram"]["provider"] == "zernio"
    assert done.platform_results["youtube"]["provider"] == "zernio_2"
    assert done.platform_results["facebook"]["provider"] == "zernio_2"
    assert done.platform_results["youtube"]["account_id"] == "z_acc_yt"
    assert done.platform_results["facebook"]["account_id"] == "z_acc_fb"

    sec_body = secondary_posts[0]
    assert {p["platform"] for p in sec_body["platforms"]} == {"youtube", "facebook"}
    assert "Insane 4-Platform Moment" in str(sec_body["content"])
    assert "Creator: IShowSpeed" in str(sec_body["content"])
    assert "Game: GTA 6" in str(sec_body["content"])
    assert "gta6" in sec_body["tags"]
    yt_cfg = next(p for p in sec_body["platforms"] if p["platform"] == "youtube")
    assert yt_cfg["platformSpecificData"]["title"] == "Insane 4-Platform Moment"
    assert yt_cfg["platformSpecificData"]["visibility"] == "public"
    assert yt_cfg["platformSpecificData"]["madeForKids"] is False


def test_two_zernio_error_isolation_and_retry_skips_succeeded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MIN_DELAY_MINUTES=90,
        PUBLISH_MAX_DELAY_MINUTES=140,
        SMART_SCHEDULER_ENABLED=False,
        ZERNIO_API_KEY="z_primary_key",
        ZERNIO_API_KEY_2="z_secondary_key",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
        ZERNIO_INSTAGRAM_ID="acc_ig",
        ZERNIO_YOUTUBE_ID="acc_yt",
        ZERNIO_FACEBOOK_ID="acc_fb",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    video = _create_dummy_video(settings.OUTPUT_DIR / "iso_zernio.mp4", content=b"iso-bytes")
    service.queue.enqueue(
        clip_id="clip-iso-zernio",
        video_path=str(video),
        title="Isolation Clip",
        description="Checks isolation between primary and secondary Zernio",
        caption="Isolation Clip",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    state = {"z1_fail": True, "z1_calls": 0, "z2_calls": 0}

    def _z1_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            state["z1_calls"] += 1
            if state["z1_fail"]:
                return httpx.Response(503, json={"error": "primary temporarily unavailable"})
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.p.test/up", "publicUrl": "https://cdn.zernio.com/p.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(
            201,
            json={
                "post": {
                    "_id": "z1_ok",
                    "platforms": [
                        {"platform": "tiktok", "status": "published", "platformPostId": "tt_ok"},
                        {"platform": "instagram", "status": "published", "platformPostId": "ig_ok"},
                    ],
                }
            },
        )

    def _z2_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            state["z2_calls"] += 1
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.s.test/up", "publicUrl": "https://cdn.zernio.com/s.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(
            201,
            json={
                "post": {
                    "_id": "z2_ok",
                    "platforms": [
                        {"platform": "youtube", "status": "published", "platformPostId": "yt_ok"},
                        {"platform": "facebook", "status": "published", "platformPostId": "fb_ok"},
                    ],
                }
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(_z1_handler)) as z1_http,
        httpx.Client(transport=httpx.MockTransport(_z2_handler)) as z2_http,
    ):
        pub = MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=z1_http,
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=z2_http,
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )
        monkeypatch.setattr("app.service.MultiPlatformPublisher", lambda *a, **kw: pub)

        first, _ = service.process_queue(max_items=5, dry_run=False)
        assert len(first) == 1
        partial = first[0]
        assert partial.status == "partial"
        assert partial.platform_results["youtube"]["status"] == "published"
        assert partial.platform_results["facebook"]["status"] == "published"
        assert partial.platform_results["tiktok"]["status"] == "failed"
        assert partial.platform_results["instagram"]["status"] == "failed"
        assert video.is_file(), "Local MP4 must stay on partial failure"
        assert state["z1_calls"] == 1
        assert state["z2_calls"] == 1

        state["z1_fail"] = False
        service.queue.reset_for_retry(partial.job_id)
        second, _ = service.process_queue(max_items=5, dry_run=False)
        assert len(second) == 1
        done = second[0]
        assert done.status == "published"
        assert state["z1_calls"] == 2
        assert state["z2_calls"] == 1
        assert not video.exists(), "Local MP4 should be deleted once all 4 platforms succeed"


def _setup_cleanup_service(
    tmp_path: Path,
    *,
    delete_after_publish: bool = True,
    dry_run: bool = False,
    item_dry_run: bool = False,
) -> tuple[PipelineService, Path, str]:
    settings = Settings(
        _env_file=None,
        DRY_RUN=dry_run,
        DELETE_AFTER_PUBLISH=delete_after_publish,
        ZERNIO_API_KEY="z_key_1",
        ZERNIO_API_KEY_2="z_key_2",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    video = _create_dummy_video(settings.OUTPUT_DIR / "clip_cleanup.mp4", content=b"cleanup-video")
    item = service.queue.enqueue(
        clip_id="clip-cleanup",
        video_path=str(video),
        title="Cleanup Clip",
        description="Cleanup behavior check",
        caption="Cleanup Clip",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=item_dry_run,
    )
    service._save_job(
        PipelineJobStatus(
            job_id="job_cleanup",
            source="local.mp4",
            stage="queue",
            status="completed",
            rendered_clips=[
                RenderResult(
                    clip_id="clip-cleanup",
                    output_path=str(video),
                    width=1080,
                    height=1920,
                    duration=40.0,
                    encoder_used="libx264",
                    framing_mode="split_screen",
                )
            ],
        )
    )
    return service, video, item.job_id


def test_delete_after_publish_removes_file_and_handles_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, video, job_id = _setup_cleanup_service(tmp_path, delete_after_publish=True, dry_run=False)

    class _FakeAllPublished:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def publish(self, item):
            return {
                "dry_run": False,
                "external_post_id": "zernio_2:z2, zernio:z1",
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": DEFAULT_PUBLISH_PLATFORMS,
                "failed_platforms": [],
                "partial": False,
                "all_failed": False,
                "platform_results": {
                    p: {
                        "provider": "zernio_2" if p in {"youtube", "facebook"} else "zernio",
                        "status": "published",
                        "post_id": f"{p}_id",
                    }
                    for p in DEFAULT_PUBLISH_PLATFORMS
                },
            }

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _FakeAllPublished)
    processed, eff_dry = service.process_queue(max_items=5, dry_run=False)
    assert eff_dry is False
    assert processed[0].job_id == job_id
    assert processed[0].status == "published"
    assert not video.exists()

    clips = service.list_clips()
    assert len(clips) == 1
    assert clips[0]["video_available"] is False
    assert clips[0]["video_url"] is None
    assert clips[0]["publish_status"] == "published"

    # OSError during unlink never crashes worker
    service2, video2, _ = _setup_cleanup_service(tmp_path / "lock_case", delete_after_publish=True, dry_run=False)

    def _raise_locked(self, missing_ok: bool = False) -> None:
        raise OSError("file locked")

    monkeypatch.setattr(Path, "unlink", _raise_locked)
    processed2, _ = service2.process_queue(max_items=5, dry_run=False)
    assert processed2[0].status == "published"
    assert video2.is_file()


@pytest.mark.parametrize(
    ("scenario", "delete_flag", "dry_run", "item_dry_run", "publish_result"),
    [
        (
            "partial",
            True,
            False,
            False,
            {
                "dry_run": False,
                "external_post_id": "zernio_2:z2",
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": ["youtube", "facebook"],
                "failed_platforms": ["tiktok", "instagram"],
                "partial": True,
                "all_failed": False,
                "retryable": True,
                "error_summary": "tiktok: 500; instagram: 500",
                "platform_results": {
                    "youtube": {"provider": "zernio_2", "status": "published", "post_id": "yt1"},
                    "facebook": {"provider": "zernio_2", "status": "published", "post_id": "fb1"},
                    "tiktok": {"provider": "zernio", "status": "failed", "error": "500", "retryable": True},
                    "instagram": {"provider": "zernio", "status": "failed", "error": "500", "retryable": True},
                },
            },
        ),
        (
            "failed",
            True,
            False,
            False,
            {
                "dry_run": False,
                "external_post_id": None,
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": [],
                "failed_platforms": DEFAULT_PUBLISH_PLATFORMS,
                "partial": False,
                "all_failed": True,
                "retryable": False,
                "error_summary": "all failed",
                "platform_results": {
                    p: {"provider": "zernio", "status": "failed", "error": "bad auth", "retryable": False}
                    for p in DEFAULT_PUBLISH_PLATFORMS
                },
            },
        ),
        (
            "dry_run",
            True,
            True,
            True,
            {
                "dry_run": True,
                "external_post_id": "dry_1",
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": DEFAULT_PUBLISH_PLATFORMS,
                "failed_platforms": [],
                "partial": False,
                "all_failed": False,
                "platform_results": {p: {"provider": "zernio", "status": "dry_run"} for p in DEFAULT_PUBLISH_PLATFORMS},
            },
        ),
        (
            "disabled_flag",
            False,
            False,
            False,
            {
                "dry_run": False,
                "external_post_id": "zernio_2:z2, zernio:z1",
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": DEFAULT_PUBLISH_PLATFORMS,
                "failed_platforms": [],
                "partial": False,
                "all_failed": False,
                "platform_results": {
                    p: {"provider": "zernio", "status": "published"}
                    for p in DEFAULT_PUBLISH_PLATFORMS
                },
            },
        ),
    ],
)
def test_delete_after_publish_preserves_file_on_non_eligible_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    delete_flag: bool,
    dry_run: bool,
    item_dry_run: bool,
    publish_result: dict[str, object],
) -> None:
    service, video, _ = _setup_cleanup_service(
        tmp_path,
        delete_after_publish=delete_flag,
        dry_run=dry_run,
        item_dry_run=item_dry_run,
    )

    class _FakePublisher:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def publish(self, item):
            return publish_result

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _FakePublisher)
    processed, _ = service.process_queue(max_items=5, dry_run=dry_run)
    assert len(processed) == 1
    assert video.is_file(), f"Local MP4 should NOT be deleted for scenario={scenario}"


def test_randomized_drip_delay_bounds_and_scheduler_tick(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MIN_DELAY_MINUTES=30,
        PUBLISH_MAX_DELAY_MINUTES=120,
        SMART_SCHEDULER_ENABLED=False,
        ZERNIO_API_KEY="z1",
        ZERNIO_API_KEY_2="z2",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    v1 = _create_dummy_video(settings.OUTPUT_DIR / "drip1.mp4")
    v2 = _create_dummy_video(settings.OUTPUT_DIR / "drip2.mp4")
    i1 = service.queue.enqueue(clip_id="c-drip-1", video_path=str(v1), caption="1", platforms=["tiktok"], dry_run=False)
    i2 = service.queue.enqueue(clip_id="c-drip-2", video_path=str(v2), caption="2", platforms=["tiktok"], dry_run=False)

    class _FakePub:
        def __init__(self, *a, **kw) -> None:
            self.settings = settings

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

        def publish(self, item):
            return {
                "dry_run": False,
                "external_post_id": f"p_{item.clip_id}",
                "platforms": ["tiktok"],
                "succeeded_platforms": ["tiktok"],
                "failed_platforms": [],
                "partial": False,
                "all_failed": False,
                "platform_results": {"tiktok": {"provider": "zernio", "status": "published", "post_id": "tt1"}},
            }

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _FakePub)
    t0 = datetime(2026, 2, 1, 10, 0, 0, tzinfo=timezone.utc)
    first = service.scheduler_tick(now=t0)
    assert len(first) == 1
    assert first[0].job_id == i1.job_id

    refreshed_i2 = service.queue.get(i2.job_id)
    assert refreshed_i2 is not None and refreshed_i2.next_attempt_at is not None
    sched_dt = datetime.fromisoformat(refreshed_i2.next_attempt_at)
    assert t0 + timedelta(minutes=30) <= sched_dt <= t0 + timedelta(minutes=120)

    # Not due 29 minutes later
    assert service.scheduler_tick(now=t0 + timedelta(minutes=29)) == []
    # Due once scheduled time arrives
    second = service.scheduler_tick(now=sched_dt)
    assert len(second) == 1
    assert second[0].job_id == i2.job_id


def test_daily_quota_error_pauses_scheduler_and_resume_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "data" / "opus.db"
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        ZERNIO_API_KEY="z_primary",
        ZERNIO_API_KEY_2="z_secondary",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
        ZERNIO_INSTAGRAM_ID="acc_ig",
        ZERNIO_YOUTUBE_ID="acc_yt",
        ZERNIO_FACEBOOK_ID="acc_fb",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=db_path,
    )
    service = PipelineService(settings)
    v1 = _create_dummy_video(settings.OUTPUT_DIR / "q1.mp4", content=b"q1")
    v2 = _create_dummy_video(settings.OUTPUT_DIR / "q2.mp4", content=b"q2")
    item1 = service.queue.enqueue(
        clip_id="clip-quota-1",
        video_path=str(v1),
        title="Quota Clip 1",
        caption="Quota Clip 1",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    service.queue.enqueue(
        clip_id="clip-quota-2",
        video_path=str(v2),
        title="Quota Clip 2",
        caption="Quota Clip 2",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    state = {"youtube_quota": True, "z1_calls": 0, "z2_calls": 0}

    def _z1_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            state["z1_calls"] += 1
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.p.test/up", "publicUrl": "https://cdn.zernio.com/p.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(
            201,
            json={
                "post": {
                    "_id": "z1_ok",
                    "platforms": [
                        {"platform": "tiktok", "status": "published", "platformPostId": "tt1"},
                        {"platform": "instagram", "status": "published", "platformPostId": "ig1"},
                    ],
                }
            },
        )

    def _z2_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            state["z2_calls"] += 1
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.s.test/up", "publicUrl": "https://cdn.zernio.com/s.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if state["youtube_quota"]:
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "z2_partial",
                        "platforms": [
                            {
                                "platform": "youtube",
                                "status": "failed",
                                "error": "uploadLimitExceeded: Daily quota reached",
                            },
                            {"platform": "facebook", "status": "published", "platformPostId": "fb1"},
                        ],
                    }
                },
            )
        return httpx.Response(
            201,
            json={
                "post": {
                    "_id": "z2_resumed",
                    "platforms": [{"platform": "youtube", "status": "published", "platformPostId": "yt2"}],
                }
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(_z1_handler)) as z1_http,
        httpx.Client(transport=httpx.MockTransport(_z2_handler)) as z2_http,
    ):
        def _make_pub(*a, **kw):
            return MultiPlatformPublisher(
                settings=settings,
                zernio_client=ZernioClient(settings=settings, client=z1_http, api_key=settings.ZERNIO_API_KEY),
                zernio_secondary_client=ZernioClient(
                    settings=settings,
                    client=z2_http,
                    api_key=settings.ZERNIO_API_KEY_2,
                    provider_label="zernio_2",
                ),
            )

        monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)

        t0 = datetime(2026, 2, 2, 9, 0, 0, tzinfo=timezone.utc)
        first, _ = service.process_queue(dry_run=False, now=t0)
        assert len(first) == 1
        assert first[0].status == "partial"
        assert first[0].platform_results["facebook"]["status"] == "published"
        assert first[0].platform_results["youtube"]["status"] == "failed"
        assert state["z1_calls"] == 0, "Should halt immediately before wasting primary account quota"
        assert v1.is_file(), "Clip 1 local MP4 must remain on quota pause"
        assert v2.is_file()

        # Pause state persisted across fresh service restart
        reloaded = PipelineService(settings)
        pub_state = reloaded.get_publisher_state()
        assert pub_state.publish_paused is True
        assert pub_state.paused_platform == "youtube"
        assert "quota" in (pub_state.pause_reason or "").lower()

        # While paused, neither scheduler_tick nor process_queue may run or advance to clip 2
        assert reloaded.scheduler_tick(now=t0 + timedelta(minutes=1)) == []
        blocked, _ = reloaded.process_queue(dry_run=False, now=t0 + timedelta(minutes=1))
        assert blocked == []

        # Resume after quota reset
        state["youtube_quota"] = False
        t_resume = datetime(2026, 2, 2, 10, 0, 0, tzinfo=timezone.utc)
        resumed_state = service.queue.resume_publishing(now=t_resume)
        assert resumed_state.publish_paused is False

        resumed_run, _ = service.process_queue(dry_run=False, now=t_resume, delay_fn=lambda lo, hi: 1800)
        assert len(resumed_run) == 1
        assert resumed_run[0].job_id == item1.job_id
        assert resumed_run[0].status == "published"
        assert not v1.exists()
        assert v2.is_file()


def test_full_length_source_cleanup_only_after_all_job_clips_published(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MIN_DELAY_MINUTES=0,
        PUBLISH_MAX_DELAY_MINUTES=0,
        SMART_SCHEDULER_ENABLED=False,
        ZERNIO_API_KEY="z1",
        ZERNIO_API_KEY_2="z2",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    job_id = "job_src_clean"
    work_dir = settings.TEMP_DIR / job_id
    uploaded_source = settings.TEMP_DIR / "uploads" / "full_vod.mp4"
    _create_dummy_video(work_dir / "ingest_audio.mp3", content=b"long-audio")
    _create_dummy_video(uploaded_source, content=b"full-length-vod")

    c1_mp4 = _create_dummy_video(settings.OUTPUT_DIR / "s1.mp4", content=b"c1")
    c2_mp4 = _create_dummy_video(settings.OUTPUT_DIR / "s2.mp4", content=b"c2")

    service._save_job(
        PipelineJobStatus(
            job_id=job_id,
            source=str(uploaded_source),
            work_dir=str(work_dir),
            stage="queue",
            status="completed",
            dry_run=False,
            rendered_clips=[
                RenderResult(
                    clip_id="src-c1",
                    output_path=str(c1_mp4),
                    width=1080,
                    height=1920,
                    duration=40.0,
                    encoder_used="libx264",
                    framing_mode="split_screen",
                ),
                RenderResult(
                    clip_id="src-c2",
                    output_path=str(c2_mp4),
                    width=1080,
                    height=1920,
                    duration=45.0,
                    encoder_used="libx264",
                    framing_mode="split_screen",
                ),
            ],
        )
    )
    service.queue.enqueue(
        clip_id="src-c1",
        pipeline_job_id=job_id,
        video_path=str(c1_mp4),
        caption="Clip 1",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    service.queue.enqueue(
        clip_id="src-c2",
        pipeline_job_id=job_id,
        video_path=str(c2_mp4),
        caption="Clip 2",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    class _FakeAllOk:
        def __init__(self, *a, **kw) -> None:
            self.settings = settings

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

        def publish(self, item):
            return {
                "dry_run": False,
                "external_post_id": f"ext_{item.clip_id}",
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": DEFAULT_PUBLISH_PLATFORMS,
                "failed_platforms": [],
                "partial": False,
                "all_failed": False,
                "platform_results": {
                    p: {"provider": "zernio", "status": "published", "post_id": f"{p}_{item.clip_id}"}
                    for p in DEFAULT_PUBLISH_PLATFORMS
                },
            }

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _FakeAllOk)

    # First clip publishes -> deletes c1_mp4, but full source MUST remain because src-c2 is still pending
    t0 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=timezone.utc)
    p1, _ = service.process_queue(dry_run=False, now=t0)
    assert len(p1) == 1 and p1[0].status == "published"
    assert not c1_mp4.exists()
    assert c2_mp4.is_file()
    assert work_dir.is_dir()
    assert uploaded_source.is_file()
    assert service.get_job(job_id).source_cleaned_up is False  # type: ignore[union-attr]

    # Second clip publishes -> deletes c2_mp4 AND deletes full-length source/work_dir
    p2, _ = service.process_queue(dry_run=False, now=t0 + timedelta(seconds=1))
    assert len(p2) == 1 and p2[0].status == "published"
    assert not c2_mp4.exists()
    assert not work_dir.exists()
    assert not uploaded_source.exists()
    job_after = service.get_job(job_id)
    assert job_after is not None and job_after.source_cleaned_up is True


def test_zernio_client_analytics_402_429_202_and_success() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        mode = request.url.params.get("fromDate")
        if mode == "402-case":
            return httpx.Response(402, json={"error": "Analytics add-on required"})
        if mode == "429-case":
            return httpx.Response(429, json={"error": "Rate limit exceeded"})
        if mode == "202-case":
            return httpx.Response(202, json={"message": "Syncing data"})
        if path.endswith("/analytics/dashboard"):
            return httpx.Response(
                200,
                json={"totals": {"views": 1200, "likes": 150, "comments": 10, "shares": 25}},
            )
        return httpx.Response(
            200,
            json={
                "posts": [
                    {
                        "_id": "p_tt_1",
                        "platform": "tiktok",
                        "platformPostId": "tt_1",
                        "analytics": {"views": 1200, "likes": 150, "comments": 10, "shares": 25},
                    }
                ]
            },
        )

    settings = Settings(_env_file=None, ZERNIO_API_KEY="z_analytics_key", ZERNIO_API_URL="https://zernio.com/api/v1")
    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = ZernioClient(settings=settings, client=http_client)

        res_ok = client.get_analytics(from_date="2026-01-01", to_date="2026-01-30", limit=50)
        assert res_ok["analytics_unavailable"] is False
        assert len(res_ok["posts"]) == 1

        dash_ok = client.get_analytics_dashboard(from_date="2026-01-01", to_date="2026-01-30")
        assert dash_ok["totals"]["views"] == 1200

        res_402 = client.get_analytics(from_date="402-case")
        assert res_402["analytics_unavailable"] is True
        assert res_402["status_code"] == 402
        assert "add-on" in res_402["reason"].lower()

        res_429 = client.get_analytics(from_date="429-case")
        assert res_429["analytics_unavailable"] is True
        assert res_429["rate_limited"] is True
        assert res_429["status_code"] == 429

        res_202 = client.get_analytics(from_date="202-case")
        assert res_202["analytics_unavailable"] is False
        assert res_202["syncing"] is True
        assert res_202["status_code"] == 202

    no_key_client = ZernioClient(settings=Settings(_env_file=None, ZERNIO_API_KEY=""))
    missing = no_key_client.get_analytics()
    assert missing["analytics_unavailable"] is True


def test_zernio_client_analytics_pagination_and_partial_stop() -> None:
    calls: list[tuple[str | None, str | None]] = []

    def _paginated_handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params.get("page") or "1"
        mode = request.url.params.get("fromDate")
        calls.append((mode, page))
        if mode == "partial-429" and page == "2":
            return httpx.Response(429, json={"error": "Rate limit"})
        if page == "1":
            return httpx.Response(
                200,
                json={
                    "posts": [{"_id": "p1", "platform": "instagram"}, {"_id": "p2", "platform": "tiktok"}],
                    "pagination": {"page": 1, "limit": 2, "total": 5, "pages": 3},
                },
            )
        if page == "2":
            return httpx.Response(
                200,
                json={
                    "posts": [{"_id": "p3", "platform": "instagram"}, {"_id": "p4", "platform": "tiktok"}],
                    "pagination": {"page": 2, "limit": 2, "total": 5, "pages": 3},
                },
            )
        return httpx.Response(
            200,
            json={
                "posts": [{"_id": "p5", "platform": "instagram"}],
                "pagination": {"page": 3, "limit": 2, "total": 5, "pages": 3},
            },
        )

    settings = Settings(_env_file=None, ZERNIO_API_KEY="z_pag_key", ZERNIO_API_URL="https://zernio.com/api/v1")
    with httpx.Client(transport=httpx.MockTransport(_paginated_handler)) as http_client:
        client = ZernioClient(settings=settings, client=http_client)
        res_all = client.get_analytics(from_date="2026-11-01", to_date="2026-11-30", limit=2)
        assert res_all["analytics_unavailable"] is False
        assert [p["_id"] for p in res_all["posts"]] == ["p1", "p2", "p3", "p4", "p5"]

        res_partial = client.get_analytics(from_date="partial-429", to_date="2026-11-30", limit=2)
        assert res_partial["analytics_unavailable"] is False
        assert [p["_id"] for p in res_partial["posts"]] == ["p1", "p2"]


def test_default_daily_cap_14_stops_publishing_keeps_pending_and_schedules_tomorrow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = Settings(_env_file=None)
    assert defaults.PUBLISH_MAX_PER_DAY == 14
    assert defaults.PUBLISH_MIN_DELAY_MINUTES == 90
    assert defaults.PUBLISH_MAX_DELAY_MINUTES == 140
    assert defaults.SMART_SCHEDULER_ENABLED is True
    assert defaults.SMART_SCHEDULER_MIN_SAMPLES == 12

    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=False,
        ZERNIO_API_KEY="z1",
        ZERNIO_API_KEY_2="z2",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)

    # Yesterday's live publish + today's dry_run publish must NOT count toward today's cap.
    yest_item = service.queue.enqueue(
        clip_id="cap-yesterday",
        video_path=str(_create_dummy_video(settings.OUTPUT_DIR / "cap_yest.mp4")),
        caption="Yesterday",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    service.queue.mark_succeeded(
        yest_item.job_id,
        external_post_id="yest",
        dry_run=False,
        now=datetime(2026, 3, 9, 23, 30, 0, tzinfo=timezone.utc),
    )

    dry_today = service.queue.enqueue(
        clip_id="cap-dry-today",
        video_path=str(_create_dummy_video(settings.OUTPUT_DIR / "cap_dry.mp4")),
        caption="Dry today",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=True,
    )
    service.queue.mark_succeeded(
        dry_today.job_id,
        external_post_id="dry",
        dry_run=True,
        now=datetime(2026, 3, 10, 1, 0, 0, tzinfo=timezone.utc),
    )

    # Pre-seed 13 live clips published earlier on 2026-03-10 (UTC).
    for idx in range(1, 14):
        v_path = _create_dummy_video(settings.OUTPUT_DIR / f"cap_{idx:02d}.mp4")
        seeded = service.queue.enqueue(
            clip_id=f"cap-clip-{idx:02d}",
            video_path=str(v_path),
            caption=f"Cap clip {idx}",
            platforms=DEFAULT_PUBLISH_PLATFORMS,
            dry_run=False,
        )
        service.queue.mark_succeeded(
            seeded.job_id,
            external_post_id=f"ext_{idx}",
            dry_run=False,
            now=datetime(2026, 3, 10, 0, 15, 0, tzinfo=timezone.utc) + timedelta(minutes=idx * 30),
        )

    v14 = _create_dummy_video(settings.OUTPUT_DIR / "cap_14.mp4")
    v15 = _create_dummy_video(settings.OUTPUT_DIR / "cap_15.mp4")
    v16 = _create_dummy_video(settings.OUTPUT_DIR / "cap_16.mp4")
    i14 = service.queue.enqueue(clip_id="cap-clip-14", video_path=str(v14), caption="14", dry_run=False)
    i15 = service.queue.enqueue(clip_id="cap-clip-15", video_path=str(v15), caption="15", dry_run=False)
    i16 = service.queue.enqueue(clip_id="cap-clip-16", video_path=str(v16), caption="16", dry_run=False)

    publish_calls: list[str] = []

    class _FakePub:
        def __init__(self, *a, **kw) -> None:
            self.settings = kw.get("settings", settings)

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

        def publish(self, item):
            publish_calls.append(item.clip_id)
            return {
                "dry_run": False,
                "external_post_id": f"ext_{item.clip_id}",
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": DEFAULT_PUBLISH_PLATFORMS,
                "failed_platforms": [],
                "partial": False,
                "all_failed": False,
                "platform_results": {
                    p: {"provider": "zernio", "status": "published"}
                    for p in DEFAULT_PUBLISH_PLATFORMS
                },
            }

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _FakePub)

    t14 = datetime(2026, 3, 10, 14, 0, 0, tzinfo=timezone.utc)
    done_14, _ = service.process_queue(
        dry_run=False,
        now=t14,
        jitter_fn=lambda lo, hi: 12,
        local_tz=timezone.utc,
    )
    assert len(done_14) == 1
    assert done_14[0].job_id == i14.job_id
    assert publish_calls == ["cap-clip-14"]

    cap_state = service.get_publisher_state(now=t14, local_tz=timezone.utc)
    assert cap_state.published_today == 14
    assert cap_state.publish_max_per_day == 14
    assert cap_state.daily_cap_reached is True
    # Tomorrow's first optimal hour in learning mode is 11:00 + 12m jitter = 2026-03-11 11:12 UTC.
    expected_tomorrow = datetime(2026, 3, 11, 11, 12, 0, tzinfo=timezone.utc)
    assert cap_state.next_scheduled_at == expected_tomorrow.isoformat()

    # Subsequent attempts today do NOT publish; Clips 15 & 16 remain pending.
    blocked, _ = service.process_queue(
        dry_run=False,
        now=t14 + timedelta(hours=3),
        jitter_fn=lambda lo, hi: 12,
        local_tz=timezone.utc,
    )
    assert blocked == []
    assert publish_calls == ["cap-clip-14"]
    assert service.queue.get(i15.job_id).status == "pending"  # type: ignore[union-attr]
    assert service.queue.get(i16.job_id).status == "pending"  # type: ignore[union-attr]

    # Rendering / enqueuing new clips continues uninterrupted while cap is reached.
    v17 = _create_dummy_video(settings.OUTPUT_DIR / "cap_17.mp4")
    i17 = service.queue.enqueue(clip_id="cap-clip-17", video_path=str(v17), caption="17", dry_run=False)
    assert i17.status == "pending"

    # Next day once tomorrow's optimal window arrives, publishing resumes with Clip 15.
    next_day_res, _ = service.process_queue(
        dry_run=False,
        now=expected_tomorrow,
        delay_fn=lambda lo, hi: lo,
        jitter_fn=lambda lo, hi: 5,
        local_tz=timezone.utc,
    )
    assert len(next_day_res) == 1
    assert next_day_res[0].job_id == i15.job_id
    assert publish_calls == ["cap-clip-14", "cap-clip-15"]


def test_raised_daily_cap_preserves_strict_one_by_one_and_quota_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=False,
        PUBLISH_MAX_PER_DAY=20,
        PUBLISH_MIN_DELAY_MINUTES=10,
        PUBLISH_MAX_DELAY_MINUTES=20,
        SMART_SCHEDULER_ENABLED=False,
        ZERNIO_API_KEY="z1",
        ZERNIO_API_KEY_2="z2",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    base_day = datetime(2026, 3, 12, 8, 0, 0, tzinfo=timezone.utc)

    # Seed 14 live clips already published today (below raised cap 20).
    for idx in range(1, 15):
        seeded = service.queue.enqueue(
            clip_id=f"raised-{idx:02d}",
            video_path=str(_create_dummy_video(settings.OUTPUT_DIR / f"r_{idx:02d}.mp4")),
            caption=f"Clip {idx}",
            platforms=DEFAULT_PUBLISH_PLATFORMS,
            dry_run=False,
        )
        service.queue.mark_succeeded(
            seeded.job_id,
            external_post_id=f"r_ext_{idx}",
            dry_run=False,
            now=base_day + timedelta(minutes=idx * 5),
        )

    i15 = service.queue.enqueue(
        clip_id="raised-15",
        video_path=str(_create_dummy_video(settings.OUTPUT_DIR / "r_15.mp4")),
        caption="Clip 15",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    i16 = service.queue.enqueue(
        clip_id="raised-16",
        video_path=str(_create_dummy_video(settings.OUTPUT_DIR / "r_16.mp4")),
        caption="Clip 16",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    i17 = service.queue.enqueue(
        clip_id="raised-17",
        video_path=str(_create_dummy_video(settings.OUTPUT_DIR / "r_17.mp4")),
        caption="Clip 17",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    scenario = {"mode": "ok", "in_flight": 0, "max_concurrent": 0, "calls": []}

    class _SeqPub:
        def __init__(self, *a, **kw) -> None:
            self.settings = kw.get("settings", settings)

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

        def publish(self, item):
            scenario["in_flight"] += 1
            scenario["max_concurrent"] = max(scenario["max_concurrent"], scenario["in_flight"])
            try:
                scenario["calls"].append(item.clip_id)
                if item.clip_id == "raised-16" and scenario["mode"] == "retry_16":
                    return {
                        "dry_run": False,
                        "external_post_id": None,
                        "platforms": DEFAULT_PUBLISH_PLATFORMS,
                        "succeeded_platforms": ["youtube", "facebook"],
                        "failed_platforms": ["tiktok", "instagram"],
                        "partial": True,
                        "all_failed": False,
                        "retryable": True,
                        "error_summary": "tiktok: HTTP 503 temporary busy",
                        "platform_results": {
                            "youtube": {"provider": "zernio_2", "status": "published", "post_id": "yt16"},
                            "facebook": {"provider": "zernio_2", "status": "published", "post_id": "fb16"},
                            "tiktok": {"provider": "zernio", "status": "failed", "error": "503", "retryable": True},
                            "instagram": {
                                "provider": "zernio",
                                "status": "failed",
                                "error": "503",
                                "retryable": True,
                            },
                        },
                    }
                if item.clip_id == scenario.get("quota_target", "raised-17") and scenario["mode"] == "quota_17":
                    return {
                        "dry_run": False,
                        "external_post_id": None,
                        "platforms": DEFAULT_PUBLISH_PLATFORMS,
                        "succeeded_platforms": ["facebook"],
                        "failed_platforms": ["youtube"],
                        "partial": True,
                        "all_failed": False,
                        "retryable": True,
                        "quota_hit": True,
                        "paused_platform": "youtube",
                        "quota_reason": "uploadLimitExceeded: Daily API limit reached",
                        "platform_results": {
                            "facebook": {"provider": "zernio_2", "status": "published", "post_id": "fb17"},
                            "youtube": {
                                "provider": "zernio_2",
                                "status": "failed",
                                "error": "uploadLimitExceeded: Daily API limit reached",
                                "quota_error": True,
                            },
                        },
                    }
                return {
                    "dry_run": False,
                    "external_post_id": f"ext_{item.clip_id}",
                    "platforms": DEFAULT_PUBLISH_PLATFORMS,
                    "succeeded_platforms": DEFAULT_PUBLISH_PLATFORMS,
                    "failed_platforms": [],
                    "partial": False,
                    "all_failed": False,
                    "platform_results": {
                        p: {"provider": "zernio", "status": "published", "post_id": f"{p}_{item.clip_id}"}
                        for p in DEFAULT_PUBLISH_PLATFORMS
                    },
                }
            finally:
                scenario["in_flight"] -= 1

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _SeqPub)

    t1 = datetime(2026, 3, 12, 12, 0, 0, tzinfo=timezone.utc)
    # Even with max_items=10 and cap=20, strictly ONE clip (raised-15) publishes across all 4 platforms.
    res1, _ = service.process_queue(
        max_items=10,
        dry_run=False,
        now=t1,
        delay_fn=lambda lo, hi: lo,
        local_tz=timezone.utc,
    )
    assert len(res1) == 1
    assert res1[0].job_id == i15.job_id
    assert scenario["max_concurrent"] == 1
    assert set(res1[0].platform_results.keys()) == set(DEFAULT_PUBLISH_PLATFORMS)
    assert service.queue.get(i16.job_id).status == "pending"  # type: ignore[union-attr]

    # When raised-16 enters 5s backoff, ready raised-17 does NOT starve; once raised-16 backoff finishes,
    # raised-16 completes cleanly (and triggers quota-pause on another item when simulated).
    scenario["mode"] = "retry_16"
    t2 = t1 + timedelta(minutes=10)
    res2, _ = service.process_queue(max_items=10, dry_run=False, now=t2, local_tz=timezone.utc)
    assert len(res2) == 1 and res2[0].status == "partial"

    i18 = service.queue.enqueue(
        clip_id="raised-18",
        video_path=str(_create_dummy_video(settings.OUTPUT_DIR / "r18.mp4")),
        caption="18",
        dry_run=False,
    )

    # At t2+2s while raised-16 is in 5s backoff, ready raised-17 can advance without starving.
    res_17_during_backoff, _ = service.process_queue(
        max_items=10,
        dry_run=False,
        now=t2 + timedelta(seconds=2),
        delay_fn=lambda lo, hi: lo,
        local_tz=timezone.utc,
    )
    assert len(res_17_during_backoff) == 1 and res_17_during_backoff[0].job_id == i17.job_id

    # Once raised-16 backoff finishes at t2+10s, partial raised-16 recovers FIRST ahead of pending raised-18.
    scenario["mode"] = "ok"
    res3, _ = service.process_queue(
        max_items=10,
        dry_run=False,
        now=t2 + timedelta(seconds=10),
        delay_fn=lambda lo, hi: lo,
        local_tz=timezone.utc,
    )
    assert len(res3) == 1 and res3[0].job_id == i16.job_id and res3[0].status == "published"

    scenario["mode"] = "quota_17"
    scenario["quota_target"] = i18.clip_id
    t4 = t2 + timedelta(minutes=11)
    service.queue.schedule_next_at(t4, now=t2 + timedelta(seconds=10))
    res4, _ = service.process_queue(max_items=10, dry_run=False, now=t4, local_tz=timezone.utc)
    assert len(res4) == 1
    p_state = service.get_publisher_state(now=t4, local_tz=timezone.utc)
    assert p_state.publish_paused is True
    assert p_state.paused_platform == "youtube"
    assert p_state.published_today == 17
    assert p_state.publish_max_per_day == 20
    assert p_state.daily_cap_reached is False


def test_cross_platform_peak_hour_optimizer_and_smart_nudging(tmp_path: Path) -> None:
    # 1. Cold-start fallback below min_samples
    cold = compute_optimal_posting_hours(
        [
            {
                "published_at": "2026-03-01T14:00:00Z",
                "platforms": {"tiktok": {"views": 5000}},
            }
        ],
        min_samples=12,
        local_tz=timezone.utc,
    )
    assert cold["mode"] == "learning"
    assert cold["sample_count"] == 1
    assert cold["top_hours"] == list(DEFAULT_OPTIMAL_HOURS)
    assert len(cold["hourly_breakdown"]) == 24

    # 2. Active normalized averaging: TikTok high volume at hour 10 must NOT override YT/FB/IG surges at hour 20.
    videos = []
    # 4 clips at hour 10 (UTC), 4 clips at hour 20 (UTC), 4 clips at hour 15 (UTC) = 12 samples total.
    for _ in range(4):
        videos.append(
            {
                "published_at": "2026-03-02T10:15:00Z",
                "platforms": {
                    "tiktok": {"views": 110000},
                    "youtube": {"views": 200},
                    "instagram": {"views": 300},
                    "facebook": {"views": 100},
                },
            }
        )
        videos.append(
            {
                "published_at": "2026-03-02T15:10:00Z",
                "platforms": {
                    "tiktok": {"views": 85000},
                    "youtube": {"views": 800},
                    "instagram": {"views": 900},
                    "facebook": {"views": 400},
                },
            }
        )
        videos.append(
            {
                "published_at": "2026-03-02T20:20:00Z",
                "platforms": {
                    "tiktok": {"views": 95000},
                    "youtube": {"views": 2600},
                    "instagram": {"views": 3300},
                    "facebook": {"views": 1300},
                },
            }
        )

    active = compute_optimal_posting_hours(videos, min_samples=12, local_tz=timezone.utc)
    assert active["mode"] == "active"
    assert active["sample_count"] == 12
    assert active["top_hours"][0] == 20
    assert 10 not in active["top_hours"]

    h20 = active["hourly_breakdown"][20]
    h10 = active["hourly_breakdown"][10]
    assert h20["posts_count"] == 4
    assert h20["normalized_score"] > h10["normalized_score"]
    assert set(h20["platform_breakdown"].keys()) == {"youtube", "facebook", "tiktok", "instagram"}

    # 3. Smart slot nudging: respects min_delay & nudges off-peak candidate forward + 0..25m jitter.
    now = datetime(2026, 3, 5, 16, 0, 0, tzinfo=timezone.utc)
    min_allowed = now + timedelta(minutes=90)  # 17:30 UTC (outside [11..15, 18..23])
    nudged = find_next_optimal_slot(
        now + timedelta(minutes=100),  # 17:40 UTC -> off-peak!
        optimal_hours=DEFAULT_OPTIMAL_HOURS,
        min_allowed_utc=min_allowed,
        local_tz=timezone.utc,
        jitter_fn=lambda lo, hi: 17,
    )
    assert nudged == datetime(2026, 3, 5, 18, 17, 0, tzinfo=timezone.utc)
    assert nudged >= min_allowed

    # Inside an optimal hour stays unchanged
    in_peak = now + timedelta(minutes=130)  # 18:10 UTC (hour 18 is optimal)
    kept = find_next_optimal_slot(
        in_peak,
        optimal_hours=DEFAULT_OPTIMAL_HOURS,
        min_allowed_utc=min_allowed,
        local_tz=timezone.utc,
        jitter_fn=lambda lo, hi: 17,
    )
    assert kept == in_peak

    # End-to-end integration through process_queue_batch with smart_scheduler_enabled=True
    queue = PublishQueue(tmp_path / "smart.db")
    c1 = queue.enqueue(
        clip_id="smart-1",
        video_path=str(_create_dummy_video(tmp_path / "s1.mp4")),
        caption="Smart 1",
        platforms=["tiktok"],
        dry_run=False,
    )
    c2 = queue.enqueue(
        clip_id="smart-2",
        video_path=str(_create_dummy_video(tmp_path / "s2.mp4")),
        caption="Smart 2",
        platforms=["tiktok"],
        dry_run=False,
    )

    class _OkClient:
        settings = Settings(
            _env_file=None,
            DRY_RUN=False,
            PUBLISH_MIN_DELAY_MINUTES=90,
            PUBLISH_MAX_DELAY_MINUTES=140,
            SMART_SCHEDULER_ENABLED=True,
        )

        def publish(self, item):
            return {
                "dry_run": False,
                "external_post_id": item.clip_id,
                "platform_results": {"tiktok": {"provider": "zernio", "status": "published", "post_id": "t1"}},
            }

    res = process_queue_batch(
        queue,
        _OkClient(),
        optimal_hours=active["top_hours"],
        now=datetime(2026, 3, 5, 16, 30, 0, tzinfo=timezone.utc),
        delay_fn=lambda lo, hi: 90 * 60,  # candidate = 18:00 UTC (off-peak vs active [20])
        jitter_fn=lambda lo, hi: 9,
        local_tz=timezone.utc,
    )
    assert len(res) == 1 and res[0].job_id == c1.job_id
    next_c2 = queue.get(c2.job_id)
    # active["top_hours"] == [20], so 18:00 UTC nudges forward to 20:09 UTC.
    assert next_c2 is not None
    assert next_c2.next_attempt_at == datetime(2026, 3, 5, 20, 9, 0, tzinfo=timezone.utc).isoformat()


def test_force_publish_next_bypasses_cap_resets_drip_and_reverts_tomorrow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MAX_PER_DAY=14,
        PUBLISH_MIN_DELAY_MINUTES=90,
        PUBLISH_MAX_DELAY_MINUTES=140,
        FORCE_PUBLISH_MIN_DELAY_MINUTES=30,
        FORCE_PUBLISH_MAX_DELAY_MINUTES=120,
        SMART_SCHEDULER_ENABLED=True,
        ZERNIO_API_KEY="z1",
        ZERNIO_API_KEY_2="z2",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    t_seed = datetime(2026, 3, 10, 8, 0, 0, tzinfo=timezone.utc)
    for idx in range(1, 15):
        seeded = service.queue.enqueue(
            clip_id=f"fcap-{idx:02d}",
            video_path=str(_create_dummy_video(settings.OUTPUT_DIR / f"fc_{idx:02d}.mp4")),
            caption=f"Seed {idx}",
            platforms=DEFAULT_PUBLISH_PLATFORMS,
            dry_run=False,
        )
        service.queue.mark_succeeded(
            seeded.job_id,
            external_post_id=f"fc_ext_{idx}",
            dry_run=False,
            now=t_seed + timedelta(minutes=idx * 5),
        )

    v15 = _create_dummy_video(settings.OUTPUT_DIR / "fc_15.mp4")
    v16 = _create_dummy_video(settings.OUTPUT_DIR / "fc_16.mp4")
    v17 = _create_dummy_video(settings.OUTPUT_DIR / "fc_17.mp4")
    service.queue.enqueue(
        clip_id="fcap-15", video_path=str(v15), caption="15", platforms=DEFAULT_PUBLISH_PLATFORMS, dry_run=False
    )
    c16 = service.queue.enqueue(
        clip_id="fcap-16", video_path=str(v16), caption="16", platforms=DEFAULT_PUBLISH_PLATFORMS, dry_run=False
    )
    c17 = service.queue.enqueue(
        clip_id="fcap-17", video_path=str(v17), caption="17", platforms=DEFAULT_PUBLISH_PLATFORMS, dry_run=False
    )

    published_order: list[str] = []

    class _AllOkPub:
        def __init__(self, *a, **kw) -> None:
            self.settings = kw.get("settings", settings)

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

        def publish(self, item):
            published_order.append(item.clip_id)
            return {
                "dry_run": False,
                "external_post_id": f"ext_{item.clip_id}",
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": DEFAULT_PUBLISH_PLATFORMS,
                "failed_platforms": [],
                "partial": False,
                "all_failed": False,
                "platform_results": {
                    p: {"provider": "zernio", "status": "published", "post_id": f"{p}_{item.clip_id}"}
                    for p in DEFAULT_PUBLISH_PLATFORMS
                },
            }

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _AllOkPub)

    # Hour 16 UTC is off-peak in DEFAULT_OPTIMAL_HOURS ([11..15, 18..23]).
    t0 = datetime(2026, 3, 10, 16, 30, 0, tzinfo=timezone.utc)
    blocked, _ = service.process_queue(
        dry_run=False,
        now=t0,
        jitter_fn=lambda lo, hi: 10,
        local_tz=timezone.utc,
    )
    assert blocked == []
    assert service.get_publisher_state(now=t0, local_tz=timezone.utc).daily_cap_reached is True

    observed_bounds: list[tuple[int, int]] = []

    def _force_delay(lo: int, hi: int) -> int:
        observed_bounds.append((lo, hi))
        return 45 * 60

    # Force publish c15 once despite cap=14; grants strictly single-use +1 bonus and schedules c16 tomorrow.
    forced, eff_dry, st1 = service.force_publish_next(
        dry_run=False,
        now=t0,
        delay_fn=_force_delay,
        jitter_fn=lambda lo, hi: 10,
        local_tz=timezone.utc,
    )
    assert eff_dry is False
    assert [x.clip_id for x in forced] == ["fcap-15"]
    assert forced[0].status == "published"
    assert not v15.exists()
    assert observed_bounds == []
    assert st1.daily_cap_bonus_today == 1
    assert st1.daily_cap_reached is True
    assert st1.published_today == 15
    # Cap 14 + 1 forced = 15 reached -> next clip c16 schedules tomorrow's morning optimal window (11:10 UTC).
    expected_tomorrow_16 = datetime(2026, 3, 11, 11, 10, 0, tzinfo=timezone.utc)
    assert st1.next_scheduled_at == expected_tomorrow_16.isoformat()

    # Later ticks on the same day do NOT bypass cap (no c16 auto-publish on 2026-03-10).
    blocked_late, _ = service.process_queue(
        dry_run=False, now=t0 + timedelta(minutes=60), local_tz=timezone.utc
    )
    assert blocked_late == []
    assert service.queue.get(c16.job_id).status == "pending"  # type: ignore[union-attr]

    # Next calendar day: daily_cap_bonus_today auto-resets, so once tomorrow's optimal window arrives, c16 runs cleanly.
    tomorrow_dt = expected_tomorrow_16
    auto_16, _ = service.process_queue(
        dry_run=False,
        now=tomorrow_dt,
        delay_fn=lambda lo, hi: (observed_bounds.append((lo, hi)) or lo),
        local_tz=timezone.utc,
    )
    assert [x.job_id for x in auto_16] == [c16.job_id]
    assert auto_16[0].status == "published"
    assert not v16.exists()
    assert observed_bounds == [(90 * 60, 140 * 60)]
    st2 = service.get_publisher_state(now=tomorrow_dt, local_tz=timezone.utc)
    assert st2.daily_cap_bonus_today == 0
    assert st2.published_today == 1
    assert st2.daily_cap_reached is False

    # Forcing c17 while below cap grants +1 bonus and resets ONLY that immediate timer to 30-120m;
    # subsequent auto-drip reverts back to normal 90-140m bounds.
    c18 = service.queue.enqueue(
        clip_id="fcap-18",
        video_path=str(_create_dummy_video(settings.OUTPUT_DIR / "fc_18.mp4")),
        caption="18",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    forced_17, _, st_f17 = service.force_publish_next(
        dry_run=False,
        now=tomorrow_dt + timedelta(minutes=10),
        delay_fn=_force_delay,
        local_tz=timezone.utc,
    )
    assert [x.job_id for x in forced_17] == [c17.job_id]
    assert observed_bounds[-1] == (30 * 60, 120 * 60)
    assert st_f17.daily_cap_bonus_today == 1
    assert st_f17.daily_cap_reached is False

    next_18_dt = datetime.fromisoformat(st_f17.next_scheduled_at)  # type: ignore[arg-type]
    auto_18, _ = service.process_queue(
        dry_run=False,
        now=next_18_dt,
        delay_fn=lambda lo, hi: (observed_bounds.append((lo, hi)) or lo),
        jitter_fn=lambda lo, hi: 5,
        local_tz=timezone.utc,
    )
    assert [x.job_id for x in auto_18] == [c18.job_id]
    assert observed_bounds[-1] == (90 * 60, 140 * 60)
    assert published_order == ["fcap-15", "fcap-16", "fcap-17", "fcap-18"]


def test_force_publish_next_preserves_clip_and_pauses_on_platform_quota(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MAX_PER_DAY=14,
        FORCE_PUBLISH_MIN_DELAY_MINUTES=30,
        FORCE_PUBLISH_MAX_DELAY_MINUTES=120,
        ZERNIO_API_KEY="z_primary_key",
        ZERNIO_API_KEY_2="z_secondary_key",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
        ZERNIO_INSTAGRAM_ID="acc_ig",
        ZERNIO_YOUTUBE_ID="acc_yt",
        ZERNIO_FACEBOOK_ID="acc_fb",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    base_day = datetime(2026, 3, 15, 9, 0, 0, tzinfo=timezone.utc)
    for idx in range(1, 15):
        seeded = service.queue.enqueue(
            clip_id=f"fq-{idx:02d}",
            video_path=str(_create_dummy_video(settings.OUTPUT_DIR / f"fq_{idx:02d}.mp4")),
            caption=f"Seed {idx}",
            platforms=DEFAULT_PUBLISH_PLATFORMS,
            dry_run=False,
        )
        service.queue.mark_succeeded(
            seeded.job_id,
            external_post_id=f"fq_ext_{idx}",
            dry_run=False,
            now=base_day + timedelta(minutes=idx),
        )

    v15 = _create_dummy_video(settings.OUTPUT_DIR / "fq_15.mp4")
    v16 = _create_dummy_video(settings.OUTPUT_DIR / "fq_16.mp4")
    c15 = service.queue.enqueue(
        clip_id="fq-15", video_path=str(v15), caption="15", platforms=DEFAULT_PUBLISH_PLATFORMS, dry_run=False
    )
    c16 = service.queue.enqueue(
        clip_id="fq-16", video_path=str(v16), caption="16", platforms=DEFAULT_PUBLISH_PLATFORMS, dry_run=False
    )

    flags = {"primary_429": True, "z1_posts": 0, "z2_posts": 0}

    def _pri_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.pri/up", "publicUrl": "https://cdn.zernio.com/pri.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if str(request.url).endswith("/posts"):
            flags["z1_posts"] += 1
            if flags["primary_429"]:
                return httpx.Response(429, json={"error": "Daily platform quota exceeded"})
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "z1_ok",
                        "platforms": [
                            {"platform": "tiktok", "status": "published", "platformPostId": "tt_ok"},
                            {"platform": "instagram", "status": "published", "platformPostId": "ig_ok"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    def _sec_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.sec/up", "publicUrl": "https://cdn.zernio.com/sec.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if str(request.url).endswith("/posts"):
            flags["z2_posts"] += 1
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "z2_ok",
                        "platforms": [
                            {"platform": "youtube", "status": "published", "platformPostId": "yt_ok"},
                            {"platform": "facebook", "status": "published", "platformPostId": "fb_ok"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(_pri_handler)) as z1_http,
        httpx.Client(transport=httpx.MockTransport(_sec_handler)) as z2_http,
    ):
        pub = MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=z1_http,
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=z2_http,
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )
        monkeypatch.setattr("app.service.MultiPlatformPublisher", lambda *a, **kw: pub)

        t_now = datetime(2026, 3, 15, 16, 0, 0, tzinfo=timezone.utc)
        res, _, st = service.force_publish_next(dry_run=False, now=t_now, local_tz=timezone.utc)
        assert len(res) == 1
        assert res[0].job_id == c15.job_id
        assert res[0].status == "partial"
        assert res[0].platform_results["youtube"]["status"] == "published"
        assert res[0].platform_results["facebook"]["status"] == "published"
        assert res[0].platform_results["tiktok"]["status"] == "failed"
        assert st.publish_paused is True
        assert v15.is_file(), "Clip 15 MP4 must stay intact when platform stops forced publish"
        assert service.queue.get(c16.job_id).status == "pending"  # type: ignore[union-attr]
        assert v16.is_file()

        # Subsequent forced publish is refused cleanly until resumed.
        with pytest.raises(PublishForceError):
            service.force_publish_next(dry_run=False, now=t_now + timedelta(minutes=5), local_tz=timezone.utc)

        # Resume and finish c15 cleanly without re-posting already-succeeded youtube/facebook.
        flags["primary_429"] = False
        service.resume_publishing()
        res_retry, _ = service.process_queue(
            dry_run=False,
            now=t_now + timedelta(minutes=10),
            delay_fn=lambda lo, hi: lo,
            local_tz=timezone.utc,
        )
        assert len(res_retry) == 1
        assert res_retry[0].job_id == c15.job_id
        assert res_retry[0].status == "published"
        assert flags["z2_posts"] == 1
        assert flags["z1_posts"] == 2
        assert not v15.exists()


def test_http_207_partial_account_restriction_pauses_and_never_auto_unpauses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MAX_PER_DAY=14,
        ADAPTIVE_CAP_ENABLED=True,
        ZERNIO_API_KEY="z_pri",
        ZERNIO_API_KEY_2="z_sec",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
        ZERNIO_INSTAGRAM_ID="acc_ig",
        ZERNIO_YOUTUBE_ID="acc_yt",
        ZERNIO_FACEBOOK_ID="acc_fb",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    v1 = _create_dummy_video(settings.OUTPUT_DIR / "rest_1.mp4")
    v2 = _create_dummy_video(settings.OUTPUT_DIR / "rest_2.mp4")
    c1 = service.queue.enqueue(
        clip_id="rest-1", video_path=str(v1), caption="Restricted 1", platforms=DEFAULT_PUBLISH_PLATFORMS, dry_run=False
    )
    c2 = service.queue.enqueue(
        clip_id="rest-2", video_path=str(v2), caption="Restricted 2", platforms=DEFAULT_PUBLISH_PLATFORMS, dry_run=False
    )

    flags = {"restricted": True, "z1_calls": 0, "z2_calls": 0}

    def _pri_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.pri/up", "publicUrl": "https://cdn.zernio.com/pri.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if str(request.url).endswith("/posts"):
            flags["z1_calls"] += 1
            if flags["restricted"]:
                return httpx.Response(
                    207,
                    json={
                        "post": {
                            "_id": "z1_207_rest",
                            "platforms": [
                                {"platform": "instagram", "status": "published", "platformPostId": "ig_ok"},
                                {
                                    "platform": "tiktok",
                                    "status": "failed",
                                    "error": "This TikTok account has been restricted from posting",
                                },
                            ],
                        }
                    },
                )
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "z1_ok",
                        "platforms": [{"platform": "tiktok", "status": "published", "platformPostId": "tt_ok"}],
                    }
                },
            )
        return httpx.Response(404)

    def _sec_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.sec/up", "publicUrl": "https://cdn.zernio.com/sec.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if str(request.url).endswith("/posts"):
            flags["z2_calls"] += 1
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "z2_ok",
                        "platforms": [
                            {"platform": "youtube", "status": "published", "platformPostId": "yt_ok"},
                            {"platform": "facebook", "status": "published", "platformPostId": "fb_ok"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(_pri_handler)) as z1_http,
        httpx.Client(transport=httpx.MockTransport(_sec_handler)) as z2_http,
    ):
        pub = MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=z1_http,
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=z2_http,
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )
        monkeypatch.setattr("app.service.MultiPlatformPublisher", lambda *a, **kw: pub)

        d1 = datetime(2026, 3, 18, 15, 0, 0, tzinfo=timezone.utc)
        res, _ = service.process_queue(dry_run=False, now=d1, local_tz=timezone.utc)
        assert len(res) == 1
        assert res[0].job_id == c1.job_id
        assert res[0].status == "partial"
        assert res[0].platform_results["youtube"]["status"] == "published"
        assert res[0].platform_results["facebook"]["status"] == "published"
        assert res[0].platform_results["instagram"]["status"] == "published"
        assert res[0].platform_results["tiktok"]["status"] == "failed"
        assert v1.is_file(), "Clip 1 MP4 must remain intact on HTTP 207 account restriction"
        assert service.queue.get(c2.job_id).status == "pending"  # type: ignore[union-attr]

        st1 = service.get_publisher_state(now=d1, local_tz=timezone.utc)
        assert st1.publish_paused is True
        assert st1.pause_kind == "account_restricted"
        assert st1.paused_platform == "tiktok"
        assert st1.effective_daily_cap == 14

        # Midnight rollover MUST NOT auto-unpause account restrictions.
        d2 = datetime(2026, 3, 19, 12, 0, 0, tzinfo=timezone.utc)
        assert service.scheduler_tick(now=d2, local_tz=timezone.utc) == []
        st2 = service.get_publisher_state(now=d2, local_tz=timezone.utc)
        assert st2.publish_paused is True
        assert st2.pause_kind == "account_restricted"

        with pytest.raises(PublishForceError):
            service.force_publish_next(dry_run=False, now=d2, local_tz=timezone.utc)

        # Explicit user resume clears pause cleanly and retries ONLY TikTok without double-posting others.
        flags["restricted"] = False
        service.resume_publishing(now=d2 + timedelta(minutes=5), local_tz=timezone.utc)
        res_ok, _ = service.process_queue(
            dry_run=False,
            now=d2 + timedelta(minutes=5),
            delay_fn=lambda lo, hi: lo,
            local_tz=timezone.utc,
        )
        assert len(res_ok) == 1
        assert res_ok[0].status == "published"
        assert flags["z2_calls"] == 1
        assert flags["z1_calls"] == 2
        assert not v1.exists()


def test_adaptive_cap_207_throttles_widens_drip_auto_unpauses_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MAX_PER_DAY=14,
        PUBLISH_MIN_DELAY_MINUTES=90,
        PUBLISH_MAX_DELAY_MINUTES=140,
        ADAPTIVE_CAP_ENABLED=True,
        ADAPTIVE_CAP_MIN_DAILY=3,
        ADAPTIVE_CAP_RECOVERY_CLEAN_DAYS=2,
        ADAPTIVE_CAP_RECOVERY_STEP=3,
        SMART_SCHEDULER_ENABLED=True,
        ZERNIO_API_KEY="z_pri",
        ZERNIO_API_KEY_2="z_sec",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
        ZERNIO_INSTAGRAM_ID="acc_ig",
        ZERNIO_YOUTUBE_ID="acc_yt",
        ZERNIO_FACEBOOK_ID="acc_fb",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    d1_seed = datetime(2026, 3, 10, 9, 0, 0, tzinfo=timezone.utc)
    for idx in range(1, 6):
        seeded = service.queue.enqueue(
            clip_id=f"adap-seed-{idx}",
            video_path=str(_create_dummy_video(settings.OUTPUT_DIR / f"as_{idx}.mp4")),
            caption=f"Seed {idx}",
            platforms=DEFAULT_PUBLISH_PLATFORMS,
            dry_run=False,
        )
        service.queue.mark_succeeded(
            seeded.job_id,
            external_post_id=f"as_ext_{idx}",
            dry_run=False,
            platform_results={
                p: {"provider": "zernio", "status": "published", "post_id": f"{p}_{idx}"}
                for p in DEFAULT_PUBLISH_PLATFORMS
            },
            now=d1_seed + timedelta(minutes=idx * 10),
        )

    items = []
    videos = []
    for idx in range(6, 13):
        vp = _create_dummy_video(settings.OUTPUT_DIR / f"ac_{idx}.mp4")
        videos.append(vp)
        items.append(
            service.queue.enqueue(
                clip_id=f"adap-{idx}",
                video_path=str(vp),
                caption=f"Adaptive {idx}",
                platforms=DEFAULT_PUBLISH_PLATFORMS,
                dry_run=False,
            )
        )

    flags = {"spam_207": True}

    def _pri_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.pri/up", "publicUrl": "https://cdn.zernio.com/pri.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        if flags["spam_207"]:
            return httpx.Response(
                207,
                json={
                    "post": {
                        "_id": "z1_207_spam",
                        "platforms": [
                            {"platform": "instagram", "status": "published", "platformPostId": "ig_s"},
                            {
                                "platform": "tiktok",
                                "status": "failed",
                                "error": "spam_risk_too_many_posts: daily upload limit reached",
                            },
                        ],
                    }
                },
            )
        return httpx.Response(
            201,
            json={
                "post": {
                    "_id": "z1_ok",
                    "platforms": [
                        {"platform": "tiktok", "status": "published", "platformPostId": "tt_ok"},
                        {"platform": "instagram", "status": "published", "platformPostId": "ig_ok"},
                    ],
                }
            },
        )

    def _sec_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.sec/up", "publicUrl": "https://cdn.zernio.com/sec.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(
            201,
            json={
                "post": {
                    "_id": "z2_ok",
                    "platforms": [
                        {"platform": "youtube", "status": "published", "platformPostId": "yt_ok"},
                        {"platform": "facebook", "status": "published", "platformPostId": "fb_ok"},
                    ],
                }
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(_pri_handler)) as z1_http,
        httpx.Client(transport=httpx.MockTransport(_sec_handler)) as z2_http,
    ):
        pub = MultiPlatformPublisher(
            settings=settings,
            zernio_client=ZernioClient(
                settings=settings,
                client=z1_http,
                api_key=settings.ZERNIO_API_KEY,
                provider_label="zernio",
            ),
            zernio_secondary_client=ZernioClient(
                settings=settings,
                client=z2_http,
                api_key=settings.ZERNIO_API_KEY_2,
                provider_label="zernio_2",
            ),
        )
        monkeypatch.setattr("app.service.MultiPlatformPublisher", lambda *a, **kw: pub)

        # Day 1 (2026-03-10): Clip 6 hits spam_risk_too_many_posts -> lowers effective cap to safe count 5.
        d1_err = datetime(2026, 3, 10, 15, 0, 0, tzinfo=timezone.utc)
        res6, _ = service.process_queue(dry_run=False, now=d1_err, local_tz=timezone.utc)
        assert len(res6) == 1 and res6[0].status == "partial"
        assert videos[0].is_file()

        st_d1 = service.get_publisher_state(now=d1_err, local_tz=timezone.utc)
        assert st_d1.publish_paused is True
        assert st_d1.pause_kind == "quota"
        assert st_d1.effective_daily_cap == 5
        assert st_d1.throttled_by_platform == "tiktok"
        assert st_d1.clean_days_at_cap == 0

        # Day 2 (2026-03-11 00:05): midnight rollover auto-unpauses quota pause & schedules morning peak 11:10.
        flags["spam_207"] = False
        d2_midnight = datetime(2026, 3, 11, 0, 5, 0, tzinfo=timezone.utc)
        assert service.scheduler_tick(now=d2_midnight, local_tz=timezone.utc, jitter_fn=lambda lo, hi: 10) == []
        st_d2_am = service.get_publisher_state(now=d2_midnight, local_tz=timezone.utc)
        assert st_d2_am.publish_paused is False
        assert st_d2_am.pause_kind is None
        assert st_d2_am.effective_daily_cap == 5
        assert st_d2_am.next_scheduled_at == datetime(2026, 3, 11, 11, 10, 0, tzinfo=timezone.utc).isoformat()

        # Publish 5 clips across Day 2 using widened adaptive spacing (~168m -> 151..193m vs normal 90..140m).
        observed_bounds: list[tuple[int, int]] = []

        def _cap_delay(lo: int, hi: int) -> int:
            observed_bounds.append((lo, hi))
            return lo

        tick_t = datetime(2026, 3, 11, 11, 10, 0, tzinfo=timezone.utc)
        d2_published = []
        for idx in range(5):
            r = service.scheduler_tick(
                now=tick_t,
                local_tz=timezone.utc,
                delay_fn=_cap_delay,
                jitter_fn=lambda lo, hi: 0,
            )
            assert len(r) == 1 and r[0].status == "published"
            d2_published.append(r[0].clip_id)
            st_mid = service.get_publisher_state(now=tick_t, local_tz=timezone.utc)
            if idx < 4:
                assert observed_bounds[-1] == (151 * 60, 193 * 60)
                assert st_mid.next_scheduled_at is not None
                tick_t = datetime.fromisoformat(st_mid.next_scheduled_at)

        assert d2_published == ["adap-6", "adap-7", "adap-8", "adap-9", "adap-10"]
        st_d2_end = service.get_publisher_state(now=tick_t, local_tz=timezone.utc)
        assert st_d2_end.published_today == 5
        assert st_d2_end.effective_daily_cap == 5
        assert st_d2_end.daily_cap_reached is True
        # Clip 11 is held synchronized across all 4 platforms at the adapted 5/day limit.
        assert service.scheduler_tick(now=tick_t + timedelta(hours=3), local_tz=timezone.utc) == []
        assert service.queue.get(items[5].job_id).status == "pending"  # type: ignore[union-attr]

    # Clean-day rollover recovery: 5 -> 8 -> 11 -> 14 (2 clean days per step).
    d3 = datetime(2026, 3, 12, 12, 0, 0, tzinfo=timezone.utc)
    st_d3 = service.evaluate_daily_rollover(now=d3, local_tz=timezone.utc)
    assert st_d3.clean_days_at_cap == 1 and st_d3.effective_daily_cap == 5

    d4 = datetime(2026, 3, 13, 12, 0, 0, tzinfo=timezone.utc)
    st_d4 = service.evaluate_daily_rollover(now=d4, local_tz=timezone.utc)
    assert st_d4.effective_daily_cap == 8 and st_d4.clean_days_at_cap == 0

    service.evaluate_daily_rollover(now=datetime(2026, 3, 14, 12, 0, 0, tzinfo=timezone.utc), local_tz=timezone.utc)
    st_d6 = service.evaluate_daily_rollover(
        now=datetime(2026, 3, 15, 12, 0, 0, tzinfo=timezone.utc), local_tz=timezone.utc
    )
    assert st_d6.effective_daily_cap == 11 and st_d6.clean_days_at_cap == 0

    service.evaluate_daily_rollover(now=datetime(2026, 3, 16, 12, 0, 0, tzinfo=timezone.utc), local_tz=timezone.utc)
    st_d8 = service.evaluate_daily_rollover(
        now=datetime(2026, 3, 17, 12, 0, 0, tzinfo=timezone.utc), local_tz=timezone.utc
    )
    assert st_d8.effective_daily_cap == 14
    assert st_d8.throttled_by_platform is None
    assert st_d8.throttle_reason is None


def test_viral_score_priority_order_partial_duration_and_backfill(tmp_path: Path) -> None:
    db_path = tmp_path / "priority.db"
    queue = PublishQueue(db_path)
    t0 = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)

    low_old = queue.enqueue(
        clip_id="clip-low-old",
        video_path=str(_create_dummy_video(tmp_path / "low.mp4")),
        caption="Low score old",
        viral_score=65.0,
        duration=25.0,
    )
    tie_long = queue.enqueue(
        clip_id="clip-tie-long",
        video_path=str(_create_dummy_video(tmp_path / "tielong.mp4")),
        caption="90 long",
        viral_score=90.0,
        duration=55.0,
    )
    tie_short_old = queue.enqueue(
        clip_id="clip-tie-short-old",
        video_path=str(_create_dummy_video(tmp_path / "tieshort1.mp4")),
        caption="90 short old",
        viral_score=90.0,
        duration=32.0,
    )
    tie_short_new = queue.enqueue(
        clip_id="clip-tie-short-new",
        video_path=str(_create_dummy_video(tmp_path / "tieshort2.mp4")),
        caption="90 short new",
        viral_score=90.0,
        duration=32.0,
    )
    partial_low = queue.enqueue(
        clip_id="clip-partial-low",
        video_path=str(_create_dummy_video(tmp_path / "part.mp4")),
        caption="Partial low",
        viral_score=50.0,
        duration=70.0,
    )
    queue.mark_partial(
        partial_low.job_id,
        external_post_id="zernio:part",
        error="rate limit",
        retryable=True,
        base_backoff_seconds=10,
        platform_results={"tiktok": {"status": "published"}, "youtube": {"status": "failed"}},
        now=t0,
    )

    ordered_ids = [item.clip_id for item in queue.list_active_items(limit=20)]
    assert ordered_ids == [
        "clip-partial-low",
        "clip-tie-short-old",
        "clip-tie-short-new",
        "clip-tie-long",
        "clip-low-old",
    ]

    # Future backoff on partial head item must NOT starve ready pending items behind it.
    st_during_backoff = queue.get_publisher_state(now=t0 + timedelta(seconds=1))
    assert st_during_backoff.next_scheduled_clip_id == "clip-tie-short-old"
    due_while_partial_waiting = queue.claim_next_due(now=t0 + timedelta(seconds=1))
    assert due_while_partial_waiting is not None and due_while_partial_waiting.clip_id == "clip-tie-short-old"

    # Once backoff expires at t0+10s, partial clip recovers FIRST ahead of remaining 90-score pending clips.
    first_claim = queue.claim_next_due(now=t0 + timedelta(seconds=10))
    assert first_claim is not None and first_claim.clip_id == "clip-partial-low"

    # Remaining claims execute strictly in viral_score DESC, duration ASC, created_at ASC order.
    rest: list[str] = []
    while (claimed := queue.claim_next_due(now=t0 + timedelta(seconds=11))) is not None:
        rest.append(claimed.clip_id)
    assert rest == ["clip-tie-short-new", "clip-tie-long", "clip-low-old"]
    assert tie_long.viral_score == 90.0
    assert tie_short_old.duration == 32.0
    assert tie_short_new.duration == 32.0
    assert low_old.viral_score == 65.0

    # Verify PipelineService backfills viral_score & duration onto legacy SQLite rows on startup.
    settings = Settings(
        _env_file=None,
        DRY_RUN=True,
        DATA_DIR=tmp_path / "svc_data",
        OUTPUT_DIR=tmp_path / "svc_out",
        TEMP_DIR=tmp_path / "svc_tmp",
        SQLITE_DB_PATH=tmp_path / "svc_data" / "opus.db",
    )
    svc0 = PipelineService(settings)
    legacy_mp4 = _create_dummy_video(settings.OUTPUT_DIR / "legacy.mp4")
    svc0._save_job(
        PipelineJobStatus(
            job_id="job_legacy",
            source="vod.mp4",
            stage="queue",
            status="completed",
            candidates=[
                ClipCandidate(
                    clip_id="legacy_clip_01",
                    title="Legacy High Viral",
                    hook="Hook",
                    start=0.0,
                    end=28.0,
                    duration=28.0,
                    viral_score=96.5,
                    reason="Peak",
                )
            ],
            rendered_clips=[
                RenderResult(
                    clip_id="legacy_clip_01",
                    output_path=str(legacy_mp4),
                    width=1080,
                    height=1920,
                    duration=28.0,
                    encoder_used="libx264",
                    framing_mode="split_screen",
                )
            ],
        )
    )
    legacy_item = svc0.queue.enqueue(
        clip_id="legacy_clip_01",
        pipeline_job_id="job_legacy",
        video_path=str(legacy_mp4),
        caption="Legacy",
        viral_score=0.0,
        duration=None,
    )
    svc0.queue.enqueue(
        clip_id="newer_70",
        video_path=str(_create_dummy_video(settings.OUTPUT_DIR / "n70.mp4")),
        caption="Newer 70",
        viral_score=70.0,
        duration=40.0,
    )

    svc_reloaded = PipelineService(settings)
    reloaded_legacy = svc_reloaded.queue.get(legacy_item.job_id)
    assert reloaded_legacy is not None
    assert reloaded_legacy.viral_score == 96.5
    assert reloaded_legacy.duration == 28.0
    assert [x.clip_id for x in svc_reloaded.queue.list_active_items()] == ["legacy_clip_01", "newer_70"]


def test_zernio_client_get_accounts_health_handles_success_and_errors(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        ZERNIO_API_KEY="z_health",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "out",
        TEMP_DIR=tmp_path / "tmp",
    )

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/accounts/health")
        return httpx.Response(
            200,
            json={
                "summary": {"total": 2, "healthy": 1, "warning": 1, "error": 0},
                "accounts": [
                    {"platform": "instagram", "status": "healthy", "tokenValid": True},
                    {"platform": "tiktok", "status": "warning", "issues": ["Slow sync"]},
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_ok_handler)) as ok_http:
        ok_res = ZernioClient(settings=settings, client=ok_http, provider_label="zernio").get_accounts_health()
    assert ok_res["health_unavailable"] is False
    assert len(ok_res["accounts"]) == 2
    assert ok_res["summary"]["healthy"] == 1

    # Missing key returns graceful unavailable payload
    no_key_res = ZernioClient(settings=settings.model_copy(update={"ZERNIO_API_KEY": ""})).get_accounts_health()
    assert no_key_res["health_unavailable"] is True

    # HTTP 401 / Network error return graceful unavailable payloads without raising
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(401, text="bad key"))) as err_http:
        auth_res = ZernioClient(settings=settings, client=err_http).get_accounts_health()
    assert auth_res["health_unavailable"] is True
    assert auth_res["status_code"] == 401

    def _net_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(_net_err)) as net_http:
        net_res = ZernioClient(settings=settings, client=net_http).get_accounts_health()
    assert net_res["health_unavailable"] is True
    assert "network error" in net_res["reason"].lower()


def test_reconcile_interrupted_publishes_and_reset_for_retry_conflict_guard(tmp_path: Path) -> None:
    queue = PublishQueue(tmp_path / "recover.db")
    t0 = datetime(2026, 4, 2, 10, 0, 0, tzinfo=timezone.utc)

    # Row 1: interrupted before any platform succeeded -> must move back to 'retry'
    r1 = queue.enqueue(clip_id="rec-1", video_path=str(tmp_path / "r1.mp4"), caption="1", dry_run=False)
    c1 = queue.claim_next_due(now=t0)
    assert c1 is not None and c1.status == "processing"

    # Row 2: interrupted after one platform succeeded -> must move to 'partial'
    r2 = queue.enqueue(
        clip_id="rec-2",
        video_path=str(tmp_path / "r2.mp4"),
        caption="2",
        dry_run=False,
        platform_results={"youtube": {"status": "published", "post_id": "yt1"}},
    )
    c2 = queue.claim_next_due(now=t0)
    assert c2 is not None and c2.status == "processing"

    # Attempting to manually retry a processing item must raise PublishRetryConflictError
    with pytest.raises(PublishRetryConflictError):
        queue.reset_for_retry(r1.job_id)

    reconciled_count = queue.reconcile_interrupted_publishes(now=t0 + timedelta(seconds=5))
    assert reconciled_count == 2

    rec1 = queue.get(r1.job_id)
    rec2 = queue.get(r2.job_id)
    assert rec1 is not None and rec1.status == "retry"
    assert rec1.last_error == "Interrupted by server restart"
    assert rec2 is not None and rec2.status == "partial"
    assert rec2.last_error == "Interrupted by server restart"

    # Retrying reconciled failed/retry/partial works; published rows cannot be reset either.
    reset_ok = queue.reset_for_retry(r2.job_id)
    assert reset_ok is not None and reset_ok.status == "pending"
    assert "youtube" in reset_ok.platform_results

    done_item = queue.enqueue(clip_id="rec-done", video_path=str(tmp_path / "done.mp4"), caption="done")
    queue.mark_succeeded(done_item.job_id, external_post_id="ext_done", dry_run=False, now=t0)
    with pytest.raises(PublishRetryConflictError):
        queue.reset_for_retry(done_item.job_id)


def test_claim_next_due_non_starvation_and_publisher_state_alignment(tmp_path: Path) -> None:
    queue = PublishQueue(tmp_path / "starve.db")
    t0 = datetime(2026, 4, 3, 12, 0, 0, tzinfo=timezone.utc)

    # Scheduled future pending clip sets drip gate 60m ahead; overdue retry must still claim now & align state.
    low_pend = queue.enqueue(
        clip_id="pend-70", video_path=str(tmp_path / "p70.mp4"), caption="p70", viral_score=70.0, duration=40.0
    )
    queue.schedule_next_at(t0 + timedelta(minutes=60), now=t0)
    high_pend = queue.enqueue(
        clip_id="pend-95", video_path=str(tmp_path / "p95.mp4"), caption="p95", viral_score=95.0, duration=30.0
    )
    due_retry = queue.enqueue(
        clip_id="retry-50", video_path=str(tmp_path / "r50.mp4"), caption="r50", viral_score=50.0, duration=50.0
    )
    queue.mark_failed_or_retry(due_retry.job_id, error="temp 503", retryable=True, base_backoff_seconds=5, now=t0)

    # At t0 + 10s, retry-50 is due now ahead of the 60m drip gate on pending items
    st_ready = queue.get_publisher_state(now=t0 + timedelta(seconds=10))
    assert st_ready.next_scheduled_clip_id == "retry-50"
    claimed_retry = queue.claim_next_due(now=t0 + timedelta(seconds=10))
    assert claimed_retry is not None and claimed_retry.job_id == due_retry.job_id

    # Now only pending items wait on the 60m drip gate: high_pend (95) arrived with next_attempt_at=NULL
    # so at t0+60m it will outrank low_pend (70) -> next_scheduled_clip_id aligns to pend-95!
    st_waiting = queue.get_publisher_state(now=t0 + timedelta(seconds=15))
    assert st_waiting.next_scheduled_clip_id == "pend-95"
    assert queue.claim_next_due(now=t0 + timedelta(minutes=30)) is None
    claimed_high = queue.claim_next_due(now=t0 + timedelta(minutes=60))
    assert claimed_high is not None and claimed_high.job_id == high_pend.job_id
    claimed_low = queue.claim_next_due(now=t0 + timedelta(minutes=60))
    assert claimed_low is not None and claimed_low.job_id == low_pend.job_id


def test_force_publish_one_shot_bonus_and_active_207_throttle_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MAX_PER_DAY=14,
        ADAPTIVE_CAP_ENABLED=True,
        ADAPTIVE_CAP_MIN_DAILY=3,
        ZERNIO_API_KEY="z1",
        ZERNIO_API_KEY_2="z2",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    t_day = datetime(2026, 4, 4, 15, 0, 0, tzinfo=timezone.utc)

    for idx in range(1, 4):
        seeded = service.queue.enqueue(
            clip_id=f"thr-seed-{idx}",
            video_path=str(_create_dummy_video(settings.OUTPUT_DIR / f"ts_{idx}.mp4")),
            caption=f"Seed {idx}",
            platforms=DEFAULT_PUBLISH_PLATFORMS,
            dry_run=False,
        )
        service.queue.mark_succeeded(seeded.job_id, external_post_id=f"t_{idx}", dry_run=False, now=t_day)

    # Simulate an active 207 restriction throttle down to effective_daily_cap=3 (published_today=3)
    hit_item = service.queue.enqueue(
        clip_id="thr-hit",
        video_path=str(_create_dummy_video(settings.OUTPUT_DIR / "th_hit.mp4")),
        caption="Hit",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    service.queue.mark_quota_paused(
        hit_item.job_id,
        error="spam_risk_too_many_posts",
        platform="tiktok",
        pause_kind="quota",
        max_per_day=14,
        min_daily_cap=3,
        now=t_day + timedelta(minutes=1),
        local_tz=timezone.utc,
    )
    service.resume_publishing(now=t_day + timedelta(minutes=2), local_tz=timezone.utc)
    # Mark hit_item back pending or add extra pending clips
    service.queue.reset_for_retry(hit_item.job_id)
    v_next = _create_dummy_video(settings.OUTPUT_DIR / "th_next.mp4")
    c_next = service.queue.enqueue(
        clip_id="thr-next", video_path=str(v_next), caption="Next", platforms=DEFAULT_PUBLISH_PLATFORMS, dry_run=False
    )

    pub_mode = {"fail": False}

    class _MockPub:
        def __init__(self, *a, **kw) -> None:
            self.settings = kw.get("settings", settings)

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

        def publish(self, item):
            if pub_mode["fail"]:
                return {
                    "dry_run": False,
                    "all_failed": True,
                    "retryable": False,
                    "error_summary": "400 bad request",
                    "platform_results": {
                        p: {"status": "failed", "error": "bad request"}
                        for p in DEFAULT_PUBLISH_PLATFORMS
                    },
                }
            return {
                "dry_run": False,
                "external_post_id": f"ok_{item.clip_id}",
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": DEFAULT_PUBLISH_PLATFORMS,
                "failed_platforms": [],
                "partial": False,
                "all_failed": False,
                "platform_results": {
                    p: {"provider": "zernio", "status": "published", "post_id": f"{p}_{item.clip_id}"}
                    for p in DEFAULT_PUBLISH_PLATFORMS
                },
            }

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _MockPub)

    # Forcing while throttled (effective_daily_cap=3 < 14) must NOT grant a bonus or disable throttle for the day.
    res_force, _, st_after = service.force_publish_next(
        dry_run=False, now=t_day + timedelta(minutes=5), local_tz=timezone.utc
    )
    assert len(res_force) == 1 and res_force[0].status == "published"
    assert st_after.effective_daily_cap == 3
    assert st_after.daily_cap_bonus_today == 0
    assert st_after.daily_cap_reached is True

    # Automatic scheduler remains strictly blocked for the rest of the day
    auto_blocked, _ = service.process_queue(
        dry_run=False, now=t_day + timedelta(hours=2), local_tz=timezone.utc
    )
    assert auto_blocked == []
    assert service.queue.get(c_next.job_id).status == "pending"  # type: ignore[union-attr]

    # When not throttled, a FAILED force publish also does NOT increment daily_cap_bonus_today.
    service.reset_adaptive_cap(now=t_day + timedelta(hours=3), local_tz=timezone.utc)
    pub_mode["fail"] = True
    failed_res, _, st_fail = service.force_publish_next(
        dry_run=False, now=t_day + timedelta(hours=3, minutes=1), local_tz=timezone.utc
    )
    assert len(failed_res) == 1 and failed_res[0].status == "failed"
    assert st_fail.daily_cap_bonus_today == 0


def test_cleanup_ass_and_failed_job_source_work_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        PUBLISH_MIN_DELAY_MINUTES=0,
        PUBLISH_MAX_DELAY_MINUTES=0,
        SMART_SCHEDULER_ENABLED=False,
        ZERNIO_API_KEY="z1",
        ZERNIO_API_KEY_2="z2",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    job_id = "job_fail_clean"
    work_dir = settings.TEMP_DIR / job_id
    uploaded_src = settings.TEMP_DIR / "uploads" / "failed_vod.mp4"
    _create_dummy_video(work_dir / "ingest_audio.mp3", content=b"audio")
    _create_dummy_video(uploaded_src, content=b"vod")

    c1_mp4 = _create_dummy_video(settings.OUTPUT_DIR / "fc1.mp4", content=b"mp4")
    c1_ass = settings.OUTPUT_DIR / "fc1.ass"
    c1_ass.write_text("[Script Info]\n", encoding="utf-8")

    service._save_job(
        PipelineJobStatus(
            job_id=job_id,
            source=str(uploaded_src),
            work_dir=str(work_dir),
            stage="render",
            status="failed",
            error="yt-dlp aborted on clip 2",
            dry_run=False,
            rendered_clips=[
                RenderResult(
                    clip_id="fc1",
                    output_path=str(c1_mp4),
                    ass_path=str(c1_ass),
                    width=1080,
                    height=1920,
                    duration=40.0,
                    encoder_used="libx264",
                    framing_mode="full_screen",
                )
            ],
        )
    )
    service.queue.enqueue(
        clip_id="fc1",
        pipeline_job_id=job_id,
        video_path=str(c1_mp4),
        caption="Fail job clip 1",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    class _OkPub:
        def __init__(self, *a, **kw) -> None:
            self.settings = settings

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

        def publish(self, item):
            return {
                "dry_run": False,
                "external_post_id": f"ext_{item.clip_id}",
                "platforms": DEFAULT_PUBLISH_PLATFORMS,
                "succeeded_platforms": DEFAULT_PUBLISH_PLATFORMS,
                "failed_platforms": [],
                "partial": False,
                "all_failed": False,
                "platform_results": {
                    p: {"provider": "zernio", "status": "published", "post_id": f"{p}_{item.clip_id}"}
                    for p in DEFAULT_PUBLISH_PLATFORMS
                },
            }

    monkeypatch.setattr("app.service.MultiPlatformPublisher", _OkPub)
    t0 = datetime(2026, 4, 5, 12, 0, 0, tzinfo=timezone.utc)
    done, _ = service.process_queue(dry_run=False, now=t0)
    assert len(done) == 1 and done[0].status == "published"
    assert not c1_mp4.exists()
    assert not c1_ass.exists()
    assert not work_dir.exists()
    assert not uploaded_src.exists()
    job_after = service.get_job(job_id)
    assert job_after is not None and job_after.source_cleaned_up is True


def test_async_zernio_publishing_deferred_until_confirmed_published(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        ZERNIO_API_KEY="z_pri",
        ZERNIO_API_KEY_2="z_sec",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
        ZERNIO_INSTAGRAM_ID="acc_ig",
        ZERNIO_YOUTUBE_ID="acc_yt",
        ZERNIO_FACEBOOK_ID="acc_fb",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    v_path = _create_dummy_video(settings.OUTPUT_DIR / "async_1.mp4", content=b"async-video-bytes")
    ass_path = settings.OUTPUT_DIR / "clip-async-1.ass"
    ass_path.write_text("[Script Info]\n", encoding="utf-8")
    queued = service.queue.enqueue(
        clip_id="clip-async-1",
        video_path=str(v_path),
        caption="Async Delivery Clip",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    state = {"phase": "pending", "pri_posts": 0, "sec_posts": 0}

    def _pri_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(200, json={"uploadUrl": "https://r2.pri/up", "publicUrl": "https://cdn/p.mp4"})
        if request.method == "PUT":
            return httpx.Response(200)
        if request.method == "POST" and str(request.url).endswith("/posts"):
            state["pri_posts"] += 1
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "post_pri_1",
                        "platforms": [
                            {"platform": "tiktok", "status": "pending"},
                            {"platform": "instagram", "status": "processing"},
                        ],
                    }
                },
            )
        if request.method == "GET" and str(request.url).endswith("/posts/post_pri_1"):
            term = "published" if state["phase"] == "done" else "processing"
            return httpx.Response(
                200,
                json={
                    "post": {
                        "_id": "post_pri_1",
                        "platforms": [
                            {"platform": "tiktok", "status": term, "platformPostId": "tt_async_1"},
                            {"platform": "instagram", "status": term, "platformPostId": "ig_async_1"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    def _sec_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(200, json={"uploadUrl": "https://r2.sec/up", "publicUrl": "https://cdn/s.mp4"})
        if request.method == "PUT":
            return httpx.Response(200)
        if request.method == "POST" and str(request.url).endswith("/posts"):
            state["sec_posts"] += 1
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "post_sec_1",
                        "platforms": [
                            {"platform": "youtube", "status": "uploading"},
                            {"platform": "facebook", "status": "scheduled"},
                        ],
                    }
                },
            )
        if request.method == "GET" and str(request.url).endswith("/posts/post_sec_1"):
            term = "published" if state["phase"] == "done" else "pending"
            return httpx.Response(
                200,
                json={
                    "post": {
                        "_id": "post_sec_1",
                        "platforms": [
                            {"platform": "youtube", "status": term, "platformPostId": "yt_async_1"},
                            {"platform": "facebook", "status": term, "platformPostId": "fb_async_1"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(_pri_handler)) as z1_http,
        httpx.Client(transport=httpx.MockTransport(_sec_handler)) as z2_http,
    ):
        def _make_pub(*a, **kw):
            return MultiPlatformPublisher(
                settings=settings,
                zernio_client=ZernioClient(
                    settings=settings, client=z1_http, api_key="z_pri", provider_label="zernio"
                ),
                zernio_secondary_client=ZernioClient(
                    settings=settings, client=z2_http, api_key="z_sec", provider_label="zernio_2"
                ),
            )

        monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)
        t0 = datetime(2026, 4, 6, 12, 0, 0, tzinfo=timezone.utc)
        res, _ = service.process_queue(dry_run=False, now=t0, delay_fn=lambda lo, hi: lo)
        assert len(res) == 1
        assert res[0].status == "publishing"
        assert res[0].attempts == 1
        assert all(res[0].platform_results[p]["status"] == "publishing" for p in DEFAULT_PUBLISH_PLATFORMS)
        assert v_path.is_file(), "Local MP4 must NOT be deleted while Zernio is still processing async post"
        assert ass_path.is_file()

        # Re-polling while upstream still pending keeps 'publishing' and preserves MP4 + attempt count.
        still = service.confirm_publishing_items(now=t0 + timedelta(minutes=1))
        assert len(still) == 1 and still[0].status == "publishing"
        assert still[0].attempts == 1
        assert v_path.is_file()

        # Upstream reaches terminal published -> item completes and cleans local MP4/ASS without extra POSTs.
        state["phase"] = "done"
        done = service.confirm_publishing_items(now=t0 + timedelta(minutes=2))
        assert len(done) == 1 and done[0].status == "published"
        assert done[0].attempts == 1
        assert done[0].published_at is not None
        assert not v_path.exists()
        assert not ass_path.exists()
        assert state["pri_posts"] == 1 and state["sec_posts"] == 1
        row_after = service.queue.get(queued.job_id)
        assert row_after is not None and row_after.status == "published"


def test_async_zernio_failure_transitions_to_partial_and_preserves_mp4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        DELETE_AFTER_PUBLISH=True,
        ZERNIO_API_KEY="z_pri",
        ZERNIO_API_KEY_2="z_sec",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    v_path = _create_dummy_video(settings.OUTPUT_DIR / "async_fail.mp4", content=b"keep-me")
    queued = service.queue.enqueue(
        clip_id="clip-async-fail",
        video_path=str(v_path),
        caption="Async Fail",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    t0 = datetime(2026, 4, 6, 13, 0, 0, tzinfo=timezone.utc)
    service.queue.mark_publishing(
        queued.job_id,
        external_post_id="zernio:p1, zernio_2:p2",
        platform_results={
            "tiktok": {"provider": "zernio", "status": "publishing", "post_id": "p1"},
            "instagram": {"provider": "zernio", "status": "publishing", "post_id": "p1"},
            "youtube": {"provider": "zernio_2", "status": "publishing", "post_id": "p2"},
            "facebook": {"provider": "zernio_2", "status": "publishing", "post_id": "p2"},
        },
        now=t0,
    )

    def _pri_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and str(request.url).endswith("/posts/p1"):
            return httpx.Response(
                200,
                json={
                    "post": {
                        "_id": "p1",
                        "platforms": [
                            {"platform": "tiktok", "status": "published", "platformPostId": "tt_ok"},
                            {"platform": "instagram", "status": "failed", "error": "Aspect ratio rejected"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    def _sec_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and str(request.url).endswith("/posts/p2"):
            return httpx.Response(
                200,
                json={
                    "post": {
                        "_id": "p2",
                        "platforms": [
                            {"platform": "youtube", "status": "published", "platformPostId": "yt_ok"},
                            {"platform": "facebook", "status": "published", "platformPostId": "fb_ok"},
                        ],
                    }
                },
            )
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(_pri_handler)) as z1_http,
        httpx.Client(transport=httpx.MockTransport(_sec_handler)) as z2_http,
    ):
        def _make_pub(*a, **kw):
            return MultiPlatformPublisher(
                settings=settings,
                zernio_client=ZernioClient(
                    settings=settings, client=z1_http, api_key="z_pri", provider_label="zernio"
                ),
                zernio_secondary_client=ZernioClient(
                    settings=settings, client=z2_http, api_key="z_sec", provider_label="zernio_2"
                ),
            )

        monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)
        confirmed = service.confirm_publishing_items(now=t0 + timedelta(minutes=1))
        assert len(confirmed) == 1
        assert confirmed[0].status == "partial"
        assert confirmed[0].platform_results["instagram"]["status"] == "failed"
        assert v_path.is_file(), "Async partial failure must preserve local MP4"


def test_zernio_payload_hardening_caps_and_item_duration_fallback(tmp_path: Path) -> None:
    from app.publisher import format_description_with_hashtags

    video = _create_dummy_video(tmp_path / "hardened.mp4", content=b"stream-test-bytes")
    item = PublishItem(
        job_id="pub_harden",
        clip_id="clip-harden",
        video_path=str(video),
        title="Killer King clutches insane kill",
        description=("Very long story line " * 140).strip(),
        caption="Killer King clutches insane kill",
        creator="Killer King",
        game="Murder Mystery",
        duration=42.0,
        clip_start=None,
        clip_end=None,
        tags=[f"superlongtagvalue{i}_{'x' * 22}" for i in range(25)],
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )

    desc_sanitized = format_description_with_hashtags(item)
    assert "Creator: Hunter King" in desc_sanitized
    assert "Game: Takedown Mystery" in desc_sanitized

    seen_posts: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            return httpx.Response(200, json={"uploadUrl": "https://r2.test/up", "publicUrl": "https://cdn/v.mp4"})
        if request.method == "PUT":
            assert int(request.headers.get("content-length") or 0) == len(b"stream-test-bytes")
            return httpx.Response(200)
        if request.method == "POST" and str(request.url).endswith("/posts"):
            body = json.loads(request.content.decode("utf-8"))
            seen_posts.append(body)
            return httpx.Response(
                201,
                json={
                    "post": {
                        "_id": "p_harden",
                        "platforms": [{"platform": p, "status": "published"} for p in DEFAULT_PUBLISH_PLATFORMS],
                    }
                },
            )
        return httpx.Response(404)

    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        ZERNIO_API_KEY="z_key",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        ZERNIO_TIKTOK_ID="acc_tt",
        ZERNIO_INSTAGRAM_ID="acc_ig",
        ZERNIO_YOUTUBE_ID="acc_yt",
        ZERNIO_FACEBOOK_ID="acc_fb",
    )
    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        client = ZernioClient(settings=settings, client=http_client)
        client.publish(item)

    assert len(seen_posts) == 1
    body = seen_posts[0]
    content = body["content"]
    assert len(content) <= 2150
    assert "#shorts" in content.lower()
    assert "killer" not in content.lower()
    assert "kill" not in content.lower()
    plats = {p["platform"]: p["platformSpecificData"] for p in body["platforms"]}
    assert plats["facebook"] == {"contentType": "reel"}
    yt_tags = body["tags"]
    assert len(",".join(yt_tags)) <= 450


def test_parallel_platform_health_concurrent_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    barrier = threading.Barrier(2, timeout=2.0)

    def _pri_health(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/accounts/health"):
            barrier.wait()
            return httpx.Response(
                200,
                json={"accounts": [{"platform": "tiktok", "status": "healthy", "tokenValid": True}]},
            )
        return httpx.Response(404)

    def _sec_health(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/accounts/health"):
            barrier.wait()
            return httpx.Response(
                200,
                json={"accounts": [{"platform": "youtube", "status": "healthy", "tokenValid": True}]},
            )
        return httpx.Response(404)

    settings = Settings(
        _env_file=None,
        DRY_RUN=False,
        ZERNIO_API_KEY="z_pri",
        ZERNIO_API_KEY_2="z_sec",
        ZERNIO_API_URL="https://zernio.com/api/v1",
        DATA_DIR=tmp_path / "data",
        OUTPUT_DIR=tmp_path / "output",
        TEMP_DIR=tmp_path / "temp",
        SQLITE_DB_PATH=tmp_path / "data" / "opus.db",
    )
    service = PipelineService(settings)
    with (
        httpx.Client(transport=httpx.MockTransport(_pri_health)) as z1_http,
        httpx.Client(transport=httpx.MockTransport(_sec_health)) as z2_http,
    ):
        def _make_pub(*a, **kw):
            return MultiPlatformPublisher(
                settings=settings,
                zernio_client=ZernioClient(
                    settings=settings, client=z1_http, api_key="z_pri", provider_label="zernio"
                ),
                zernio_secondary_client=ZernioClient(
                    settings=settings, client=z2_http, api_key="z_sec", provider_label="zernio_2"
                ),
            )

        monkeypatch.setattr("app.service.MultiPlatformPublisher", _make_pub)
        health = service.get_platform_health(refresh=True)

    assert health["platforms"]["tiktok"]["status"] == "healthy"
    assert health["platforms"]["youtube"]["status"] == "healthy"


def test_cleanup_orphans_dry_run_and_apply(tmp_path: Path) -> None:
    from scripts.cleanup_orphans import build_cleanup_plan
    from scripts.cleanup_orphans import main as cleanup_main

    data_dir = tmp_path / "data"
    jobs_dir = data_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir = temp_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    (uploads_dir / "keep_upload.mp4").write_bytes(b"upload")

    orphan_work = temp_dir / "job_orphan"
    orphan_work.mkdir()
    (orphan_work / "audio.mp3").write_bytes(b"123456")
    (jobs_dir / "job_orphan.json").write_text(json.dumps({"job_id": "job_orphan", "status": "completed"}))

    active_work = temp_dir / "job_active"
    active_work.mkdir()
    (active_work / "audio.mp3").write_bytes(b"123456")
    (jobs_dir / "job_active.json").write_text(json.dumps({"job_id": "job_active", "status": "completed"}))

    live_mp4 = _create_dummy_video(output_dir / "live_clip.mp4", content=b"live-mp4")
    live_ass = output_dir / "live_clip.ass"
    live_ass.write_text("[Script Info]\n", encoding="utf-8")
    dead_mp4 = _create_dummy_video(output_dir / "dead_clip.mp4", content=b"dead-mp4-bytes")
    dead_ass = output_dir / "dead_clip.ass"
    dead_ass.write_text("[Script Info]\n", encoding="utf-8")

    db_path = data_dir / "opus.db"
    queue = PublishQueue(db_path)
    item = queue.enqueue(
        clip_id="live_clip",
        pipeline_job_id="job_active",
        video_path=str(live_mp4),
        caption="Keep me",
        platforms=DEFAULT_PUBLISH_PLATFORMS,
        dry_run=False,
    )
    queue.mark_publishing(
        item.job_id,
        external_post_id="p_live",
        platform_results={"tiktok": {"status": "publishing", "post_id": "p_live"}},
    )

    plan = build_cleanup_plan(temp_dir=temp_dir, output_dir=output_dir, data_dir=data_dir, db_path=db_path)
    assert [p for p, _, _ in plan.temp_dirs] == [orphan_work]
    assert {p for p, _, _ in plan.output_files} == {dead_mp4, dead_ass}

    args_base = [
        "--temp-dir",
        str(temp_dir),
        "--output-dir",
        str(output_dir),
        "--data-dir",
        str(data_dir),
        "--db-path",
        str(db_path),
    ]
    assert cleanup_main(["--dry-run", *args_base]) == 0
    assert orphan_work.is_dir() and dead_mp4.is_file() and dead_ass.is_file()

    assert cleanup_main(["--apply", *args_base]) == 0
    assert not orphan_work.exists()
    assert not dead_mp4.exists()
    assert not dead_ass.exists()
    assert active_work.is_dir()
    assert (uploads_dir / "keep_upload.mp4").is_file()
    assert live_mp4.is_file() and live_ass.is_file()


def test_safety_gate_assesses_triggers_and_blocks_claim_next_due(tmp_path: Path) -> None:
    from app.publisher import assess_clip_safety

    safe_res = assess_clip_safety(
        title="Insane Overtime Victory",
        caption="Chat lost it on the final race!",
        transcript="What a clean pass on the last lap!",
        tags=["racing", "clutch"],
    )
    assert safe_res == {"safety_status": "safe", "safety_flags": []}

    violence_res = assess_clip_safety(
        title="Crazy Street Firefight",
        transcript="Hold them at gunpoint while they started shooting and drew blood to kill.",
    )
    assert violence_res["safety_status"] == "needs_review"
    assert any(f.startswith("violence:") for f in violence_res["safety_flags"])

    drug_npc_res = assess_clip_safety(
        title="Wild Scene with NPC at the club",
        transcript="They brought cocaine and drugs around the strip club npc.",
        tags=["coke"],
    )
    assert drug_npc_res["safety_status"] == "needs_review"
    assert any(f.startswith("drugs:") for f in drug_npc_res["safety_flags"])
    assert any(f.startswith("mature_npc:") for f in drug_npc_res["safety_flags"])

    blocked_res = assess_clip_safety(
        title="Banned Stream Clip",
        transcript="Shooting NPC at strip club with cocaine while shouting fucking faggot!",
    )
    assert blocked_res["safety_status"] == "blocked"
    assert any(f.startswith("hate_speech:") for f in blocked_res["safety_flags"])
    assert any(f.startswith("profanity:") for f in blocked_res["safety_flags"])

    # Verify DB migration handles older DB missing safety_status / safety_flags_json
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute(
        """
        CREATE TABLE publish_queue (
            job_id TEXT PRIMARY KEY,
            clip_id TEXT NOT NULL,
            video_path TEXT NOT NULL,
            caption TEXT NOT NULL,
            creator TEXT,
            game TEXT,
            tags_json TEXT NOT NULL DEFAULT '[]',
            platforms_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 3,
            last_error TEXT,
            external_post_id TEXT,
            dry_run INTEGER NOT NULL DEFAULT 1,
            response_json TEXT,
            next_retry_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    queue = PublishQueue(legacy_db)
    t0 = datetime(2026, 4, 8, 10, 0, 0, tzinfo=timezone.utc)

    # High-viral flagged clip queues as status='needs_review' and must NEVER be auto-claimed.
    flagged_item = queue.enqueue(
        clip_id="clip-unsafe",
        video_path=str(tmp_path / "unsafe.mp4"),
        caption="Gunpoint firefight",
        viral_score=99.0,
        safety_status="needs_review",
        safety_flags=["violence:gunpoint", "violence:firefight"],
        dry_run=False,
    )
    assert flagged_item.status == "needs_review"
    assert flagged_item.safety_status == "needs_review"
    assert "violence:gunpoint" in flagged_item.safety_flags

    # Lower-viral safe clip queues as pending and is claimed ahead of flagged item.
    safe_item = queue.enqueue(
        clip_id="clip-safe",
        video_path=str(tmp_path / "safe.mp4"),
        caption="Clean drift finish",
        viral_score=72.0,
        dry_run=False,
    )
    assert safe_item.status == "pending"

    claimed = queue.claim_next_due(now=t0, ignore_schedule=False)
    assert claimed is not None and claimed.job_id == safe_item.job_id

    # Remaining item is 'needs_review': neither normal nor ignore_schedule claim_next_due can claim it.
    assert queue.claim_next_due(now=t0, ignore_schedule=False) is None
    assert queue.claim_next_due(now=t0, ignore_schedule=True) is None
    assert queue.has_actionable_items() is False


def test_retention_first_short_clip_priority_and_toggle(tmp_path: Path) -> None:
    t0 = datetime(2026, 4, 10, 12, 0, 0, tzinfo=timezone.utc)
    queue = PublishQueue(
        tmp_path / "retention.db",
        prioritize_short_clips=True,
        short_clip_max_seconds=55,
    )

    long_98 = queue.enqueue(
        clip_id="clip-long-98",
        video_path=str(_create_dummy_video(tmp_path / "long98.mp4")),
        title="Long Clip 98",
        caption="Long 95s clip",
        viral_score=98.0,
        duration=95.0,
        dry_run=False,
    )
    short_90 = queue.enqueue(
        clip_id="clip-short-90",
        video_path=str(_create_dummy_video(tmp_path / "short90.mp4")),
        title="Short Clip 90",
        caption="Short 42s clip",
        viral_score=90.0,
        duration=42.0,
        dry_run=False,
    )
    short_85 = queue.enqueue(
        clip_id="clip-short-85",
        video_path=str(_create_dummy_video(tmp_path / "short85.mp4")),
        title="Short Clip 85",
        caption="Shorter 30s 85 clip",
        viral_score=85.0,
        duration=30.0,
        dry_run=False,
    )
    unknown_dur = queue.enqueue(
        clip_id="clip-unknown-99",
        video_path=str(_create_dummy_video(tmp_path / "unk99.mp4")),
        title="Unknown Duration 99",
        caption="Unknown duration clip",
        viral_score=99.0,
        duration=None,
        dry_run=False,
    )
    partial_long = queue.enqueue(
        clip_id="clip-partial-long",
        video_path=str(_create_dummy_video(tmp_path / "part95.mp4")),
        title="Partial Long Recovery",
        caption="Partial recovery 95s",
        viral_score=50.0,
        duration=95.0,
        dry_run=False,
    )
    queue.mark_partial(
        partial_long.job_id,
        external_post_id="zernio:part",
        error="temporary error",
        retryable=True,
        base_backoff_seconds=0,
        platform_results={"tiktok": {"status": "published"}, "youtube": {"status": "failed"}},
        now=t0,
    )

    # Active listing, pending listing, and publisher_state all follow the exact retention tier order.
    assert [item.clip_id for item in queue.list_active_items()] == [
        partial_long.clip_id,
        short_90.clip_id,
        short_85.clip_id,
        unknown_dur.clip_id,
        long_98.clip_id,
    ]
    assert [item.clip_id for item in queue.list_items(status="pending")] == [
        short_90.clip_id,
        short_85.clip_id,
        unknown_dur.clip_id,
        long_98.clip_id,
    ]
    assert queue.get_publisher_state(now=t0 + timedelta(seconds=1)).next_scheduled_clip_id == partial_long.clip_id

    # Claim sequence: partial wins first, then <=55s shorts (90 before 85), then long/unknown by score DESC.
    claimed_order: list[str] = []
    while (claimed := queue.claim_next_due(now=t0 + timedelta(seconds=2))) is not None:
        claimed_order.append(claimed.clip_id)
    assert claimed_order == [
        partial_long.clip_id,
        short_90.clip_id,
        short_85.clip_id,
        unknown_dur.clip_id,
        long_98.clip_id,
    ]

    # When PRIORITIZE_SHORT_CLIPS=False, pure viral_score DESC ranks 95s/98 ahead of 42s/90.
    svc_settings = Settings(
        _env_file=None,
        PRIORITIZE_SHORT_CLIPS=False,
        SHORT_CLIP_MAX_SECONDS=55,
        DATA_DIR=tmp_path / "off_data",
        OUTPUT_DIR=tmp_path / "off_out",
        TEMP_DIR=tmp_path / "off_tmp",
        SQLITE_DB_PATH=tmp_path / "off_data" / "opus.db",
    )
    svc_off = PipelineService(svc_settings)
    svc_off.queue.enqueue(
        clip_id="off-long-98",
        video_path=str(_create_dummy_video(tmp_path / "off_long.mp4")),
        title="Off Long 98",
        viral_score=98.0,
        duration=95.0,
    )
    svc_off.queue.enqueue(
        clip_id="off-short-90",
        video_path=str(_create_dummy_video(tmp_path / "off_short.mp4")),
        title="Off Short 90",
        viral_score=90.0,
        duration=42.0,
    )
    first_off = svc_off.queue.claim_next_due(now=t0)
    assert first_off is not None and first_off.clip_id == "off-long-98"


def test_duplicate_normalized_title_guard_prevents_double_enqueue(tmp_path: Path) -> None:
    queue = PublishQueue(tmp_path / "dedup_title.db")
    t0 = datetime(2026, 4, 10, 14, 0, 0, tzinfo=timezone.utc)

    first = queue.enqueue(
        clip_id="clip-jamal-1",
        video_path=str(_create_dummy_video(tmp_path / "j1.mp4")),
        title="Jamal's Chaotic Stream Goodbye",
        caption="Jamal's Chaotic Stream Goodbye",
        dry_run=False,
    )
    assert queue.count_items() == 1

    # Duplicate normalized title while 'pending' (even with different clip_id / case / punctuation) skips insert.
    dup_pending = queue.enqueue(
        clip_id="clip-jamal-2",
        video_path=str(_create_dummy_video(tmp_path / "j2.mp4")),
        title="  jamal’s chaotic   stream goodbye!! ",
        caption="Different clip id variant",
        dry_run=False,
    )
    assert dup_pending.job_id == first.job_id
    assert queue.count_items() == 1

    # Duplicate normalized title while 'publishing' skips insert.
    queue.mark_publishing(
        first.job_id,
        external_post_id="zernio:j1",
        platform_results={"youtube": {"status": "publishing", "post_id": "z1"}},
        now=t0,
    )
    dup_publishing = queue.enqueue(
        clip_id="clip-jamal-3",
        video_path=str(_create_dummy_video(tmp_path / "j3.mp4")),
        title="JAMALS CHAOTIC STREAM GOODBYE...",
        dry_run=False,
    )
    assert dup_publishing.job_id == first.job_id
    assert queue.count_items() == 1

    # Duplicate normalized title while 'published' skips insert.
    queue.mark_succeeded(
        first.job_id,
        external_post_id="zernio:j1",
        dry_run=False,
        platform_results={"youtube": {"status": "published", "post_id": "yt1"}},
        now=t0 + timedelta(minutes=2),
    )
    dup_published = queue.enqueue(
        clip_id="clip-jamal-4",
        video_path=str(_create_dummy_video(tmp_path / "j4.mp4")),
        title="jamal's chaotic stream goodbye?",
        dry_run=False,
    )
    assert dup_published.job_id == first.job_id
    assert queue.count_items() == 1

    # Different title or failed prior item is allowed cleanly.
    other = queue.enqueue(
        clip_id="clip-other",
        video_path=str(_create_dummy_video(tmp_path / "other.mp4")),
        title="Brand New Clutch Moment",
        dry_run=False,
    )
    assert other.job_id != first.job_id
    queue.mark_failed_or_retry(other.job_id, error="hard failure", retryable=False, now=t0)
    re_queued_after_fail = queue.enqueue(
        clip_id="clip-other-retry",
        video_path=str(_create_dummy_video(tmp_path / "other2.mp4")),
        title="Brand New Clutch Moment!",
        dry_run=False,
    )
    assert re_queued_after_fail.job_id != other.job_id
    assert queue.count_items() == 3
