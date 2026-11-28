"""Unit and integration tests for persistent PublishQueue and dual-account Zernio publishing."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.models import PipelineJobStatus, RenderResult
from app.publisher import (
    DEFAULT_PUBLISH_PLATFORMS,
    MultiPlatformPublisher,
    PublishQueue,
    ZernioClient,
    ZernioPublishError,
    build_post_caption,
    process_queue_batch,
)
from app.service import PipelineService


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
            return httpx.Response(201, json={"post": {"_id": "z1_post", "platforms": []}})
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
        assert lo == 30 * 60
        assert hi == 120 * 60
        seen_delays.append(2700)
        return 2700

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
        assert seen_delays == [2700]

        clip2_row = service.queue.list_items(limit=10)[0]
        assert clip2_row.clip_id == "clip-dual-2"
        assert clip2_row.next_attempt_at == (t0 + timedelta(seconds=2700)).isoformat()

        # Premature cycle before drip timer elapses processes nothing.
        premature, _ = service.process_queue(dry_run=False, now=t0 + timedelta(minutes=20))
        assert premature == []

        # Cycle 2 once due: publishes Clip 2 and verifies Clip 1 was already deleted before Clip 2 uploaded.
        processed_2, _ = service.process_queue(
            dry_run=False,
            now=t0 + timedelta(seconds=2700),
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
        return httpx.Response(201, json={"post": {"_id": "z1_ok", "platforms": []}})

    def _z2_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/media/presign"):
            state["z2_calls"] += 1
            return httpx.Response(
                200,
                json={"uploadUrl": "https://r2.s.test/up", "publicUrl": "https://cdn.zernio.com/s.mp4"},
            )
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(201, json={"post": {"_id": "z2_ok", "platforms": []}})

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
