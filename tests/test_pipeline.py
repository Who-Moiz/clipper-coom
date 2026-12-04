"""Unit and local integration tests for app.pipeline modules."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.config import Settings
from app.models import TranscriptResult, TranscriptSegment, TranscriptWord
from app.pipeline import (
    AudioIngestError,
    AudioTranscriptionError,
    ClipDownloadError,
    ClipSelectionError,
    align_clip_with_groq,
    build_ytdlp_audio_ingest_command,
    build_ytdlp_section_command,
    build_ytdlp_subtitle_command,
    compute_auto_max_clips,
    download_clip_section,
    extract_media_metadata,
    extract_youtube_video_id,
    ingest_audio,
    is_remote_url,
    is_youtube_url,
    parse_json3_subtitles,
    parse_transcript_snippets,
    parse_vtt_subtitles,
    probe_audio_duration,
    select_viral_clips,
    stitch_chunk_transcripts,
    transcribe_audio,
)
from app.pipeline.transcribe import _build_local_fallback_transcript


def _create_synthetic_av(output_path: Path, duration: float = 18.0, *, with_audio: bool = True) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=320x240:rate=25:duration={duration}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}"])
    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-ar", "44100", "-ac", "1"])
    cmd.append(str(output_path))
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def _create_synthetic_mp3(output_path: Path, duration: float = 12.0) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=520:duration={duration}",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def test_is_remote_url_handles_urls_and_windows_paths() -> None:
    assert is_remote_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") is True
    assert is_remote_url("http://twitch.tv/videos/123456") is True
    assert is_remote_url(r"C:\Users\amoiz\Desktop\opus\clip.mp4") is False
    assert is_remote_url("/tmp/local_video.mp4") is False


def test_extract_media_metadata_handles_youtube_and_twitch_fields() -> None:
    yt_meta = extract_media_metadata(
        {
            "title": "INSANE 1v5 ACE!!",
            "uploader": "TenZ",
            "channel": "TenZ",
            "categories": ["Gaming", "Valorant"],
            "tags": ["valorant", "clutch"],
            "duration": 245.5,
        }
    )
    assert yt_meta["title"] == "INSANE 1v5 ACE!!"
    assert yt_meta["creator"] == "TenZ"
    assert yt_meta["game"] == "Valorant"
    assert yt_meta["duration"] == 245.5
    assert yt_meta["tags"] == ["valorant", "clutch"]

    twitch_meta = extract_media_metadata(
        {
            "fulltitle": "ALGS Finals Endgame",
            "channel": "ImperialHal",
            "game": "Apex Legends",
            "categories": ["Gaming"],
            "duration": 612,
        }
    )
    assert twitch_meta["creator"] == "ImperialHal"
    assert twitch_meta["game"] == "Apex Legends"


def test_build_ytdlp_commands_include_required_flags(tmp_path: Path) -> None:
    ingest_cmd = build_ytdlp_audio_ingest_command(
        "https://www.youtube.com/watch?v=abc123",
        tmp_path,
    )
    assert "-x" in ingest_cmd
    assert "--audio-format" in ingest_cmd
    assert "mp3" in ingest_cmd
    assert "--write-info-json" in ingest_cmd
    assert "--dump-single-json" in ingest_cmd
    assert "--no-simulate" in ingest_cmd

    section_path = tmp_path / "clip_01.mp4"
    section_cmd = build_ytdlp_section_command(
        "https://www.youtube.com/watch?v=abc123",
        12.5,
        48.75,
        section_path,
    )
    assert "--download-sections" in section_cmd
    assert "*12.50-48.75" in section_cmd
    assert "--force-keyframes-at-cuts" in section_cmd
    assert "--merge-output-format" in section_cmd
    assert "mp4" in section_cmd
    assert str(section_path) in section_cmd


def test_ingest_audio_remote_with_mocked_ytdlp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    work_dir = tmp_path / "ingest_work"
    captured_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "ingest_audio.mp3").write_bytes(b"ID3_FAKE_MP3")
        info = {
            "title": "Ranked Radiant Clutch",
            "uploader": "Shroud",
            "categories": ["Gaming", "Counter-Strike 2"],
            "tags": ["cs2", "clutch"],
            "duration": 312.4,
        }
        (work_dir / "ingest_audio.info.json").write_text(json.dumps(info), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(info), stderr="")

    monkeypatch.setattr("app.pipeline.ingest.subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.pipeline.ingest._try_ingest_youtube_transcript_api",
        lambda *args, **kwargs: (None, "mocked transcript api disabled"),
    )

    result = ingest_audio("https://www.youtube.com/watch?v=xyz789", work_dir)
    assert result.is_remote is True
    assert result.audio_path == work_dir / "ingest_audio.mp3"
    assert result.duration == pytest.approx(312.4)
    assert result.title == "Ranked Radiant Clutch"
    assert result.creator == "Shroud"
    assert result.game == "Counter-Strike 2"
    assert result.metadata["creator"] == "Shroud"
    assert result.metadata["game"] == "Counter-Strike 2"
    assert result.subtitle_fallback_reason is not None
    assert "--write-info-json" in captured_cmds[0]


def test_ingest_audio_and_slice_local_video_with_real_ffmpeg(tmp_path: Path) -> None:
    video_path = _create_synthetic_av(tmp_path / "match.mp4", duration=18.0, with_audio=True)
    sidecar = tmp_path / "match.info.json"
    sidecar.write_text(
        json.dumps({"uploader": "LocalStreamer", "game": "Rocket League"}),
        encoding="utf-8",
    )

    ingest_res = ingest_audio(str(video_path), tmp_path / "work")
    assert ingest_res.is_remote is False
    assert ingest_res.audio_path.is_file()
    assert 17.5 <= ingest_res.duration <= 18.5
    assert ingest_res.creator == "LocalStreamer"
    assert ingest_res.game == "Rocket League"

    clip_out = tmp_path / "clips" / "slice.mp4"
    sliced = download_clip_section(str(video_path), 2.0, 17.0, clip_out)
    assert sliced == clip_out
    assert clip_out.is_file()
    clip_dur = probe_audio_duration(clip_out)
    assert 14.7 <= clip_dur <= 15.3


def test_ingest_local_error_cases(tmp_path: Path) -> None:
    with pytest.raises(AudioIngestError, match="not found"):
        ingest_audio(str(tmp_path / "missing.mp4"), tmp_path / "work")

    silent_video = _create_synthetic_av(tmp_path / "silent.mp4", duration=2.0, with_audio=False)
    with pytest.raises(AudioIngestError, match="no audio stream"):
        ingest_audio(str(silent_video), tmp_path / "work2")


def test_download_clip_section_remote_mock_and_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(ClipDownloadError, match="Invalid clip section range"):
        download_clip_section("https://example.com/v", 10.0, 10.0, tmp_path / "bad.mp4")

    captured: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured.append(cmd)
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"fake-mp4-data")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("app.pipeline.ingest.subprocess.run", fake_run)
    out = download_clip_section("https://www.youtube.com/watch?v=abc", 15.0, 45.5, tmp_path / "out.mp4")
    assert out.is_file()
    assert "--download-sections" in captured[0]
    assert "*15.00-45.50" in captured[0]
    assert "--force-keyframes-at-cuts" in captured[0]


def test_stitch_chunk_transcripts_shifts_segments_and_words() -> None:
    chunk0 = {
        "language": "en",
        "duration": 5.0,
        "text": "First chunk here.",
        "words": [
            {"word": "First", "start": 0.2, "end": 0.6},
            {"word": "chunk", "start": 0.7, "end": 1.1},
            {"word": "here.", "start": 1.2, "end": 1.8},
        ],
        "segments": [{"id": 0, "start": 0.2, "end": 1.8, "text": "First chunk here."}],
    }
    chunk1 = {
        "language": "en",
        "duration": 5.0,
        "text": "Second chunk payoff!",
        "words": [
            {"word": "Second", "start": 0.1, "end": 0.5},
            {"word": "chunk", "start": 0.6, "end": 1.0},
            {"word": "payoff!", "start": 1.1, "end": 1.9},
        ],
        "segments": [{"id": 0, "start": 0.1, "end": 1.9, "text": "Second chunk payoff!"}],
    }
    chunk2 = {
        "language": "en",
        "duration": 2.0,
        "text": "GG.",
        "words": [{"word": "GG.", "start": 0.4, "end": 0.9}],
        "segments": [{"id": 0, "start": 0.4, "end": 0.9, "text": "GG."}],
    }

    stitched = stitch_chunk_transcripts([(0.0, chunk0), (600.0, chunk1), (1200.0, chunk2)], total_duration=1202.0)
    assert stitched.language == "en"
    assert stitched.duration == pytest.approx(1202.0)
    assert [seg.id for seg in stitched.segments] == [0, 1, 2]
    assert stitched.segments[1].start == pytest.approx(600.1)
    assert stitched.segments[1].end == pytest.approx(601.9)
    assert stitched.segments[2].start == pytest.approx(1200.4)
    assert [w.word for w in stitched.segments[1].words] == ["Second", "chunk", "payoff!"]
    assert stitched.words[3].start == pytest.approx(600.1)
    assert stitched.words[-1].start == pytest.approx(1200.4)
    assert stitched.words[-1].end == pytest.approx(1200.9)
    assert stitched.text == "First chunk here. Second chunk payoff! GG."


def test_transcribe_audio_chunked_groq_mock_and_fallback(tmp_path: Path) -> None:
    audio_path = _create_synthetic_mp3(tmp_path / "speech.mp3", duration=12.0)

    seen_requests: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((str(request.url), request.headers.get("Authorization", ""), request.read()))
        idx = len(seen_requests) - 1
        return httpx.Response(
            200,
            json={
                "language": "en",
                "duration": 5.0,
                "text": f"Chunk {idx} spoken.",
                "words": [
                    {"word": "Chunk", "start": 0.2, "end": 0.6},
                    {"word": str(idx), "start": 0.7, "end": 1.0},
                    {"word": "spoken.", "start": 1.1, "end": 1.6},
                ],
                "segments": [{"id": 0, "start": 0.2, "end": 1.6, "text": f"Chunk {idx} spoken."}],
            },
        )

    settings = Settings(
        GROQ_API_KEY="gsk_unit_test",
        GROQ_CHUNK_SECONDS=5.0,
        GROQ_MAX_FILE_BYTES=20 * 1024 * 1024,
        DRY_RUN=True,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = transcribe_audio(audio_path, settings, client=client)

    assert len(seen_requests) == 3
    url, auth_header, body_bytes = seen_requests[0]
    assert url == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert auth_header == "Bearer gsk_unit_test"
    body_text = body_bytes.decode("utf-8", errors="replace")
    assert 'name="response_format"' in body_text and "verbose_json" in body_text
    assert 'name="timestamp_granularities[]"' in body_text
    assert "word" in body_text and "segment" in body_text

    assert result.segments[0].start == pytest.approx(0.2)
    assert result.segments[1].start == pytest.approx(5.2)
    assert result.segments[2].start == pytest.approx(10.2)
    assert result.words[-1].start == pytest.approx(11.1)

    # Size threshold trigger (> GROQ_MAX_FILE_BYTES)
    seen_requests.clear()
    size_settings = Settings(
        GROQ_API_KEY="gsk_unit_test",
        GROQ_CHUNK_SECONDS=600.0,
        GROQ_MAX_FILE_BYTES=max(1024, audio_path.stat().st_size // 3),
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        sized_result = transcribe_audio(audio_path, size_settings, client=client)
    assert len(seen_requests) >= 2
    assert len(sized_result.segments) >= 2

    # Missing key with DRY_RUN=False raises explicit error
    with pytest.raises(AudioTranscriptionError, match="GROQ_API_KEY"):
        transcribe_audio(audio_path, Settings(GROQ_API_KEY="", DRY_RUN=False))

    # Missing key with DRY_RUN=True uses natural-paced fallback and emits warning
    tx_warnings: list[str] = []
    fallback = transcribe_audio(audio_path, Settings(GROQ_API_KEY="", DRY_RUN=True), warnings_out=tx_warnings)
    assert 11.5 <= fallback.duration <= 12.5
    assert fallback.is_fallback is True
    assert fallback.warning and "GROQ_API_KEY" in fallback.warning
    assert len(tx_warnings) == 1
    assert len(fallback.segments) >= 2
    assert len(fallback.words) >= 10
    assert fallback.words[0].start >= 0.0
    assert fallback.words[-1].end <= fallback.duration + 0.01

    # Multi-hour fallback transcript must keep natural word cadence (never stretch 1 word to minutes)
    long_fallback = _build_local_fallback_transcript(3600.0)
    assert len(long_fallback.words) > 1000
    assert max((w.end - w.start) for w in long_fallback.words) < 2.0


def test_select_viral_clips_gemini_validation_and_heuristic_fallback() -> None:
    transcript = TranscriptResult(
        language="en",
        duration=240.0,
        text="Wait look at this clutch play!",
        segments=[
            TranscriptSegment(id=0, start=0.0, end=20.0, text="Opening loot phase and rotation."),
            TranscriptSegment(id=1, start=20.0, end=42.0, text="Wait no way! They pushed the choke point!"),
            TranscriptSegment(id=2, start=42.0, end=65.0, text="Insane 1v4 clutch win right at the buzzer!!"),
            TranscriptSegment(id=3, start=65.0, end=95.0, text="How did we survive that endgame zone?!"),
            TranscriptSegment(id=4, start=95.0, end=140.0, text="Clean double elimination into victory."),
            TranscriptSegment(id=5, start=140.0, end=195.0, text="Bro chat look at the replay reaction!"),
            TranscriptSegment(id=6, start=195.0, end=240.0, text="Post match breakdown and celebration."),
        ],
        words=[
            TranscriptWord(word="Wait", start=20.0, end=20.4),
            TranscriptWord(word="clutch", start=42.0, end=42.6),
        ],
    )
    metadata = {
        "title": "Ranked Endgame",
        "uploader": "AcePlayer",
        "categories": ["Gaming", "Fortnite"],
        "tags": ["fortnite", "clutch", "Shorts"],
    }

    gemini_payload = {
        "creator": "AcePlayer",
        "game": "Fortnite",
        "clips": [
            {
                "title": "Too Short Clip",
                "hook": "Too short",
                "start": 5.0,
                "end": 25.0,
                "viral_score": 99.0,
                "reason": "Under 35s default must be dropped",
                "tags": ["short"],
            },
            {
                "title": "Insane 1v4 Clutch",
                "hook": "Wait no way!",
                "start": 20.0,
                "end": 65.0,
                "viral_score": 95.5,
                "reason": "Strong hook, rising tension, clean victory payoff",
                "tags": ["fortnite", "Fortnite", "clutch", "Clutch "],
            },
            {
                "title": "Overlapping Duplicate",
                "hook": "Insane 1v4",
                "start": 22.0,
                "end": 64.0,
                "viral_score": 88.0,
                "reason": "Duplicates clip above",
                "tags": ["dup"],
            },
            {
                "title": "Long Endgame Arc",
                "hook": "How did we survive?",
                "start": 65.0,
                "end": 230.0,
                "viral_score": 91.0,
                "reason": "Snaps inside 0..240 and caps <=120s",
                "tags": [],
            },
        ],
    }

    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == "gem_test_key"
        captured_payloads.append(json.loads(request.read().decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": json.dumps(gemini_payload)}]}},
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        LLM_PRIMARY_PROVIDER="gemini",
        GEMINI_API_KEY="gem_test_key",
        GROQ_API_KEY="",
        DRY_RUN=True,
    )
    assert settings.MIN_CLIP_SECONDS == 35.0
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        clips = select_viral_clips(transcript, metadata, settings, max_clips=3, client=client)

    assert len(captured_payloads) == 1
    assert captured_payloads[0]["generationConfig"]["responseMimeType"] == "application/json"
    prompt_text = captured_payloads[0]["contents"][0]["parts"][0]["text"]
    assert "35.0 and 120.0 seconds" in prompt_text
    assert len(clips) == 2  # 20s short dropped, overlapping duplicate dropped
    assert clips[0].clip_id == "clip_01"
    assert clips[0].title == "Insane 1v4 Clutch"
    assert clips[0].start == 20.0 and clips[0].end == 65.0 and clips[0].duration == 45.0
    assert clips[0].creator == "AcePlayer"
    assert clips[0].game == "Fortnite"
    assert clips[0].tags == ["fortnite", "clutch"]
    assert clips[1].clip_id == "clip_02"
    assert clips[1].start == 65.0
    assert clips[1].end <= 185.0  # capped to <= 120s
    assert 35.0 <= clips[1].duration <= 120.0

    # Missing both LLM keys with DRY_RUN=False raises
    with pytest.raises(ClipSelectionError, match="API_KEY"):
        select_viral_clips(
            transcript,
            metadata,
            Settings(_env_file=None, GEMINI_API_KEY="", GROQ_API_KEY="", DRY_RUN=False),
        )

    # Missing LLM keys with DRY_RUN=True falls back with warning and produces 35-120s clips
    sel_warnings: list[str] = []
    heuristic = select_viral_clips(
        transcript,
        metadata,
        Settings(_env_file=None, GEMINI_API_KEY="", GROQ_API_KEY="", DRY_RUN=True),
        max_clips=2,
        warnings_out=sel_warnings,
    )
    assert len(heuristic) == 2
    assert len(sel_warnings) == 1 and "API_KEY" in sel_warnings[0]
    for clip in heuristic:
        assert 35.0 <= clip.duration <= 120.0
        assert 0.0 <= clip.start < clip.end <= transcript.duration
        assert clip.creator == "AcePlayer"
        assert clip.game == "Fortnite"
        assert clip.tags == ["Fortnite", "AcePlayer", "clutch", "Shorts"]

    # Gemini API HTTP failure in DRY_RUN=True falls back to heuristic and surfaces warning
    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "upstream overloaded"})

    fail_warnings: list[str] = []
    recorded_sleeps: list[float] = []
    with httpx.Client(transport=httpx.MockTransport(fail_handler)) as client:
        failed_fallback = select_viral_clips(
            transcript,
            metadata,
            Settings(
                _env_file=None,
                LLM_PRIMARY_PROVIDER="gemini",
                GEMINI_API_KEY="gem_test_key",
                GROQ_API_KEY="",
                DRY_RUN=True,
            ),
            max_clips=2,
            client=client,
            warnings_out=fail_warnings,
            sleep_fn=recorded_sleeps.append,
        )
    assert len(failed_fallback) >= 1
    assert len(fail_warnings) == 1 and "failed" in fail_warnings[0].lower()
    # 2 Gemini models (gemini-3.5-flash-lite, gemini-3.8-flash) x 4 retries each = 8 backoff sleeps
    assert len(recorded_sleeps) == 8

    # Short video (< min_duration 35s) yields empty list cleanly
    short_tx = transcript.model_copy(update={"duration": 25.0, "segments": []})
    short_settings = Settings(_env_file=None, GEMINI_API_KEY="", GROQ_API_KEY="", DRY_RUN=True)
    assert select_viral_clips(short_tx, metadata, short_settings) == []


def test_long_vod_window_chunking_and_auto_scaling() -> None:
    assert compute_auto_max_clips(120.0) == 1
    assert compute_auto_max_clips(3600.0) >= 6
    assert compute_auto_max_clips(36000.0) > 25  # 10h VOD exceeds old 12-clip cap
    assert compute_auto_max_clips(86400.0) == 100

    # Build a 3-hour (10800s) transcript across 180 segments (60s each).
    segments = [
        TranscriptSegment(id=i, start=i * 60.0, end=(i + 1) * 60.0, text=f"Segment {i} crazy hype reaction!")
        for i in range(180)
    ]
    long_tx = TranscriptResult(language="en", duration=10800.0, text="Long VOD", segments=segments)
    metadata = {"title": "10h Stream", "uploader": "Speed", "game": "GTA 6"}

    seen_prompts: list[str] = []

    def window_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        prompt = body["contents"][0]["parts"][0]["text"]
        seen_prompts.append(prompt)
        idx = len(seen_prompts) - 1
        # Emit overlapping boundary candidate near 1440s across windows 0 and 1 to test global dedup.
        if idx == 0:
            clips = [
                {
                    "title": "Boundary Duplicate Clip",
                    "hook": "Look at that!",
                    "start": 1400.0,
                    "end": 1455.0,
                    "viral_score": 89.0,
                    "reason": "Crosses window 0/1 overlap",
                    "tags": ["gta"],
                },
                {
                    "title": "Opening Chaos",
                    "hook": "No way!",
                    "start": 120.0,
                    "end": 190.0,
                    "viral_score": 94.0,
                    "reason": "High energy intro",
                    "tags": ["gta"],
                },
            ]
        elif idx == 1:
            clips = [
                {
                    "title": "Boundary Higher Score",
                    "hook": "Look at that!",
                    "start": 1402.0,
                    "end": 1458.0,
                    "viral_score": 96.0,
                    "reason": "Higher score duplicate in overlap",
                    "tags": ["gta"],
                }
            ]
        else:
            start_s = idx * 1320.0 + 180.0
            clips = [
                {
                    "title": f"Stream Peak {idx}",
                    "hook": "Clip it!",
                    "start": start_s,
                    "end": start_s + 52.0,
                    "viral_score": 85.0 + idx,
                    "reason": "Peak reaction",
                    "tags": ["gta"],
                }
            ]
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps({"clips": clips})}]}}]},
        )

    settings = Settings(
        _env_file=None,
        LLM_PRIMARY_PROVIDER="gemini",
        GEMINI_API_KEY="gem_long_key",
        GROQ_API_KEY="",
        DRY_RUN=True,
    )
    window_sleeps: list[float] = []
    with httpx.Client(transport=httpx.MockTransport(window_handler)) as client:
        selected = select_viral_clips(
            long_tx,
            metadata,
            settings,
            max_clips=None,
            client=client,
            sleep_fn=window_sleeps.append,
        )

    # 10800s with 1500s windows / 1320s step -> 9 overlapping windows -> 8 inter-window pacing sleeps of 1.5s
    assert len(seen_prompts) >= 8
    assert window_sleeps == [1.5] * (len(seen_prompts) - 1)
    # Auto mode scales well above 12 for a 3-hour stream (17 target), all within 35-120s
    assert len(selected) >= 8
    for clip in selected:
        assert 35.0 <= clip.duration <= 120.0
    # Overlap duplicate around 1400-1458s deduplicated to single winner (96.0)
    boundary_hits = [c for c in selected if 1390.0 <= c.start <= 1410.0]
    assert len(boundary_hits) == 1
    assert boundary_hits[0].viral_score == 96.0


def test_parse_youtube_json3_and_vtt_subtitles(tmp_path: Path) -> None:
    json3_path = tmp_path / "speed.en.json3"
    json3_payload = {
        "wireMagic": "pb3",
        "events": [
            {"tStartMs": 0, "dDurationMs": 5000, "id": 1},  # Window init with no segs
            {
                "tStartMs": 1200,
                "dDurationMs": 5000,
                "segs": [
                    {"utf8": "Wait"},
                    {"utf8": " bro", "tOffsetMs": 320},
                    {"utf8": " what", "tOffsetMs": 680},
                    {"utf8": " happened!", "tOffsetMs": 1050},
                ],
            },
            {"tStartMs": 2800, "dDurationMs": 200, "segs": [{"utf8": "\n"}]},
            {
                "tStartMs": 3000,
                "dDurationMs": 3500,
                "segs": [
                    {"utf8": "No"},
                    {"utf8": " way", "tOffsetMs": 250},
                    {"utf8": " chat!", "tOffsetMs": 550},
                ],
            },
        ],
    }
    json3_path.write_text(json.dumps(json3_payload), encoding="utf-8")

    parsed_json3 = parse_json3_subtitles(json3_path, language="en", total_duration=3600.0)
    assert parsed_json3.is_fallback is False
    assert parsed_json3.duration == pytest.approx(3600.0)
    assert len(parsed_json3.segments) == 2  # Split cleanly at sentence punctuation ('!')
    assert parsed_json3.segments[0].text == "Wait bro what happened!"
    assert parsed_json3.segments[1].text == "No way chat!"
    assert "Wait bro what happened! No way chat!" in parsed_json3.text
    assert [w.word for w in parsed_json3.words] == ["Wait", "bro", "what", "happened!", "No", "way", "chat!"]
    assert parsed_json3.words[0].start == pytest.approx(1.2)
    assert parsed_json3.words[1].start == pytest.approx(1.52)
    assert parsed_json3.words[4].start == pytest.approx(3.0)
    # Clamped monotonically so rolling dDurationMs never causes backward overlap
    for prev_w, next_w in zip(parsed_json3.words, parsed_json3.words[1:]):
        assert prev_w.end <= next_w.start + 1e-6

    vtt_path = tmp_path / "fallback.en.vtt"
    vtt_path.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.000\n"
        "Look<00:00:01.400><c> at</c><00:00:01.800><c> this</c>\n\n"
        "00:00:03.500 --> 00:00:06.500\n"
        "Look at this\n"
        "clutch<00:00:04.100><c> play!</c>\n",
        encoding="utf-8",
    )
    parsed_vtt = parse_vtt_subtitles(vtt_path, language="en")
    assert len(parsed_vtt.segments) == 1
    assert [w.word for w in parsed_vtt.words] == ["Look", "at", "this", "clutch", "play!"]
    assert parsed_vtt.words[0].start == pytest.approx(1.0)
    assert parsed_vtt.words[3].start >= 3.5


def test_youtube_subtitle_ingest_skips_full_vod_audio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert is_youtube_url("https://www.youtube.com/live/izXcd-bU72k?si=test") is True
    assert is_youtube_url("https://youtu.be/Ra6sNe8s2Hc") is True
    assert is_youtube_url("https://twitch.tv/videos/123456") is False

    sub_cmd = build_ytdlp_subtitle_command("https://www.youtube.com/watch?v=abc", tmp_path)
    for flag in (
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        "en,-live_chat",
        "--ignore-errors",
        "--sleep-subtitles",
        "1",
        "--sub-format",
        "--skip-download",
    ):
        assert flag in sub_cmd
    assert "en.*" not in sub_cmd

    work_dir = tmp_path / "yt_sub_work"
    captured_cmds: list[list[str]] = []
    captured_timeouts: list[float | None] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        captured_timeouts.append(kwargs.get("timeout"))
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "ingest_subtitles.en.json3").write_text(
            json.dumps(
                {
                    "events": [
                        {
                            "tStartMs": 600000,
                            "dDurationMs": 4500,
                            "segs": [
                                {"utf8": "Chat"},
                                {"utf8": " watch", "tOffsetMs": 300},
                                {"utf8": " this!", "tOffsetMs": 600},
                            ],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        info = {
            "title": "6 Hour GTA 6 Stream",
            "uploader": "IShowSpeed",
            "categories": ["Gaming"],
            "duration": 21600.0,
        }
        (work_dir / "ingest_subtitles.info.json").write_text(json.dumps(info), encoding="utf-8")
        # Return exit code 1 (non-fatal warning) to verify disk subtitles are still parsed!
        return subprocess.CompletedProcess(cmd, 1, stdout=json.dumps(info), stderr="WARNING: non-fatal sub warning")

    monkeypatch.setattr("app.pipeline.ingest.subprocess.run", fake_run)

    res = ingest_audio("https://www.youtube.com/live/izXcd-bU72k", work_dir)
    # Only Pass 1 subtitle command ran — audio download (-x) was completely skipped!
    assert len(captured_cmds) == 1
    assert captured_timeouts[0] == 60.0
    assert "--skip-download" in captured_cmds[0]
    assert "-x" not in captured_cmds[0]
    assert res.audio_path is None
    assert res.transcript_source == "youtube_subtitles"
    assert res.subtitle_path == work_dir / "ingest_subtitles.en.json3"
    assert res.duration == pytest.approx(21600.0)
    assert res.creator == "IShowSpeed"
    assert res.game == "GTA 6"
    assert res.transcript is not None
    assert [w.word for w in res.transcript.words] == ["Chat", "watch", "this!"]


def test_youtube_transcript_api_backup_and_fallback_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert extract_youtube_video_id("https://www.youtube.com/live/izXcd-bU72k?si=test") == "izXcd-bU72k"
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=Ra6sNe8s2Hc") == "Ra6sNe8s2Hc"
    assert extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/shorts/abcDEF12345") == "abcDEF12345"

    # 1. yt-dlp fails to write subtitles -> youtube-transcript-api succeeds and skips full audio download.
    work_dir_api = tmp_path / "api_backup"

    def fake_ytdlp_fail_sub(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--write-subs" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="HTTP Error 429")
        info = {
            "title": "EXPLORING VICE CITY - GTA 6 STREAM",
            "uploader": "IShowSpeed",
            "categories": ["Gaming"],
            "duration": 20700.0,
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(info), stderr="")

    class _FakeSnippet:
        def __init__(self, text: str, start: float, duration: float) -> None:
            self.text = text
            self.start = start
            self.duration = duration

    class _FakeYouTubeTranscriptApiOk:
        def fetch(self, video_id: str, languages: Any = ("en",)) -> list[_FakeSnippet]:
            assert video_id == "izXcd-bU72k"
            assert list(languages) == ["en"]
            return [
                _FakeSnippet("Wait look at that", 10.0, 2.0),
                _FakeSnippet("insane GTA reaction!", 12.0, 2.5),
            ]

    monkeypatch.setattr("app.pipeline.ingest.subprocess.run", fake_ytdlp_fail_sub)
    monkeypatch.setattr("youtube_transcript_api.YouTubeTranscriptApi", _FakeYouTubeTranscriptApiOk)

    res_api = ingest_audio("https://www.youtube.com/live/izXcd-bU72k", work_dir_api)
    assert res_api.transcript_source == "youtube_subtitles"
    assert res_api.audio_path is None
    assert res_api.game == "GTA 6"
    assert res_api.creator == "IShowSpeed"
    assert res_api.transcript is not None
    assert "insane GTA reaction!" in res_api.transcript.text

    # 2. Both yt-dlp subtitles AND youtube-transcript-api fail -> falls back to audio + records reason.
    work_dir_fb = tmp_path / "both_fail"

    def fake_ytdlp_sub_fail_then_audio(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--write-subs" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="subtitles unavailable (429)")
        work_dir_fb.mkdir(parents=True, exist_ok=True)
        (work_dir_fb / "ingest_audio.mp3").write_bytes(b"ID3_AUDIO")
        info = {"title": "Valorant Highlights", "uploader": "TenZ", "categories": ["Gaming"], "duration": 90.0}
        (work_dir_fb / "ingest_audio.info.json").write_text(json.dumps(info), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(info), stderr="")

    class _FakeYouTubeTranscriptApiFail:
        def fetch(self, video_id: str, languages: Any = ("en",)) -> Any:
            raise RuntimeError("TranscriptsDisabled")

    monkeypatch.setattr("app.pipeline.ingest.subprocess.run", fake_ytdlp_sub_fail_then_audio)
    monkeypatch.setattr("youtube_transcript_api.YouTubeTranscriptApi", _FakeYouTubeTranscriptApiFail)

    res_fb = ingest_audio("https://www.youtube.com/watch?v=NoSubs12345", work_dir_fb)
    assert res_fb.transcript_source == "audio"
    assert res_fb.audio_path == work_dir_fb / "ingest_audio.mp3"
    assert res_fb.game == "Valorant"
    assert res_fb.subtitle_fallback_reason is not None
    assert "yt-dlp" in res_fb.subtitle_fallback_reason
    assert "youtube-transcript-api" in res_fb.subtitle_fallback_reason


def test_extract_game_title_from_title_and_tags() -> None:
    gta6 = extract_media_metadata(
        {"title": "🔴EXPLORING VICE CITY - GTA 6 STREAM (EASTER EGGS)", "categories": ["Gaming"]}
    )
    assert gta6["game"] == "GTA 6"

    val = extract_media_metadata({"title": "Radiant Clutch Highlights", "categories": ["Gaming"], "tags": ["valorant"]})
    assert val["game"] == "Valorant"

    mc = extract_media_metadata({"title": "100 Days Hardcore Minecraft", "categories": ["Gaming"]})
    assert mc["game"] == "Minecraft"

    explicit = extract_media_metadata(
        {"title": "GTA 6 Waiting Room", "game": "Elden Ring", "categories": ["Gaming"]}
    )
    assert explicit["game"] == "Elden Ring"

    snippets_tx = parse_transcript_snippets(
        [{"text": "Hello chat", "start": 0.0, "duration": 1.5}, {"text": "lets go!", "start": 1.5, "duration": 1.5}]
    )
    assert snippets_tx.text == "Hello chat lets go!"


def test_groq_429_retry_after_and_model_switch_and_pass2_align(tmp_path: Path) -> None:
    audio_path = _create_synthetic_mp3(tmp_path / "short.mp3", duration=5.0)
    clip_mp4 = _create_synthetic_av(tmp_path / "clip.mp4", duration=4.0, with_audio=True)

    seen_models: list[str] = []
    slept: list[float] = []

    def rate_limit_then_ok_handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8", errors="replace")
        model = "whisper-large-v3-turbo" if "whisper-large-v3-turbo" in body else "whisper-large-v3"
        seen_models.append(model)
        if len(seen_models) == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "language": "en",
                "duration": 4.0,
                "text": "Aligned words!",
                "words": [
                    {"word": "Aligned", "start": 0.2, "end": 0.8},
                    {"word": "words!", "start": 0.9, "end": 1.5},
                ],
                "segments": [{"id": 0, "start": 0.2, "end": 1.5, "text": "Aligned words!"}],
            },
        )

    settings = Settings(GROQ_API_KEY="gsk_test_429", GROQ_WHISPER_MODEL="whisper-large-v3-turbo")
    warnings_list: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(rate_limit_then_ok_handler)) as client:
        tx = transcribe_audio(
            audio_path,
            settings,
            client=client,
            sleep_fn=slept.append,
            warnings_out=warnings_list,
        )

    assert seen_models == ["whisper-large-v3-turbo", "whisper-large-v3"]
    assert slept == [1.5]
    assert len(warnings_list) == 1 and "429" in warnings_list[0]
    assert [w.word for w in tx.words] == ["Aligned", "words!"]

    # Pass 2 success on short clip
    seen_models.clear()
    yt_fallback_words = [TranscriptWord(word="YT", start=600.2, end=600.8)]
    with httpx.Client(transport=httpx.MockTransport(rate_limit_then_ok_handler)) as client:
        words_ok, s_ok, e_ok, src_ok = align_clip_with_groq(
            clip_mp4,
            tmp_path / "align_ok",
            settings,
            fallback_words=yt_fallback_words,
            clip_start=600.0,
            clip_end=604.0,
            client=client,
            sleep_fn=slept.append,
        )
    assert src_ok == "groq_whisper"
    assert s_ok == 0.0 and e_ok == pytest.approx(4.0)
    assert [w.word for w in words_ok] == ["Aligned", "words!"]

    # Pass 2 persistent 429 falls back cleanly to shifted YouTube captions (never crashes)
    def always_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "0.2"}, json={"error": "still limited"})

    align_warnings: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(always_429)) as client:
        words_fb, s_fb, e_fb, src_fb = align_clip_with_groq(
            clip_mp4,
            tmp_path / "align_fb",
            settings,
            fallback_words=yt_fallback_words,
            clip_start=600.0,
            clip_end=604.0,
            client=client,
            sleep_fn=slept.append,
            warnings_out=align_warnings,
        )
    assert src_fb == "youtube_subtitles"
    assert s_fb == 600.0 and e_fb == 604.0
    assert words_fb == yt_fallback_words
    assert any("falling back to shifted YouTube captions" in w for w in align_warnings)


def test_gemini_503_429_retries_and_fallback_models(tmp_path: Path) -> None:
    default_settings = Settings(_env_file=None)
    assert default_settings.LLM_PRIMARY_PROVIDER == "groq"
    assert default_settings.GROQ_MODEL == "openai/gpt-oss-120b"
    assert default_settings.GROQ_FALLBACK_MODELS == [
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]
    assert default_settings.GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert default_settings.GEMINI_FALLBACK_MODELS == ["gemini-3.8-flash"]
    assert default_settings.GEMINI_MAX_RETRIES == 4
    assert default_settings.GEMINI_RETRY_DELAYS == (2.0, 5.0, 12.0, 25.0)
    csv_groq_models = "openai/gpt-oss-20b, qwen/qwen3.8-27b"
    csv_settings = Settings(
        _env_file=None,
        GEMINI_FALLBACK_MODELS="gemini-3.5-flash-lite, gemini-3.8-flash",  # type: ignore[arg-type]
        GROQ_FALLBACK_MODELS=csv_groq_models,  # type: ignore[arg-type]
    )
    assert csv_settings.GEMINI_FALLBACK_MODELS == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    assert csv_settings.GROQ_FALLBACK_MODELS == [
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]
    env_file = tmp_path / ".env.csv_test"
    env_file.write_text(
        "GROQ_FALLBACK_MODELS=openai/gpt-oss-20b,qwen/qwen3.8-27b\n"
        'GEMINI_FALLBACK_MODELS=["gemini-3.8-flash", "gemini-3.5-flash-lite"]\n',
        encoding="utf-8",
    )
    env_settings = Settings(_env_file=env_file)
    assert env_settings.GROQ_FALLBACK_MODELS == [
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]
    assert env_settings.GEMINI_FALLBACK_MODELS == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

    transcript = TranscriptResult(
        language="en",
        duration=120.0,
        text="Wait bro look at that crazy GTA 6 clip!",
        segments=[
            TranscriptSegment(id=0, start=0.0, end=55.0, text="Wait bro look at that crazy GTA 6 clip!"),
            TranscriptSegment(id=1, start=55.0, end=120.0, text="No way that actually worked!"),
        ],
    )
    metadata = {"title": "GTA 6 Stream", "uploader": "IShowSpeed", "game": "GTA 6"}

    called_models: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        model = path.split("/models/")[1].split(":")[0]
        called_models.append(model)
        # Primary gemini-3.5-flash-lite returns 503 across initial + 4 retries (5 calls).
        if model == "gemini-3.5-flash-lite":
            return httpx.Response(503, json={"error": "Model experiencing high demand"})
        # Fallback gemini-3.8-flash hits transient 429 once, then succeeds on retry!
        if model == "gemini-3.8-flash" and called_models.count("gemini-3.8-flash") == 1:
            return httpx.Response(429, headers={"Retry-After": "4.0"}, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "creator": "IShowSpeed",
                                            "game": "GTA 6",
                                            "clips": [
                                                {
                                                    "title": "Crazy GTA 6 Reaction",
                                                    "hook": "Wait bro look!",
                                                    "start": 0.0,
                                                    "end": 55.0,
                                                    "viral_score": 94.0,
                                                    "reason": "High energy reaction and payoff",
                                                    "tags": ["gta6"],
                                                }
                                            ],
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        LLM_PRIMARY_PROVIDER="gemini",
        GEMINI_API_KEY="gem_retry_test",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_FALLBACK_MODELS=["gemini-3.8-flash"],
        GROQ_API_KEY="",
        DRY_RUN=False,
    )
    warnings_out: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        clips = select_viral_clips(
            transcript,
            metadata,
            settings,
            max_clips=2,
            client=client,
            warnings_out=warnings_out,
            sleep_fn=sleeps.append,
        )

    assert len(clips) == 1
    assert clips[0].title == "Crazy GTA 6 Reaction"
    assert called_models == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.8-flash",
    ]
    # 4 backoff+jitter sleeps (~2s, ~5s, ~12s, ~25s) + 1 Retry-After (>=4.0s) sleep
    assert len(sleeps) == 5
    assert 1.7 <= sleeps[0] <= 2.3
    assert 4.25 <= sleeps[1] <= 5.75
    assert 10.2 <= sleeps[2] <= 13.8
    assert 21.25 <= sleeps[3] <= 28.75
    assert sleeps[4] >= 4.0
    assert len(warnings_out) == 1 and "gemini-3.8-flash" in warnings_out[0]


def test_gemini_all_models_unavailable_falls_back_to_groq_llm() -> None:
    # 2000s long stream (> 1800s threshold) -> 2 overlapping windows, ensuring pacing + no dropped window.
    segments = [
        TranscriptSegment(id=0, start=0.0, end=55.0, text="Opening clutch moment in window one!"),
        TranscriptSegment(id=1, start=1400.0, end=1460.0, text="Huge comeback finale in window two!"),
    ]
    transcript = TranscriptResult(
        language="en",
        duration=2000.0,
        text="Opening clutch moment in window one! Huge comeback finale in window two!",
        segments=segments,
    )
    metadata = {"title": "Ranked Grind", "uploader": "TenZ", "game": "Valorant"}

    call_log: list[tuple[str, str]] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "/models/" in url_str:
            model = request.url.path.split("/models/")[1].split(":")[0]
            call_log.append(("gemini", model))
            # Exhaust both Gemini models on window 0 (5 calls each = 10), then recover on window 1!
            if len([c for c in call_log if c[0] == "gemini"]) <= 10:
                status = 504 if model == "gemini-3.8-flash" else 503
                return httpx.Response(status, json={"error": "UNAVAILABLE: high demand"})
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "clips": [
                                                    {
                                                        "title": "Comeback Finale",
                                                        "hook": "Huge comeback finale!",
                                                        "start": 1400.0,
                                                        "end": 1460.0,
                                                        "viral_score": 93.0,
                                                        "reason": "Window 2 recovered cleanly",
                                                        "tags": ["valorant"],
                                                    }
                                                ]
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        assert url_str.endswith("/chat/completions")
        body = json.loads(request.read().decode("utf-8"))
        assert request.headers.get("authorization") == "Bearer gsk_selector_backup"
        call_log.append(("groq", body["model"]))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "creator": "TenZ",
                                    "game": "Valorant",
                                    "clips": [
                                        {
                                            "title": "Opening Clutch Save",
                                            "hook": "Opening clutch!",
                                            "start": 0.0,
                                            "end": 55.0,
                                            "viral_score": 95.0,
                                            "reason": "Window 1 rescued via Groq fast LLM fallback",
                                            "tags": ["valorant", "clutch"],
                                        }
                                    ],
                                }
                            )
                        }
                    }
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        LLM_PRIMARY_PROVIDER="gemini",
        GEMINI_API_KEY="gem_down_key",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_FALLBACK_MODELS=["gemini-3.8-flash"],
        GROQ_API_KEY="gsk_selector_backup",
        GROQ_MODEL="openai/gpt-oss-120b",
        DRY_RUN=False,
    )
    warnings_out: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        clips = select_viral_clips(
            transcript,
            metadata,
            settings,
            max_clips=4,
            client=client,
            warnings_out=warnings_out,
            sleep_fn=sleeps.append,
        )

    assert len(clips) == 2
    titles = {c.title for c in clips}
    assert titles == {"Opening Clutch Save", "Comeback Finale"}
    assert ("groq", "openai/gpt-oss-120b") in call_log
    assert any("openai/gpt-oss-120b" in w for w in warnings_out)
    assert 1.5 in sleeps


def test_groq_primary_routing_with_fallback_and_gemini_backup() -> None:
    segments = [
        TranscriptSegment(id=0, start=0.0, end=55.0, text="Groq window one clutch!"),
        TranscriptSegment(id=1, start=1400.0, end=1460.0, text="Backup Gemini window two comeback!"),
    ]
    transcript = TranscriptResult(
        language="en",
        duration=2000.0,
        text="Groq window one clutch! Backup Gemini window two comeback!",
        segments=segments,
    )
    metadata = {"title": "Ranked Stream", "uploader": "TenZ", "game": "Valorant"}

    call_log: list[tuple[str, str]] = []
    sleeps: list[float] = []
    win_tracker = {"win": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if url_str.endswith("/chat/completions"):
            body = json.loads(request.read().decode("utf-8"))
            model = body["model"]
            call_log.append(("groq", model))
            if win_tracker["win"] == 0:
                # Primary Groq hits 503 once; second Groq model succeeds cleanly!
                if model == "openai/gpt-oss-120b":
                    return httpx.Response(503, json={"error": "Groq transient busy"})
                win_tracker["win"] = 1
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "clips": [
                                                {
                                                    "title": "Groq Scout Clutch",
                                                    "hook": "Groq clutch!",
                                                    "start": 0.0,
                                                    "end": 55.0,
                                                    "viral_score": 95.0,
                                                    "reason": "Handled by Groq fallback model",
                                                    "tags": ["valorant"],
                                                }
                                            ]
                                        }
                                    )
                                }
                            }
                        ]
                    },
                )
            # Window 2: all Groq models return 503 -> falls back to Gemini primary
            return httpx.Response(503, json={"error": "All Groq busy"})

        model = request.url.path.split("/models/")[1].split(":")[0]
        call_log.append(("gemini", model))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "clips": [
                                                {
                                                    "title": "Gemini Backup Comeback",
                                                    "hook": "Comeback!",
                                                    "start": 1400.0,
                                                    "end": 1460.0,
                                                    "viral_score": 92.0,
                                                    "reason": "Rescued by Gemini backup",
                                                    "tags": ["valorant"],
                                                }
                                            ]
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        LLM_PRIMARY_PROVIDER="groq",
        GROQ_API_KEY="gsk_primary_key",
        GEMINI_API_KEY="gem_backup_key",
        GEMINI_MAX_RETRIES=1,
        GEMINI_RETRY_DELAYS=(0.1,),
        DRY_RUN=False,
    )
    warnings_out: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        clips = select_viral_clips(
            transcript,
            metadata,
            settings,
            max_clips=4,
            client=client,
            warnings_out=warnings_out,
            sleep_fn=sleeps.append,
        )

    assert len(clips) == 2
    assert {c.title for c in clips} == {"Groq Scout Clutch", "Gemini Backup Comeback"}
    # Groq ran BEFORE Gemini on window 1
    assert call_log[0] == ("groq", "openai/gpt-oss-120b")
    assert ("groq", "openai/gpt-oss-20b") in call_log
    assert ("gemini", "gemini-3.5-flash-lite") in call_log
    assert len(warnings_out) >= 1


def test_circuit_breaker_disables_404_and_daily_quota_429_across_windows() -> None:
    segments = [
        TranscriptSegment(id=0, start=0.0, end=55.0, text="Window one high energy reaction!"),
        TranscriptSegment(id=1, start=1400.0, end=1460.0, text="Window two insane clutch!"),
    ]
    transcript = TranscriptResult(
        language="en",
        duration=2000.0,
        text="Window one high energy reaction! Window two insane clutch!",
        segments=segments,
    )
    metadata = {"title": "2h Ranked", "uploader": "Speed", "game": "GTA 6"}

    call_counts: dict[str, int] = {}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "/models/" in url_str:
            model = request.url.path.split("/models/")[1].split(":")[0]
            call_counts[model] = call_counts.get(model, 0) + 1
            if model == "gemini-3.5-flash-lite":
                return httpx.Response(404, json={"error": "models/gemini-3.5-flash-lite is not found"})
            return httpx.Response(
                429,
                json={"error": "Quota exceeded for free_tier_requests per day (RPD limit reached)"},
            )

        body = json.loads(request.read().decode("utf-8"))
        model = body["model"]
        call_counts[model] = call_counts.get(model, 0) + 1
        if model == "openai/gpt-oss-120b":
            return httpx.Response(429, json={"error": "Rate limit reached: tokens per day (TPD) exceeded"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "clips": [
                                        {
                                            "title": f"Clip via {model}",
                                            "hook": "Look!",
                                            "start": 0.0 if call_counts[model] == 1 else 1400.0,
                                            "end": 55.0 if call_counts[model] == 1 else 1460.0,
                                            "viral_score": 91.0,
                                            "reason": "Circuit breaker skipped dead models cleanly",
                                            "tags": ["gta6"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        LLM_PRIMARY_PROVIDER="gemini",
        GEMINI_API_KEY="gem_key",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_FALLBACK_MODELS=["gemini-3.8-flash"],
        GROQ_API_KEY="gsk_key",
        GROQ_MODEL="openai/gpt-oss-120b",
        GROQ_FALLBACK_MODELS=["openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        GEMINI_MAX_RETRIES=4,
        DRY_RUN=False,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        clips = select_viral_clips(
            transcript,
            metadata,
            settings,
            max_clips=4,
            client=client,
            sleep_fn=sleeps.append,
        )

    assert len(clips) == 2
    # Each 404 / daily-quota-429 model called ONCE total across BOTH windows (0 retries & skipped on window 2)!
    assert call_counts["gemini-3.5-flash-lite"] == 1
    assert call_counts["gemini-3.8-flash"] == 1
    assert call_counts["openai/gpt-oss-120b"] == 1
    # Working fallback model handled both windows cleanly
    assert call_counts["openai/gpt-oss-20b"] == 2
    # Zero retry backoff sleeps occurred (only the single 1.5s inter-window pacing delay)
    assert sleeps == [1.5]


def test_groq_http_413_splits_oversized_window_and_falls_back_before_gemini() -> None:
    # Build an 8-segment window (0..400s) large enough that full prompt exceeds mock TPM threshold.
    segments = [
        TranscriptSegment(
            id=i,
            start=i * 50.0,
            end=(i + 1) * 50.0,
            text=f"Segment {i}: crazy high-energy play in ranked match! " * 6,
        )
        for i in range(8)
    ]
    transcript = TranscriptResult(
        language="en",
        duration=400.0,
        text=" ".join(seg.text for seg in segments),
        segments=segments,
    )
    metadata = {"title": "Marathon Ranked", "uploader": "TenZ", "game": "Valorant"}

    call_log: list[tuple[str, str, int]] = []
    sleeps: list[float] = []

    def split_handler(request: httpx.Request) -> httpx.Response:
        if "/models/" in str(request.url):
            raise AssertionError("Gemini must not be called when Groq split resolves 413 cleanly")
        body = json.loads(request.read().decode("utf-8"))
        model = body["model"]
        user_len = len(body["messages"][1]["content"])
        call_log.append(("groq", model, user_len))
        # Reject full prompt on gpt-oss-120b with HTTP 413 TPM exceeded; accept split halves!
        if model == "openai/gpt-oss-120b" and user_len > 3200:
            return httpx.Response(
                413,
                json={
                    "error": {
                        "message": (
                            "Request too large for model openai/gpt-oss-120b on TPM: "
                            "Limit 8000, Requested 9432"
                        ),
                        "type": "tokens",
                    }
                },
            )
        seg_start = 0.0 if "[0.00s" in body["messages"][1]["content"] else 200.0
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "clips": [
                                        {
                                            "title": f"Clip at {int(seg_start)}",
                                            "hook": "Look!",
                                            "start": seg_start,
                                            "end": seg_start + 50.0,
                                            "viral_score": 94.0,
                                            "reason": "Fitted after 413 split",
                                            "tags": ["valorant"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        LLM_PRIMARY_PROVIDER="groq",
        GROQ_API_KEY="gsk_413_test",
        GEMINI_API_KEY="gem_unused",
        GROQ_MAX_INPUT_TOKENS=10000,  # Force reactive 413 instead of proactive pre-split
        DRY_RUN=False,
    )
    with httpx.Client(transport=httpx.MockTransport(split_handler)) as client:
        clips = select_viral_clips(
            transcript,
            metadata,
            settings,
            max_clips=4,
            client=client,
            sleep_fn=sleeps.append,
        )

    assert len(clips) == 2
    # Recursively split until sub-windows fit under the 413 threshold with zero backoff sleeps
    # and without falling back away from gpt-oss-120b or touching Gemini.
    assert len(call_log) >= 3
    assert all(model == "openai/gpt-oss-120b" for _, model, _ in call_log)
    assert call_log[0][2] > 3200
    assert any(size <= 3200 for _, _, size in call_log[1:])
    assert sleeps == []

    # Part 2: When indivisible or model fails 413 unconditionally, switch to smaller Groq fallback BEFORE Gemini.
    single_seg_tx = TranscriptResult(
        language="en",
        duration=60.0,
        text="Short indivisible clutch moment right here!",
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=60.0,
                text="Short indivisible clutch moment right here!",
            )
        ],
    )
    fb_log: list[tuple[str, str]] = []

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        if "/models/" in str(request.url):
            fb_log.append(("gemini", "unexpected"))
            raise AssertionError("Gemini must not be called when Groq fallback model succeeds")
        body = json.loads(request.read().decode("utf-8"))
        model = body["model"]
        fb_log.append(("groq", model))
        if model == "openai/gpt-oss-120b":
            return httpx.Response(413, json={"error": "Request too large for TPM Limit 8000"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "clips": [
                                        {
                                            "title": "Groq 20B Rescue",
                                            "hook": "Watch!",
                                            "start": 0.0,
                                            "end": 55.0,
                                            "viral_score": 91.0,
                                            "reason": "Handled by higher-TPM fallback model",
                                            "tags": ["valorant"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )

    warnings_fb: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(fallback_handler)) as client:
        fb_clips = select_viral_clips(
            single_seg_tx,
            metadata,
            settings,
            max_clips=2,
            client=client,
            warnings_out=warnings_fb,
            sleep_fn=sleeps.append,
        )

    assert len(fb_clips) == 1
    assert fb_clips[0].title == "Groq 20B Rescue"
    assert fb_log == [("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b")]
    assert sleeps == []
    assert warnings_fb and "openai/gpt-oss-20b" in warnings_fb[0]


def test_groq_proactive_tpm_budget_presplits_large_window() -> None:
    segments = [
        TranscriptSegment(
            id=i,
            start=i * 40.0,
            end=(i + 1) * 40.0,
            text=f"Segment {i}: crazy loud hype moment with chat going wild! " * 8,
        )
        for i in range(6)
    ]
    transcript = TranscriptResult(
        language="en",
        duration=240.0,
        text=" ".join(s.text for s in segments),
        segments=segments,
    )
    metadata = {"title": "Hype VOD", "uploader": "Tester", "game": "Valorant"}
    prompt_sizes: list[int] = []

    def budget_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        content = body["messages"][1]["content"]
        prompt_sizes.append(len(content))
        assert len(content) <= 2500, "Proactive split should prevent sending oversized prompt"
        first_line = next(line for line in content.splitlines() if line.startswith("["))
        start_val = float(first_line.split("s", 1)[0].lstrip("["))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "clips": [
                                        {
                                            "title": f"Subclip {int(start_val)}",
                                            "hook": "Go!",
                                            "start": start_val,
                                            "end": start_val + 40.0,
                                            "viral_score": 89.0,
                                            "reason": "Sized inside TPM budget",
                                            "tags": ["valorant"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        LLM_PRIMARY_PROVIDER="groq",
        GROQ_API_KEY="gsk_budget",
        GROQ_MAX_INPUT_TOKENS=500,
        DRY_RUN=False,
    )
    with httpx.Client(transport=httpx.MockTransport(budget_handler)) as client:
        clips = select_viral_clips(transcript, metadata, settings, max_clips=4, client=client)

    assert len(prompt_sizes) >= 2
    assert len(clips) >= 2


def test_run_subprocess_timeout_kills_process_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.pipeline import ingest

    events: list[Any] = []

    class _FakePopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            self.pid = 43210
            self.returncode = None
            self.alive = True
            events.append(("popen", cmd, kwargs))

        def poll(self) -> int | None:
            return None if self.alive else -9

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            events.append(("communicate", timeout))
            if self.alive:
                raise subprocess.TimeoutExpired(cmd=["yt-dlp"], timeout=timeout or 0.0)
            return ("", "")

        def kill(self) -> None:
            events.append(("kill", self.pid))
            self.alive = False

    def _fake_taskkill(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        events.append(("taskkill", cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ingest.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(ingest.subprocess, "run", ingest._ORIG_SUBPROCESS_RUN)
    orig_os_name = ingest.os.name
    if orig_os_name == "nt":
        # Intercept only the taskkill call while keeping run_subprocess on the Popen path.
        killed: list[str] = []

        def _fake_kill_tree(proc: Any) -> None:
            killed.append(str(proc.pid))
            _fake_taskkill(["taskkill", "/F", "/T", "/PID", str(proc.pid)])
            proc.kill()

        monkeypatch.setattr(ingest, "_kill_process_tree", _fake_kill_tree)

    with pytest.raises(AudioIngestError, match="timed out after 30.0s"):
        ingest.run_subprocess(["ffprobe", "-version"], AudioIngestError, "ffprobe probe", timeout=30.0)

    assert any(ev[0] == "popen" for ev in events)
    assert ("communicate", 30.0) in events
    assert any(ev[0] == "kill" for ev in events)
