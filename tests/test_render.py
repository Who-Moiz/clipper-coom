"""Tests for framing analysis, ASS caption generation, QSV probe/fallback, and 9:16 rendering."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.models import FramingBox, FramingDecision, TranscriptWord
from app.render.captions import escape_ffmpeg_filter_path, generate_ass_subtitles, make_windows_safe_name
from app.render.framing import analyze_framing
from app.render.renderer import (
    _QSV_PROBE_CACHE,
    _build_filter_complex,
    extract_preview_frames,
    probe_qsv_support,
    render_vertical_clip,
)


def _draw_synthetic_face(img: np.ndarray, cx: int, cy: int, scale: float = 1.0) -> None:
    """Draw a high-contrast frontal face detectable by OpenCV Haar / MediaPipe."""
    rx = max(24, int(round(48 * scale)))
    ry = max(30, int(round(60 * scale)))

    # Hair / dark silhouette
    cv2.ellipse(img, (cx, cy - int(15 * scale)), (int(56 * scale), int(68 * scale)), 0, 0, 360, (40, 30, 25), -1)
    # Face skin oval
    cv2.ellipse(img, (cx, cy + int(5 * scale)), (rx, ry), 0, 0, 360, (150, 180, 220), -1)
    # Forehead highlight + nose bridge shading
    cv2.ellipse(
        img,
        (cx, cy - int(20 * scale)),
        (int(30 * scale), int(16 * scale)),
        0,
        0,
        360,
        (170, 200, 235),
        -1,
    )
    cv2.rectangle(
        img,
        (cx - int(6 * scale), cy - int(4 * scale)),
        (cx + int(6 * scale), cy + int(20 * scale)),
        (130, 155, 195),
        -1,
    )
    # Eyebrows, sclera, and pupils
    eye_dx = int(18 * scale)
    eye_y = cy - int(6 * scale)
    brow_y = cy - int(16 * scale)
    for ex in (cx - eye_dx, cx + eye_dx):
        cv2.line(
            img,
            (ex - int(10 * scale), brow_y),
            (ex + int(10 * scale), brow_y),
            (35, 25, 20),
            max(2, int(4 * scale)),
        )
        cv2.ellipse(img, (ex, eye_y), (max(4, int(8 * scale)), max(3, int(5 * scale))), 0, 0, 360, (240, 240, 240), -1)
        cv2.circle(img, (ex, eye_y), max(2, int(4 * scale)), (20, 20, 20), -1)

    # Mouth
    mouth_y = cy + int(32 * scale)
    cv2.ellipse(img, (cx, mouth_y), (max(6, int(16 * scale)), max(3, int(6 * scale))), 0, 0, 360, (80, 80, 140), -1)
    cv2.line(img, (cx - int(14 * scale), mouth_y), (cx + int(14 * scale), mouth_y), (40, 30, 40), 2)


def _mux_video_with_audio(raw_video: Path, output_mp4: Path, duration: float, freq: int = 440) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-i",
        str(raw_video),
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq}:sample_rate=48000:duration={duration:.2f}",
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
        str(output_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def _create_split_screen_fixture(tmp_path: Path, duration: float = 3.0, fps: int = 30) -> Path:
    raw_avi = tmp_path / "split_raw.avi"
    out_mp4 = tmp_path / "split_screen_input.mp4"
    w, h = 1280, 720
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()

    total_frames = int(duration * fps)
    for i in range(total_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (32, 48, 72)
        # Moving gameplay rectangle in center-bottom area
        gx = 460 + int(120 * np.sin(i * 0.12))
        gy = 300 + int(70 * np.cos(i * 0.10))
        cv2.rectangle(frame, (gx, gy), (gx + 180, gy + 110), (70, 200, 120), -1)
        cv2.putText(frame, f"GAME {i:03d}", (520, 640), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2)

        # Corner webcam box top-left (320x240)
        cv2.rectangle(frame, (0, 0), (320, 240), (38, 34, 42), -1)
        cv2.rectangle(frame, (2, 2), (318, 238), (220, 180, 60), 3)
        _draw_synthetic_face(frame, cx=160, cy=120, scale=1.0)
        writer.write(frame)

    writer.release()
    _mux_video_with_audio(raw_avi, out_mp4, duration=duration, freq=520)
    raw_avi.unlink(missing_ok=True)
    return out_mp4


def _create_full_screen_fixture(tmp_path: Path, duration: float = 3.0, fps: int = 30) -> Path:
    raw_avi = tmp_path / "full_raw.avi"
    out_mp4 = tmp_path / "full_screen_input.mp4"
    w, h = 1280, 720
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()

    total_frames = int(duration * fps)
    for i in range(total_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (58, 44, 66)
        cv2.rectangle(frame, (0, 480), (w, h), (35, 28, 44), -1)
        # Large centered speaker face
        _draw_synthetic_face(frame, cx=640 + int(6 * np.sin(i * 0.1)), cy=310, scale=2.2)
        writer.write(frame)

    writer.release()
    _mux_video_with_audio(raw_avi, out_mp4, duration=duration, freq=660)
    raw_avi.unlink(missing_ok=True)
    return out_mp4


def _ffprobe_streams(video_path: Path) -> dict[str, dict]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,start_time,duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    streams = {s["codec_type"]: s for s in payload["streams"]}
    return {"format": payload["format"], **streams}


def test_framing_detects_split_screen_and_full_screen(tmp_path: Path) -> None:
    split_video = _create_split_screen_fixture(tmp_path)
    full_video = _create_full_screen_fixture(tmp_path)

    split_decisions = analyze_framing(split_video, sample_fps=1.0)
    assert split_decisions
    assert split_decisions[0].mode == "split_screen"
    box = split_decisions[0].face_box
    assert box is not None
    assert box.x % 2 == 0 and box.y % 2 == 0
    assert box.width % 2 == 0 and box.height % 2 == 0
    assert box.x < 320 and box.y < 240

    full_decisions = analyze_framing(full_video, sample_fps=1.0)
    assert full_decisions
    assert full_decisions[0].mode == "full_screen"
    assert full_decisions[0].face_box is not None
    fbox = full_decisions[0].face_box
    assert fbox.x % 2 == 0 and fbox.y % 2 == 0
    assert fbox.width % 2 == 0 and fbox.height % 2 == 0


def test_ass_generation_and_windows_path_escaping(tmp_path: Path) -> None:
    win_style = Path(r"C:\Users\demo\sub dir\clip_01.ass")
    escaped = escape_ffmpeg_filter_path(win_style)
    assert "\\" not in escaped.replace(r"\:", "")
    assert r"\:" in escaped
    assert "C\\:/" in escaped

    words = [
        TranscriptWord(word="Wait", start=9.5, end=10.1),  # clipped before start
        TranscriptWord(word="Watch", start=10.0, end=10.4),
        TranscriptWord(word="this", start=10.4, end=10.7),
        TranscriptWord(word="insane", start=10.7, end=11.1),
        TranscriptWord(word="clutch", start=11.1, end=11.6),
        TranscriptWord(word="play!", start=11.6, end=12.1),
        TranscriptWord(word="Nobody", start=12.2, end=12.5),
        TranscriptWord(word="survived", start=12.5, end=12.9),
    ]
    ass_out = tmp_path / "captions [test]" / "clip.ass"
    written = generate_ass_subtitles(words, clip_start=10.0, clip_end=13.0, output_ass_path=ass_out)
    assert written == ass_out
    assert ass_out.is_file()

    content = ass_out.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in content
    assert "PlayResY: 1920" in content
    assert r"\c&H0000FFFF&" in content
    assert "Dialogue: 0,0:00:00.00," in content
    assert "Watch" in content
    assert "play!" in content


def test_qsv_probe_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    _QSV_PROBE_CACHE.clear()
    host_qsv = probe_qsv_support("ffmpeg")
    assert isinstance(host_qsv, bool)

    def fake_run_missing(*args, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(args[0], 0, stdout=" V....D libx264\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_missing)
    assert probe_qsv_support("ffmpeg") is False


def test_render_split_screen_and_full_screen_end_to_end(tmp_path: Path) -> None:
    split_video = _create_split_screen_fixture(tmp_path, duration=3.0)
    full_video = _create_full_screen_fixture(tmp_path, duration=3.0)

    words = [
        TranscriptWord(word="Massive", start=0.1, end=0.5),
        TranscriptWord(word="clutch", start=0.5, end=0.9),
        TranscriptWord(word="incoming", start=0.9, end=1.4),
        TranscriptWord(word="right", start=1.5, end=1.8),
        TranscriptWord(word="now!", start=1.8, end=2.4),
    ]

    split_ass = generate_ass_subtitles(
        words, clip_start=0.0, clip_end=3.0, output_ass_path=tmp_path / "split.ass", framing_mode="split_screen"
    )
    split_decisions = analyze_framing(split_video, sample_fps=1.0)
    split_out = tmp_path / "out_split.mp4"

    # Test automatic QSV/libx264 path
    split_result = render_vertical_clip(
        split_video,
        split_out,
        split_decisions,
        ass_path=split_ass,
        prefer_qsv=True,
        clip_id="split_test",
    )
    assert split_result.width == 1080
    assert split_result.height == 1920
    assert split_result.framing_mode == "split_screen"
    assert split_result.encoder_used in {"h264_qsv", "libx264"}
    assert len(split_result.preview_frames) == 3

    info_split = _ffprobe_streams(split_out)
    assert info_split["video"]["width"] == 1080
    assert info_split["video"]["height"] == 1920
    assert info_split["video"]["codec_name"] == "h264"
    assert info_split["audio"]["codec_name"] == "aac"
    v_dur = float(info_split["video"]["duration"])
    a_dur = float(info_split["audio"]["duration"])
    assert v_dur <= 120.0
    assert abs(v_dur - a_dur) < 0.1

    # Test full-screen + explicit fallback to libx264 (prefer_qsv=False)
    full_ass = generate_ass_subtitles(
        words, clip_start=0.0, clip_end=3.0, output_ass_path=tmp_path / "full.ass", framing_mode="full_screen"
    )
    full_decisions = analyze_framing(full_video, sample_fps=1.0)
    full_out = tmp_path / "out_full.mp4"
    full_result = render_vertical_clip(
        full_video,
        full_out,
        full_decisions,
        ass_path=full_ass,
        prefer_qsv=False,
        clip_id="full_test",
    )
    assert full_result.width == 1080
    assert full_result.height == 1920
    assert full_result.framing_mode == "full_screen"
    assert full_result.encoder_used == "libx264"

    info_full = _ffprobe_streams(full_out)
    assert info_full["video"]["width"] == 1080
    assert info_full["video"]["height"] == 1920
    assert abs(float(info_full["video"]["duration"]) - float(info_full["audio"]["duration"])) < 0.1

    # Direct preview extraction check
    extra_previews = extract_preview_frames(full_out, tmp_path / "extra_previews", count=3)
    assert len(extra_previews) == 3
    for p in extra_previews:
        assert p.is_file() and p.stat().st_size > 0


def test_render_falls_back_to_libx264_when_qsv_runtime_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full_video = _create_full_screen_fixture(tmp_path, duration=1.5)
    decisions = [
        FramingDecision(
            start=0.0,
            end=1.5,
            mode="full_screen",
            face_box=FramingBox(x=440, y=160, width=400, height=400),
        )
    ]
    out_path = tmp_path / "fallback_out.mp4"

    monkeypatch.setattr("app.render.renderer.probe_qsv_support", lambda ffmpeg_bin="ffmpeg": True)
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(cmd, list) and "h264_qsv" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Simulated QSV init failure")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = render_vertical_clip(full_video, out_path, decisions, prefer_qsv=True, extract_previews=False)
    assert res.encoder_used == "libx264"
    assert out_path.is_file()


def test_edge_cases_no_face_empty_subs_and_multi_segment_render(tmp_path: Path) -> None:
    # 1. No-face silent video (video-only, no audio stream)
    silent_raw = tmp_path / "no_face_silent.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-f",
        "lavfi",
        "-i",
        "color=c=navy:s=1280x720:r=30:d=2.0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(silent_raw),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    no_face_decisions = analyze_framing(silent_raw, sample_fps=1.0, prefer_mediapipe=False)
    assert no_face_decisions
    assert no_face_decisions[0].mode == "full_screen"
    assert no_face_decisions[0].face_box is None

    empty_ass = generate_ass_subtitles([], clip_start=0.0, clip_end=2.0, output_ass_path=tmp_path / "empty.ass")
    assert empty_ass.is_file()

    # 2. Multi-segment decision switch (split_screen -> full_screen) on silent video
    multi_decisions = [
        FramingDecision(
            start=0.0,
            end=1.0,
            mode="split_screen",
            face_box=FramingBox(x=0, y=0, width=320, height=240),
        ),
        FramingDecision(
            start=1.0,
            end=2.0,
            mode="full_screen",
            face_box=None,
        ),
    ]
    multi_out = tmp_path / "multi_out.mp4"
    res = render_vertical_clip(
        silent_raw,
        multi_out,
        multi_decisions,
        ass_path=empty_ass,
        prefer_qsv=False,
        extract_previews=False,
    )
    assert res.width == 1080
    assert res.height == 1920
    info = _ffprobe_streams(multi_out)
    assert info["video"]["width"] == 1080
    assert info["video"]["height"] == 1920
    assert info["audio"]["codec_name"] == "aac"
    assert abs(float(info["video"]["duration"]) - float(info["audio"]["duration"])) < 0.1


def test_long_transcript_mid_video_clip_captions_not_frozen(tmp_path: Path) -> None:
    """Regression: mid-video clips (t=600..645s) in long transcripts must emit flowing 2-4 word Dialogue events."""
    vocab = [
        "Bro", "wait", "no", "way", "look", "at", "what", "just",
        "happened", "right", "here", "in", "this", "lobby", "chat!",
        "Watch", "this", "insane", "comeback", "play", "right", "now!",
    ]
    words: list[TranscriptWord] = []
    t = 0.0
    idx = 0
    while t < 1200.0:
        w_start = round(t, 3)
        w_end = round(min(1200.0, t + 0.34), 3)
        words.append(TranscriptWord(word=vocab[idx % len(vocab)], start=w_start, end=w_end))
        t += 0.38
        idx += 1

    ass_path = tmp_path / "mid_video_600_645.ass"
    generate_ass_subtitles(
        words,
        clip_start=600.0,
        clip_end=645.0,
        output_ass_path=ass_path,
        framing_mode="split_screen",
    )
    content = ass_path.read_text(encoding="utf-8")
    dialogue_lines = [line for line in content.splitlines() if line.startswith("Dialogue:")]

    # 45s at ~2.6 words/s -> ~118 words -> must emit many sequential Dialogue events (never 1 frozen word).
    assert len(dialogue_lines) >= 80

    def _to_seconds(ts: str) -> float:
        h, m, s = ts.split(":")
        return int(h) * 3600.0 + int(m) * 60.0 + float(s)

    prev_end = -1.0
    max_words_in_chunk = 0
    first_start = None
    last_end = 0.0
    for line in dialogue_lines:
        parts = line.split(",", 9)
        start_s = _to_seconds(parts[1])
        end_s = _to_seconds(parts[2])
        assert 0.0 <= start_s < end_s <= 45.0
        assert start_s >= prev_end - 1e-6
        assert (end_s - start_s) < 3.0  # No word frozen across the clip
        prev_end = end_s
        if first_start is None:
            first_start = start_s
        last_end = end_s

        plain = re.sub(r"\{[^}]*\}", "", parts[9]).strip()
        word_count = len(plain.split())
        assert 1 <= word_count <= 4
        max_words_in_chunk = max(max_words_in_chunk, word_count)

    assert first_start is not None and first_start < 1.0
    assert last_end > 43.0
    assert 2 <= max_words_in_chunk <= 4


def test_renderer_resets_pts_before_ass_burn_in(tmp_path: Path) -> None:
    ass_path = tmp_path / "clip.ass"
    ass_path.write_text("[Script Info]\nPlayResX: 1080\nPlayResY: 1920\n", encoding="utf-8")
    decisions = [
        FramingDecision(
            start=0.0,
            end=40.0,
            mode="split_screen",
            face_box=FramingBox(x=0, y=0, width=320, height=240),
        )
    ]
    graph = _build_filter_complex(
        decisions=decisions,
        in_w=1280,
        in_h=720,
        target_w=1080,
        target_h=1920,
        ass_path=ass_path,
        has_audio=True,
        total_duration=40.0,
    )
    assert "setpts=PTS-STARTPTS" in graph
    assert "ass=filename=" in graph
    assert graph.index("setpts=PTS-STARTPTS") < graph.index("ass=filename=")


def test_render_uses_filter_complex_script_and_bounds_windows_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    safe_short = make_windows_safe_name("normal_clip_01", max_len=48)
    assert safe_short == "normal_clip_01"
    safe_long = make_windows_safe_name("very_long_" + ("x" * 180) + ":<>?", max_len=48)
    assert len(safe_long) <= 48
    assert ":" not in safe_long and "<" not in safe_long

    full_video = _create_full_screen_fixture(tmp_path, duration=2.0)
    deep_sub_dir = tmp_path / ("nested_" * 20)
    ass_path = generate_ass_subtitles(
        [TranscriptWord(word="Hello!", start=0.2, end=0.8)],
        clip_start=0.0,
        clip_end=2.0,
        output_ass_path=deep_sub_dir / "long_clip_subtitles.ass",
        framing_mode="split_screen",
    )

    # 120 alternating framing segments would produce >35,000-char inline -filter_complex (WinError 206).
    many_decisions = [
        FramingDecision(
            start=round(i * (2.0 / 120.0), 3),
            end=round((i + 1) * (2.0 / 120.0), 3),
            mode="split_screen" if i % 2 == 0 else "full_screen",
            face_box=FramingBox(x=20 + (i % 10) * 20, y=20, width=280, height=210) if i % 2 == 0 else None,
        )
        for i in range(120)
    ]

    recorded_cmds: list[list[str]] = []
    recorded_flags: list[str] = []
    recorded_script_len = {"chars": 0}
    real_run = subprocess.run
    out_path = tmp_path / "script_render.mp4"

    def spy_run(cmd, *args, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(cmd, list) and cmd and f".{out_path.stem}." in Path(cmd[-1]).name:
            for flag in ("-/filter_complex", "-filter_complex_script"):
                if flag in cmd:
                    recorded_cmds.append(list(cmd))
                    recorded_flags.append(flag)
                    script_file = Path(cmd[cmd.index(flag) + 1])
                    recorded_script_len["chars"] = len(script_file.read_text(encoding="utf-8"))
                    break
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy_run)
    long_clip_id = "job_abc_" + ("dynamic_" * 16)
    result = render_vertical_clip(
        full_video,
        out_path,
        many_decisions,
        ass_path=ass_path,
        prefer_qsv=False,
        clip_id=long_clip_id,
    )

    assert out_path.is_file()
    assert result.width == 1080 and result.height == 1920
    assert recorded_cmds, "Expected FFmpeg render command to use -/filter_complex or -filter_complex_script"
    assert recorded_flags[-1] in {"-/filter_complex", "-filter_complex_script"}
    render_cmd = recorded_cmds[-1]
    assert "-filter_complex" not in render_cmd
    total_cli_len = sum(len(part) + 1 for part in render_cmd)
    assert total_cli_len < 2000, f"CLI length {total_cli_len} must stay compact under Windows 32k limit"
    assert recorded_script_len["chars"] > 15000
    assert len(result.preview_frames) == 3
    for pf in result.preview_frames:
        assert Path(pf).is_file()
        assert len(Path(pf).parent.name) <= 48
        assert len(Path(pf).name) <= 56


def test_render_atomic_part_file_cleans_up_on_failure_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full_video = _create_full_screen_fixture(tmp_path, duration=1.5)
    decisions = [
        FramingDecision(
            start=0.0,
            end=1.5,
            mode="full_screen",
            face_box=FramingBox(x=440, y=160, width=400, height=400),
        )
    ]
    out_path = tmp_path / "atomic_fail_out.mp4"
    monkeypatch.setattr("app.render.renderer.probe_qsv_support", lambda ffmpeg_bin="ffmpeg": False)

    from app.render import renderer as renderer_mod

    real_safe = renderer_mod._run_subprocess_safe
    seen_part_paths: list[Path] = []

    def failing_run(cmd, *, timeout=300):  # type: ignore[no-untyped-def]
        if not (isinstance(cmd, list) and "-map" in cmd):
            return real_safe(cmd, timeout=timeout)
        part_target = Path(cmd[-1])
        seen_part_paths.append(part_target)
        # Simulate FFmpeg writing partial garbage bytes before crashing / timing out
        part_target.write_bytes(b"corrupt-partial-mp4-bytes")
        return subprocess.CompletedProcess(cmd, 3221225786, stdout="", stderr="Simulated crash mid-encode")

    monkeypatch.setattr("app.render.renderer._run_subprocess_safe", failing_run)

    with pytest.raises(RuntimeError, match="FFmpeg render failed"):
        render_vertical_clip(full_video, out_path, decisions, prefer_qsv=False, extract_previews=False)

    assert len(seen_part_paths) == 1
    assert not seen_part_paths[0].exists()
    assert not out_path.exists()
    assert list(tmp_path.glob("*.part*")) == []


def test_ass_subtitles_sanitize_shadowban_words(tmp_path: Path) -> None:
    words = [
        TranscriptWord(word="They", start=0.1, end=0.4),
        TranscriptWord(word="started", start=0.4, end=0.8),
        TranscriptWord(word="shooting", start=0.8, end=1.2),
        TranscriptWord(word="and", start=1.2, end=1.4),
        TranscriptWord(word="fucking", start=1.4, end=1.8),
        TranscriptWord(word="[ __ ]", start=1.8, end=2.0),
        TranscriptWord(word="to", start=2.0, end=2.2),
        TranscriptWord(word="kill!", start=2.2, end=2.6),
    ]
    ass_path = generate_ass_subtitles(
        words,
        clip_start=0.0,
        clip_end=3.0,
        output_ass_path=tmp_path / "sanitized.ass",
        framing_mode="split_screen",
    )
    content = ass_path.read_text(encoding="utf-8")
    assert "firing" in content
    assert "freaking" in content
    assert "defeat!" in content
    assert "shooting" not in content.lower()
    assert "fucking" not in content.lower()
    assert "[ __ ]" not in content
    assert "kill" not in content.lower()


def test_transformative_branding_filtergraph_and_real_ffmpeg_render(tmp_path: Path) -> None:
    decisions = [
        FramingDecision(
            start=0.0,
            end=2.0,
            mode="split_screen",
            face_box=FramingBox(x=0, y=0, width=320, height=240),
        )
    ]
    graph_on = _build_filter_complex(
        decisions=decisions,
        in_w=1280,
        in_h=720,
        target_w=1080,
        target_h=1920,
        ass_path=None,
        has_audio=True,
        total_duration=2.0,
        transformative_branding=True,
        hook_title="Crazy Bank Shootout!",
        watermark_text="@ClipperCoom",
    )
    assert "scale=1112:1978:flags=lanczos" in graph_on
    assert "crop=1080:1920:16:29" in graph_on
    assert "drawbox=" in graph_on
    assert "0x09090b@0.84" in graph_on
    assert "0x3f3f46@0.90" in graph_on
    assert "Showdown" in graph_on
    assert "shootout" not in graph_on.lower()
    assert "@ClipperCoom" in graph_on
    for neon in ("#22d3ee", "#7c3aed", "22d3ee", "7c3aed"):
        assert neon not in graph_on.lower()

    graph_off = _build_filter_complex(
        decisions=decisions,
        in_w=1280,
        in_h=720,
        target_w=1080,
        target_h=1920,
        ass_path=None,
        has_audio=True,
        total_duration=2.0,
        transformative_branding=False,
        hook_title="Clutch Victory",
    )
    assert "scale=1112:1978" not in graph_off
    assert "drawbox=" not in graph_off
    assert "drawtext=" not in graph_off

    # Verify real FFmpeg execution succeeds cleanly with transformative_branding=True
    full_video = _create_full_screen_fixture(tmp_path, duration=1.5)
    out_mp4 = tmp_path / "branded_out.mp4"
    res = render_vertical_clip(
        full_video,
        out_mp4,
        [
            FramingDecision(
                start=0.0,
                end=1.5,
                mode="full_screen",
                face_box=FramingBox(x=440, y=160, width=400, height=400),
            )
        ],
        prefer_qsv=False,
        extract_previews=False,
        transformative_branding=True,
        hook_title="Unstoppable Comeback: Chat Went Wild!",
    )
    assert out_mp4.is_file() and res.width == 1080 and res.height == 1920
    info = _ffprobe_streams(out_mp4)
    assert abs(float(info["video"]["duration"]) - float(info["audio"]["duration"])) < 0.1

