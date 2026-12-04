"""End-to-end verification harness for the Clipper Coom vertical clipping pipeline and FastAPI service."""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pipeline.downloader import build_ytdlp_section_command  # noqa: E402
from app.pipeline.ingest import build_ytdlp_audio_ingest_command  # noqa: E402
from app.render import extract_preview_frames, probe_qsv_support  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _draw_synthetic_face(img: np.ndarray, cx: int, cy: int, scale: float = 1.0) -> None:
    """Draw a high-contrast frontal face detectable by OpenCV Haar Cascade."""
    rx = max(24, int(round(48 * scale)))
    ry = max(30, int(round(60 * scale)))

    cv2.ellipse(img, (cx, cy - int(15 * scale)), (int(56 * scale), int(68 * scale)), 0, 0, 360, (40, 30, 25), -1)
    cv2.ellipse(img, (cx, cy + int(5 * scale)), (rx, ry), 0, 0, 360, (150, 180, 220), -1)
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

    mouth_y = cy + int(32 * scale)
    cv2.ellipse(img, (cx, mouth_y), (max(6, int(16 * scale)), max(3, int(6 * scale))), 0, 0, 360, (80, 80, 140), -1)
    cv2.line(img, (cx - int(14 * scale), mouth_y), (cx + int(14 * scale), mouth_y), (40, 30, 40), 2)


def _generate_fallback_speech_wav(wav_path: Path, duration: float, sample_rate: int = 48000) -> None:
    """Synthesize a deterministic speech-cadence modulated tone track when TTS is unavailable."""
    total_samples = int(round(duration * sample_rate))
    t = np.arange(total_samples, dtype=np.float64) / float(sample_rate)
    # Modulate amplitude in syllable-like bursts (3.2 Hz) across speech-range fundamental + harmonics.
    syllable_env = 0.5 + 0.5 * np.sin(2.0 * math.pi * 3.2 * t)
    carrier = (
        0.55 * np.sin(2.0 * math.pi * 175.0 * t)
        + 0.28 * np.sin(2.0 * math.pi * 350.0 * t)
        + 0.14 * np.sin(2.0 * math.pi * 525.0 * t)
    )
    mono = np.clip(carrier * (0.25 + 0.75 * syllable_env) * 0.45, -0.95, 0.95)
    pcm = (mono * 32767.0).astype(np.int16)
    stereo = np.column_stack((pcm, pcm)).ravel()

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo.tobytes())


def synthesize_speech_audio(wav_path: Path, duration: float = 38.0, ffmpeg_bin: str = "ffmpeg") -> Path:
    """Create a 48kHz stereo spoken-audio WAV of exact duration using Windows TTS with deterministic fallback."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    raw_tts = wav_path.with_name(f"{wav_path.stem}_tts_raw.wav")
    spoken_ok = False

    if os.name == "nt":
        script_text = (
            "Wait, watch this insane clutch play right here on the objective. "
            "No way they push through the smoke without checking that corner angle. "
            "I rotated fast, hit the clean headshot, and locked down the entire round for our squad. "
            "Stick around until the final takedown because the comeback is pure chaos!"
        )
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = -1; "
            f"$s.SetOutputToWaveFile('{str(raw_tts).replace("'", "''")}'); "
            f"$s.Speak('{script_text.replace("'", "''")}'); "
            "$s.Dispose();"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        spoken_ok = proc.returncode == 0 and raw_tts.is_file() and raw_tts.stat().st_size > 4096

    if spoken_ok:
        pad_cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_tts),
            "-af",
            f"apad=whole_dur={duration:.3f}",
            "-t",
            f"{duration:.3f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
        pad_proc = subprocess.run(pad_cmd, capture_output=True, text=True, check=False, timeout=30)
        raw_tts.unlink(missing_ok=True)
        if pad_proc.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 4096:
            return wav_path

    raw_tts.unlink(missing_ok=True)
    _generate_fallback_speech_wav(wav_path, duration=duration)
    return wav_path


def create_smoke_video(
    output_mp4: Path,
    duration: float = 38.0,
    fps: int = 30,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Generate a >=35s 1280x720 MP4 with corner facecam, moving gameplay, speech audio, and sidecar metadata."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_avi = output_mp4.with_suffix(".raw.avi")
    speech_wav = output_mp4.with_suffix(".speech.wav")

    w, h = 1280, 720
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for '{raw_avi}'.")

    total_frames = int(round(duration * fps))
    try:
        for idx in range(total_frames):
            t_sec = idx / float(fps)
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[:, :] = (24, 34, 54)

            # Subtle arena grid background
            for gx in range(0, w, 80):
                cv2.line(frame, (gx, 0), (gx, h), (34, 48, 72), 1)
            for gy in range(0, h, 80):
                cv2.line(frame, (0, gy), (w, gy), (34, 48, 72), 1)

            # Moving gameplay entities
            target_x = 640 + int(240 * math.sin(t_sec * 1.4))
            target_y = 390 + int(120 * math.cos(t_sec * 1.1))
            cv2.rectangle(frame, (target_x - 75, target_y - 45), (target_x + 75, target_y + 45), (60, 210, 130), -1)
            cv2.rectangle(frame, (target_x - 75, target_y - 45), (target_x + 75, target_y + 45), (240, 255, 245), 2)

            orb_x = 760 + int(190 * math.cos(t_sec * 2.1))
            orb_y = 260 + int(90 * math.sin(t_sec * 1.8))
            cv2.circle(frame, (orb_x, orb_y), 28, (90, 165, 255), -1)
            cv2.circle(frame, (orb_x, orb_y), 32, (255, 255, 255), 2)

            # Gameplay HUD overlay
            cv2.rectangle(frame, (400, 625), (1240, 690), (16, 20, 32), -1)
            cv2.putText(
                frame,
                f"VALORANT RANKED | SCORE {11 + int(t_sec // 5)}-10 | T={t_sec:05.2f}s",
                (420, 668),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (235, 240, 255),
                2,
            )

            # Top-left corner webcam box (320x240) with high-contrast face
            cv2.rectangle(frame, (0, 0), (320, 240), (38, 34, 42), -1)
            cv2.rectangle(frame, (2, 2), (318, 238), (220, 180, 60), 3)
            bob_x = 160 + int(4 * math.sin(t_sec * 2.0))
            bob_y = 122 + int(2 * math.cos(t_sec * 2.0))
            _draw_synthetic_face(frame, cx=bob_x, cy=bob_y, scale=1.0)
            cv2.putText(frame, "CAM", (14, 224), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 110), 2)

            writer.write(frame)
    finally:
        writer.release()

    synthesize_speech_audio(speech_wav, duration=duration, ffmpeg_bin=ffmpeg_bin)
    mux_cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(raw_avi),
        "-i",
        str(speech_wav),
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
    proc = subprocess.run(mux_cmd, capture_output=True, text=True, check=False, timeout=90)
    raw_avi.unlink(missing_ok=True)
    speech_wav.unlink(missing_ok=True)
    if proc.returncode != 0 or not output_mp4.is_file():
        raise RuntimeError(f"Failed to mux smoke video '{output_mp4}': {proc.stderr}")

    sidecar_info = output_mp4.with_suffix(".info.json")
    sidecar_info.write_text(
        json.dumps(
            {
                "title": "Insane 1v4 Clutch Highlight",
                "creator": "ApexClipper",
                "uploader": "ApexClipper",
                "game": "Valorant",
                "categories": ["Gaming", "Valorant"],
                "tags": ["valorant", "clutch", "shorts"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output_mp4


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass


def verify_ytdlp_cli_dry_run(smoke_video: Path, ytdlp_bin: str = "yt-dlp") -> dict[str, Any]:
    """Verify yt-dlp --version, command builders, and --simulate --dump-single-json CLI dry-run path."""
    ver_proc = subprocess.run([ytdlp_bin, "--version"], capture_output=True, text=True, check=False, timeout=15)
    if ver_proc.returncode != 0 or not ver_proc.stdout.strip():
        raise RuntimeError(f"yt-dlp --version failed (exit {ver_proc.returncode}): {ver_proc.stderr}")
    version = ver_proc.stdout.strip()

    ingest_cmd = build_ytdlp_audio_ingest_command("https://example.com/vod", smoke_video.parent, ytdlp_bin=ytdlp_bin)
    section_cmd = build_ytdlp_section_command(
        "https://example.com/vod", 1.0, 17.0, smoke_video.parent / "sec.mp4", ytdlp_bin=ytdlp_bin
    )
    if "-x" not in ingest_cmd or "--write-info-json" not in ingest_cmd:
        raise AssertionError(f"Unexpected yt-dlp ingest command: {ingest_cmd}")
    if "--download-sections" not in section_cmd or "--force-keyframes-at-cuts" not in section_cmd:
        raise AssertionError(f"Unexpected yt-dlp section command: {section_cmd}")

    handler = functools.partial(_QuietHandler, directory=str(smoke_video.parent))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/{smoke_video.name}"
            sim_proc = subprocess.run(
                [ytdlp_bin, "--simulate", "--dump-single-json", "--no-warnings", url],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if sim_proc.returncode != 0:
                raise RuntimeError(f"yt-dlp --simulate failed: {sim_proc.stderr or sim_proc.stdout}")
            sim_json = json.loads(sim_proc.stdout)
        finally:
            httpd.shutdown()
            thread.join(timeout=3)

    return {
        "ytdlp_version": version,
        "simulated_extractor": sim_json.get("extractor"),
        "simulated_ext": sim_json.get("ext"),
        "ingest_cmd_flags_ok": True,
        "section_cmd_flags_ok": True,
    }


def probe_rendered_mp4(
    mp4_path: Path,
    *,
    min_duration: float = 35.0,
    max_duration: float = 120.0,
    max_av_duration_delta: float = 0.15,
    max_av_start_delta: float = 0.10,
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Run ffprobe on a rendered vertical MP4 and enforce resolution, codecs, duration, and A/V sync."""
    if not mp4_path.is_file():
        raise FileNotFoundError(f"Rendered MP4 missing: {mp4_path}")

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,codec_name,width,height,start_time,duration,r_frame_rate",
        "-of",
        "json",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on '{mp4_path}': {proc.stderr}")

    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video_stream is None:
        raise AssertionError(f"Missing video stream in {mp4_path}")
    if audio_stream is None:
        raise AssertionError(f"Missing audio stream in {mp4_path}")

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    video_codec = str(video_stream.get("codec_name") or "")
    audio_codec = str(audio_stream.get("codec_name") or "")
    format_duration = float(fmt.get("duration") or 0.0)
    video_duration = float(video_stream.get("duration") or format_duration or 0.0)
    audio_duration = float(audio_stream.get("duration") or format_duration or 0.0)
    video_start = float(video_stream.get("start_time") or 0.0)
    audio_start = float(audio_stream.get("start_time") or 0.0)

    av_duration_delta = abs(video_duration - audio_duration)
    av_start_delta = abs(video_start - audio_start)

    if (width, height) != (1080, 1920):
        raise AssertionError(f"Expected 1080x1920, got {width}x{height} in {mp4_path}")
    if video_codec != "h264":
        raise AssertionError(f"Expected video codec 'h264', got '{video_codec}'")
    if audio_codec != "aac":
        raise AssertionError(f"Expected audio codec 'aac', got '{audio_codec}'")
    if not (min_duration <= video_duration <= max_duration):
        raise AssertionError(f"Video duration {video_duration:.3f}s outside [{min_duration}, {max_duration}]")
    if not (min_duration <= audio_duration <= max_duration):
        raise AssertionError(f"Audio duration {audio_duration:.3f}s outside [{min_duration}, {max_duration}]")
    if format_duration > max_duration:
        raise AssertionError(f"Format duration {format_duration:.3f}s exceeds {max_duration}s")
    if av_duration_delta > max_av_duration_delta:
        raise AssertionError(f"A/V duration delta {av_duration_delta:.4f}s > {max_av_duration_delta}s")
    if av_start_delta > max_av_start_delta:
        raise AssertionError(f"A/V start PTS delta {av_start_delta:.4f}s > {max_av_start_delta}s")

    return {
        "path": str(mp4_path),
        "width": width,
        "height": height,
        "video_codec": video_codec,
        "audio_codec": audio_codec,
        "format_duration": round(format_duration, 4),
        "video_duration": round(video_duration, 4),
        "audio_duration": round(audio_duration, 4),
        "video_start_time": round(video_start, 4),
        "audio_start_time": round(audio_start, 4),
        "av_duration_delta": round(av_duration_delta, 4),
        "av_start_delta": round(av_start_delta, 4),
        "r_frame_rate": video_stream.get("r_frame_rate"),
    }


def _wait_for_server(base_url: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    with httpx.Client(base_url=base_url, timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = client.get("/api/health")
                if resp.status_code == 200:
                    return resp.json()
            except Exception as exc:
                last_err = exc
            time.sleep(0.25)
    raise RuntimeError(f"Live FastAPI server did not become healthy at {base_url}: {last_err}")


def run_fastapi_e2e_pipeline(
    smoke_video: Path,
    work_dir: Path,
    *,
    prefer_qsv: bool = True,
    preview_dir: Path | None = None,
    poll_timeout: float = 150.0,
) -> dict[str, Any]:
    """Start uvicorn on an ephemeral localhost port and verify the full DRY_RUN pipeline end-to-end."""
    work_dir.mkdir(parents=True, exist_ok=True)
    data_dir = work_dir / "data"
    output_dir = work_dir / "output"
    temp_dir = work_dir / "temp"
    db_path = data_dir / "opus.db"

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "true",
            "PREFER_QSV": "true" if prefer_qsv else "false",
            "GROQ_API_KEY": "",
            "GEMINI_API_KEY": "",
            "ZERNIO_API_KEY": "",
            "ZERNIO_API_KEY_2": "",
            "DATA_DIR": str(data_dir),
            "OUTPUT_DIR": str(output_dir),
            "TEMP_DIR": str(temp_dir),
            "SQLITE_DB_PATH": str(db_path),
        }
    )

    log_file_path = work_dir / "uvicorn.log"
    log_handle = log_file_path.open("w", encoding="utf-8")
    server_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        health = _wait_for_server(base_url)
        if health.get("dry_run") is not True:
            raise AssertionError(f"Expected health.dry_run=True, got {health}")

        with httpx.Client(base_url=base_url, timeout=15.0) as client:
            cfg = client.get("/api/config")
            cfg.raise_for_status()
            cfg_data = cfg.json()
            if cfg_data.get("dry_run") is not True:
                raise AssertionError(f"Expected config.dry_run=True, got {cfg_data}")

            with smoke_video.open("rb") as fh:
                upload_resp = client.post(
                    "/api/upload",
                    files={"file": (smoke_video.name, fh, "video/mp4")},
                )
            if upload_resp.status_code != 200:
                raise AssertionError(f"POST /api/upload failed ({upload_resp.status_code}): {upload_resp.text}")
            uploaded_source = upload_resp.json()["source"]
            uploaded_path = Path(uploaded_source)
            for src_sidecar, dst_sidecar in (
                (Path(f"{smoke_video}.info.json"), Path(f"{uploaded_path}.info.json")),
                (smoke_video.with_suffix(".info.json"), uploaded_path.with_suffix(".info.json")),
            ):
                if src_sidecar.is_file():
                    dst_sidecar.write_text(src_sidecar.read_text(encoding="utf-8"), encoding="utf-8")

            submit_resp = client.post(
                "/api/jobs",
                json={
                    "source": uploaded_source,
                    "max_clips": 1,
                    "dry_run": True,
                    "prefer_qsv": prefer_qsv,
                },
            )
            if submit_resp.status_code != 202:
                raise AssertionError(f"POST /api/jobs failed ({submit_resp.status_code}): {submit_resp.text}")
            job_id = submit_resp.json()["job_id"]

            deadline = time.monotonic() + poll_timeout
            job_data: dict[str, Any] = {}
            while time.monotonic() < deadline:
                poll_resp = client.get(f"/api/jobs/{job_id}")
                poll_resp.raise_for_status()
                job_data = poll_resp.json()
                if job_data["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Pipeline job {job_id} timed out after {poll_timeout}s: {job_data}")

            if job_data.get("status") != "completed":
                raise AssertionError(
                    f"Pipeline job {job_id} failed: error={job_data.get('error')} logs={job_data.get('logs')}"
                )

            rendered_clips = job_data.get("rendered_clips") or []
            if not rendered_clips:
                raise AssertionError(f"No rendered clips returned for job {job_id}")

            clips_resp = client.get("/api/clips")
            clips_resp.raise_for_status()
            clips_list = clips_resp.json()
            if not clips_list:
                raise AssertionError("/api/clips returned empty list after job completion")

            clip_card = next((c for c in clips_list if c["job_id"] == job_id), clips_list[0])
            if clip_card.get("creator") != "ApexClipper" or clip_card.get("game") != "Valorant":
                raise AssertionError(f"Unexpected clip metadata: {clip_card}")

            video_resp = client.get(clip_card["video_url"])
            if video_resp.status_code != 200 or len(video_resp.content) < 10_000:
                raise AssertionError(f"Video asset check failed ({video_resp.status_code}): {clip_card['video_url']}")

            queue_resp = client.get("/api/queue")
            queue_resp.raise_for_status()
            queue_items = queue_resp.json()
            if not queue_items:
                raise AssertionError("/api/queue is empty after completed job")
            if any(item["dry_run"] is not True for item in queue_items):
                raise AssertionError(f"Expected dry_run=True in SQLite queue: {queue_items}")

            proc_resp = client.post("/api/queue/process", json={"max_items": 10, "dry_run": True})
            proc_resp.raise_for_status()
            proc_data = proc_resp.json()
            if proc_data["count"] < 1 or proc_data["dry_run"] is not True:
                raise AssertionError(f"Unexpected /api/queue/process response: {proc_data}")
            if proc_data["processed"][0]["status"] != "dry_run":
                raise AssertionError(f"Expected processed status 'dry_run', got {proc_data}")

        rendered_metrics: list[dict[str, Any]] = []
        extracted_previews: list[str] = []
        target_preview_dir = preview_dir or (work_dir / "extracted_previews")
        target_preview_dir.mkdir(parents=True, exist_ok=True)

        for idx, rendered in enumerate(rendered_clips, start=1):
            mp4_path = Path(rendered["output_path"])
            metrics = probe_rendered_mp4(mp4_path, min_duration=35.0, max_duration=120.0)
            metrics["encoder_used"] = rendered["encoder_used"]
            metrics["framing_mode"] = rendered["framing_mode"]
            ass_file = Path(rendered["ass_path"]) if rendered.get("ass_path") else None
            ass_dialogues = 0
            if ass_file and ass_file.is_file():
                ass_dialogues = sum(
                    1 for line in ass_file.read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue:")
                )
            if ass_dialogues < 20:
                raise AssertionError(
                    f"Expected flowing multi-word ASS captions, got only {ass_dialogues} Dialogue lines"
                )
            metrics["ass_dialogue_count"] = ass_dialogues
            rendered_metrics.append(metrics)

            clip_prev_dir = target_preview_dir if len(rendered_clips) == 1 else (target_preview_dir / f"clip_{idx}")
            clip_prev_dir.mkdir(parents=True, exist_ok=True)
            frames = extract_preview_frames(mp4_path, clip_prev_dir, count=3)
            if len(frames) < 3:
                raise AssertionError(f"Expected at least 3 preview frames, got {len(frames)}")
            for frame_path in frames:
                if not frame_path.is_file() or frame_path.stat().st_size < 1000:
                    raise AssertionError(f"Invalid preview frame generated: {frame_path}")
                extracted_previews.append(str(frame_path.resolve()))

        return {
            "base_url": base_url,
            "health": health,
            "job_id": job_id,
            "warnings": job_data.get("warnings") or [],
            "qsv_probed": probe_qsv_support(),
            "rendered_metrics": rendered_metrics,
            "preview_frames": extracted_previews,
            "queue_processed": proc_data,
            "db_path": str(db_path),
        }
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait(timeout=5)
        log_handle.close()


def run_all_checks(
    output_root: Path | None = None,
    preview_dir: Path | None = None,
    prefer_qsv: bool = True,
) -> dict[str, Any]:
    """Execute synthetic fixture creation, yt-dlp CLI dry-run, FastAPI E2E pipeline, and ffprobe verification."""
    cleanup_dir: tempfile.TemporaryDirectory[str] | None = None
    if output_root is None:
        cleanup_dir = tempfile.TemporaryDirectory(prefix="opus_e2e_")
        root = Path(cleanup_dir.name)
    else:
        root = output_root
        root.mkdir(parents=True, exist_ok=True)

    try:
        smoke_video = root / "smoke_input_38s.mp4"
        create_smoke_video(smoke_video, duration=38.0, fps=30)
        ytdlp_report = verify_ytdlp_cli_dry_run(smoke_video)
        e2e_report = run_fastapi_e2e_pipeline(
            smoke_video,
            root / "runtime",
            prefer_qsv=prefer_qsv,
            preview_dir=preview_dir or (root / "previews"),
        )
        return {
            "status": "passed",
            "smoke_video": str(smoke_video),
            "ytdlp": ytdlp_report,
            "pipeline": e2e_report,
        }
    finally:
        if cleanup_dir is not None and preview_dir is not None:
            # Preview PNGs already written directly to preview_dir before temp cleanup.
            shutil.rmtree(cleanup_dir.name, ignore_errors=True)
        elif cleanup_dir is not None:
            cleanup_dir.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Clipper Coom clipping pipeline end-to-end in DRY_RUN mode."
    )
    parser.add_argument(
        "--output-root", type=Path, default=None, help="Directory for smoke fixture & server artifacts."
    )
    parser.add_argument(
        "--preview-dir", type=Path, default=None, help="Directory to store extracted preview PNG frames."
    )
    parser.add_argument("--no-qsv", action="store_true", help="Disable PREFER_QSV during verification.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    report = run_all_checks(
        output_root=args.output_root,
        preview_dir=args.preview_dir,
        prefer_qsv=not args.no_qsv,
    )
    rendered_json = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered_json, encoding="utf-8")
    print(rendered_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
