"""Exact-section clip downloader for remote URLs (yt-dlp) and local videos (ffmpeg)."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.pipeline.ingest import is_remote_url, run_subprocess


class ClipDownloadError(RuntimeError):
    """Raised when downloading or slicing a clip section fails."""


_YTDLP_MP4_FORMAT = (
    "bv*[vcodec^=avc1][ext=mp4]+ba[acodec^=mp4a]/"
    "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"
)


def build_ytdlp_section_command(
    source: str,
    start: float,
    end: float,
    output_path: Path,
    ytdlp_bin: str = "yt-dlp",
) -> list[str]:
    """Build a yt-dlp command that downloads only the requested clip section in MP4/H264+AAC."""
    section_spec = f"*{start:.2f}-{end:.2f}"
    return [
        ytdlp_bin,
        "--no-playlist",
        "--download-sections",
        section_spec,
        "--force-keyframes-at-cuts",
        "-f",
        _YTDLP_MP4_FORMAT,
        "--merge-output-format",
        "mp4",
        "--force-overwrites",
        "-o",
        str(output_path),
        source,
    ]


def build_ffmpeg_section_command(
    source_path: Path,
    start: float,
    end: float,
    output_path: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build an accurate FFmpeg section-slice command preserving CFR video and 48kHz stereo AAC."""
    duration = max(0.01, end - start)
    return [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source_path),
        "-t",
        f"{duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def download_clip_section(
    source: str,
    start: float,
    end: float,
    output_path: Path,
    *,
    ytdlp_bin: str = "yt-dlp",
    ffmpeg_bin: str = "ffmpeg",
    settings: Settings | None = None,
) -> Path:
    """Download or slice a `[start, end]` clip section to *output_path*."""
    cleaned_source = source.strip()
    if not cleaned_source:
        raise ClipDownloadError("Source must not be empty.")
    if start < 0 or end <= start:
        raise ClipDownloadError(f"Invalid clip section range: start={start}, end={end}.")

    if settings is not None:
        ytdlp_bin = settings.YTDLP_BIN
        ffmpeg_bin = settings.FFMPEG_BIN

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if is_remote_url(cleaned_source):
        cmd = build_ytdlp_section_command(
            source=cleaned_source,
            start=start,
            end=end,
            output_path=output_path,
            ytdlp_bin=ytdlp_bin,
        )
        run_subprocess(cmd, ClipDownloadError, "yt-dlp download section", timeout=300.0)
        if output_path.is_file() and output_path.stat().st_size > 0:
            return output_path

        stem_matches = [
            candidate
            for candidate in sorted(output_path.parent.glob(f"{output_path.stem}*"))
            if candidate.is_file() and candidate.stat().st_size > 0
        ]
        if stem_matches:
            stem_matches[0].replace(output_path)
            return output_path
        raise ClipDownloadError(f"yt-dlp completed but '{output_path}' was not created.")

    source_path = Path(cleaned_source)
    if not source_path.is_file():
        raise ClipDownloadError(f"Local source video not found: '{cleaned_source}'.")

    cmd = build_ffmpeg_section_command(
        source_path=source_path,
        start=start,
        end=end,
        output_path=output_path,
        ffmpeg_bin=ffmpeg_bin,
    )
    run_subprocess(cmd, ClipDownloadError, f"ffmpeg slice '{source_path.name}'", timeout=300.0)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise ClipDownloadError(f"ffmpeg failed to create output clip at '{output_path}'.")
    return output_path
