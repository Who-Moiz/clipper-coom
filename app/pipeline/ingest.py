"""Audio and YouTube subtitle ingestion and metadata extraction for remote URLs and local media."""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from pydantic import BaseModel, Field

from app.config import Settings
from app.models import TranscriptResult
from app.pipeline.subtitles import parse_transcript_snippets, parse_youtube_subtitles

logger = logging.getLogger(__name__)


class AudioIngestError(RuntimeError):
    """Raised when media ingestion or metadata probing fails."""


class AudioIngestResult(BaseModel):
    """Normalized result returned by :func:`ingest_audio`."""

    source: str
    is_remote: bool
    audio_path: Path | None = None
    duration: float
    title: str = ""
    creator: str | None = None
    game: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    info_json_path: Path | None = None
    subtitle_path: Path | None = None
    transcript: TranscriptResult | None = None
    transcript_source: Literal["audio", "youtube_subtitles"] = "audio"
    subtitle_fallback_reason: str | None = None


_AUDIO_EXTENSIONS = (".mp3", ".m4a", ".wav", ".opus", ".ogg", ".flac", ".aac", ".webm")
_GENERIC_CATEGORIES = {"gaming", "entertainment", "people & blogs", "film & animation", "education"}

_KNOWN_GAME_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:gta\s*(?:6|vi)|grand\s+theft\s+auto\s*(?:6|vi))\b", re.IGNORECASE), "GTA 6"),
    (re.compile(r"\b(?:gta\s*(?:5|v)|gta\s*online|grand\s+theft\s+auto\s*(?:5|v))\b", re.IGNORECASE), "GTA 5"),
    (re.compile(r"\bgrand\s+theft\s+auto\b|\bgta\b", re.IGNORECASE), "GTA"),
    (re.compile(r"\bvalorant\b", re.IGNORECASE), "Valorant"),
    (re.compile(r"\bfortnite\b", re.IGNORECASE), "Fortnite"),
    (re.compile(r"\bminecraft\b", re.IGNORECASE), "Minecraft"),
    (re.compile(r"\b(?:counter[-\s]?strike\s*2|cs2|cs:go|csgo)\b", re.IGNORECASE), "Counter-Strike 2"),
    (re.compile(r"\bapex\s+legends\b", re.IGNORECASE), "Apex Legends"),
    (re.compile(r"\b(?:call\s+of\s+duty|warzone|black\s+ops\s*6|mw3|mwiii)\b", re.IGNORECASE), "Call of Duty"),
    (re.compile(r"\bleague\s+of\s+legends\b", re.IGNORECASE), "League of Legends"),
    (re.compile(r"\belden\s+ring\b", re.IGNORECASE), "Elden Ring"),
    (re.compile(r"\broblox\b", re.IGNORECASE), "Roblox"),
    (re.compile(r"\brocket\s+league\b", re.IGNORECASE), "Rocket League"),
    (re.compile(r"\boverwatch(?:\s*2)?\b", re.IGNORECASE), "Overwatch 2"),
    (re.compile(r"\bmarvel\s+rivals\b", re.IGNORECASE), "Marvel Rivals"),
    (re.compile(r"\b(?:ea\s*fc\s*\d+|fifa\s*\d*)\b", re.IGNORECASE), "EA FC"),
    (re.compile(r"\bpubg\b", re.IGNORECASE), "PUBG"),
    (re.compile(r"\b(?:rainbow\s+six(?:\s+siege)?|r6\s+siege)\b", re.IGNORECASE), "Rainbow Six Siege"),
    (re.compile(r"\bamong\s+us\b", re.IGNORECASE), "Among Us"),
    (re.compile(r"\bescape\s+from\s+tarkov\b|\btarkov\b", re.IGNORECASE), "Escape from Tarkov"),
    (re.compile(r"\bhelldivers\s*2\b", re.IGNORECASE), "Helldivers 2"),
    (re.compile(r"\bblack\s+myth[:\s]+wukong\b", re.IGNORECASE), "Black Myth: Wukong"),
    (re.compile(r"\bcyberpunk\s*2077\b", re.IGNORECASE), "Cyberpunk 2077"),
    (re.compile(r"\b(?:red\s+dead\s+redemption\s*2|rdr2)\b", re.IGNORECASE), "Red Dead Redemption 2"),
    (re.compile(r"\bpalworld\b", re.IGNORECASE), "Palworld"),
    (re.compile(r"\bbaldur'?s\s+gate\s*3\b", re.IGNORECASE), "Baldur's Gate 3"),
    (re.compile(r"\bhollow\s+knight\b|\bsilksong\b", re.IGNORECASE), "Hollow Knight"),
    (re.compile(r"\bgeometry\s+dash\b", re.IGNORECASE), "Geometry Dash"),
    (re.compile(r"\bdead\s+by\s+daylight\b", re.IGNORECASE), "Dead by Daylight"),
    (re.compile(r"\bphasmophobia\b", re.IGNORECASE), "Phasmophobia"),
    (re.compile(r"\blethal\s+company\b", re.IGNORECASE), "Lethal Company"),
    (re.compile(r"\bschedule\s*i\b|\bschedule\s*1\b", re.IGNORECASE), "Schedule I"),
    (re.compile(r"\btekken\s*8\b", re.IGNORECASE), "Tekken 8"),
    (re.compile(r"\bstreet\s+fighter\s*6\b", re.IGNORECASE), "Street Fighter 6"),
    (re.compile(r"\bmortal\s+kombat\b", re.IGNORECASE), "Mortal Kombat"),
    (re.compile(r"\bpok[eé]mon\b", re.IGNORECASE), "Pokemon"),
    (re.compile(r"\bzelda\b", re.IGNORECASE), "The Legend of Zelda"),
    (re.compile(r"\bsuper\s+mario\b|\bmario\s+kart\b", re.IGNORECASE), "Super Mario"),
    (re.compile(r"\brust\b", re.IGNORECASE), "Rust"),
)


def is_remote_url(source: str) -> bool:
    """Return True if *source* is an HTTP(S) URL rather than a local filesystem path."""
    parsed = urlparse(source.strip())
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def is_youtube_url(source: str) -> bool:
    """Return True if *source* points to YouTube (youtube.com or youtu.be)."""
    if not is_remote_url(source):
        return False
    host = (urlparse(source.strip()).hostname or "").lower()
    return host == "youtu.be" or host == "youtube.com" or host.endswith(".youtube.com")


def extract_youtube_video_id(source: str) -> str | None:
    """Extract the 11-char/slug YouTube video ID from watch, live, shorts, embed, or youtu.be URLs."""
    if not is_youtube_url(source):
        return None
    parsed = urlparse(source.strip())
    host = (parsed.hostname or "").lower()
    path_parts = [part for part in parsed.path.split("/") if part]

    if host == "youtu.be" and path_parts:
        return path_parts[0]

    query_v = parse_qs(parsed.query).get("v")
    if query_v and query_v[0].strip():
        return query_v[0].strip()

    if len(path_parts) >= 2 and path_parts[0] in {"live", "shorts", "embed", "v"}:
        return path_parts[1]
    return None


_IGNORED_QUERY_PARAMS = frozenset(
    {"si", "feature", "pp", "ab_channel", "t", "start", "utm_source", "utm_medium", "utm_campaign"}
)


def canonical_source_key(source: str) -> str:
    """Return a stable canonical identifier for a video URL or local path across tracking params."""
    cleaned = (source or "").strip()
    if not cleaned:
        return ""

    yt_id = extract_youtube_video_id(cleaned)
    if yt_id:
        return f"yt:{yt_id}"

    if is_remote_url(cleaned):
        parsed = urlparse(cleaned)
        scheme = parsed.scheme.lower()
        netloc = parsed.netloc.lower()
        path = parsed.path.rstrip("/") or "/"
        qs = parse_qs(parsed.query, keep_blank_values=False)
        filtered_items: list[tuple[str, str]] = []
        for k in sorted(qs.keys()):
            if k.lower() in _IGNORED_QUERY_PARAMS or k.lower().startswith("utm_"):
                continue
            for v in sorted(qs[k]):
                filtered_items.append((k, v))
        normalized_query = urlencode(filtered_items)
        return f"url:{urlunparse((scheme, netloc, path, '', normalized_query, ''))}"

    try:
        resolved = str(Path(cleaned).resolve())
    except OSError:
        resolved = cleaned
    return f"file:{resolved.lower()}"


_ORIG_SUBPROCESS_RUN = subprocess.run


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate *proc* and any descendant processes (e.g., yt-dlp -> ffmpeg) cleanly."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                text=True,
                check=False,
                timeout=10.0,
            )
        elif hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception as exc:
        logger.debug("Process-tree kill fallback for PID %s: %s", getattr(proc, "pid", "?"), exc)
    try:
        if proc.poll() is None:
            proc.kill()
    except Exception:
        pass
    try:
        proc.communicate(timeout=5.0)
    except Exception:
        pass


def run_subprocess(
    cmd: list[str],
    error_cls: type[RuntimeError],
    action: str,
    *,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an external CLI command cleanly with tree termination on timeout."""
    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "check": False,
        }
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            proc_res = subprocess.run(cmd, **kwargs)
        except subprocess.TimeoutExpired as exc:
            raise error_cls(f"{action} timed out after {timeout}s.") from exc
        except FileNotFoundError as exc:
            raise error_cls(f"{action} failed: executable '{cmd[0]}' not found.") from exc
        except OSError as exc:
            cmd_len = sum(len(str(arg)) + 1 for arg in cmd)
            winerr = getattr(exc, "winerror", None)
            diag = f" (winerror={winerr}, cmd_len={cmd_len})" if winerr else f" (cmd_len={cmd_len})"
            raise error_cls(f"{action} failed to launch '{cmd[0]}'{diag}: {exc}") from exc
        if proc_res.returncode != 0:
            detail = (proc_res.stderr or proc_res.stdout or "").strip()
            if len(detail) > 600:
                detail = detail[-600:]
            raise error_cls(f"{action} failed (exit {proc_res.returncode}): {detail or 'no output'}")
        return proc_res

    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        create_new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if create_new_group:
            popen_kwargs["creationflags"] = create_new_group
    else:
        popen_kwargs["start_new_session"] = True

    try:
        child = subprocess.Popen(cmd, **popen_kwargs)
    except FileNotFoundError as exc:
        raise error_cls(f"{action} failed: executable '{cmd[0]}' not found.") from exc
    except OSError as exc:
        cmd_len = sum(len(str(arg)) + 1 for arg in cmd)
        winerr = getattr(exc, "winerror", None)
        diag = f" (winerror={winerr}, cmd_len={cmd_len})" if winerr else f" (cmd_len={cmd_len})"
        raise error_cls(f"{action} failed to launch '{cmd[0]}'{diag}: {exc}") from exc

    try:
        stdout, stderr = child.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _kill_process_tree(child)
        raise error_cls(f"{action} timed out after {timeout}s.") from exc
    except Exception:
        _kill_process_tree(child)
        raise

    proc = subprocess.CompletedProcess(
        args=cmd,
        returncode=int(child.returncode or 0),
        stdout=stdout or "",
        stderr=stderr or "",
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        if len(detail) > 600:
            detail = detail[-600:]
        raise error_cls(f"{action} failed (exit {proc.returncode}): {detail or 'no output'}")
    return proc


def probe_media_info(media_path: Path, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    """Return parsed JSON format and stream metadata from ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(media_path),
    ]
    proc = run_subprocess(cmd, AudioIngestError, f"ffprobe inspect '{media_path.name}'", timeout=30.0)
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise AudioIngestError(f"ffprobe returned invalid JSON for '{media_path}': {exc}") from exc
    if not isinstance(data, dict):
        raise AudioIngestError(f"Unexpected ffprobe output shape for '{media_path}'.")
    return data


def probe_audio_duration(media_path: Path, ffprobe_bin: str = "ffprobe") -> float:
    """Probe exact media duration in seconds using ffprobe."""
    info = probe_media_info(media_path, ffprobe_bin=ffprobe_bin)
    fmt = info.get("format") or {}
    raw_duration = fmt.get("duration")
    if raw_duration is not None:
        try:
            duration = float(raw_duration)
            if duration > 0:
                return duration
        except (TypeError, ValueError):
            pass

    for stream in info.get("streams") or []:
        raw_stream_dur = stream.get("duration")
        if raw_stream_dur is not None:
            try:
                duration = float(raw_stream_dur)
                if duration > 0:
                    return duration
            except (TypeError, ValueError):
                continue

    raise AudioIngestError(f"Could not determine positive duration for '{media_path}'.")


def _first_non_empty(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned:
                return cleaned
    return None


def _infer_game_from_title_or_tags(title: str, tags: list[str]) -> str | None:
    haystacks = [title, *tags]
    for text in haystacks:
        if not text:
            continue
        for pattern, canonical in _KNOWN_GAME_PATTERNS:
            if pattern.search(text):
                return canonical
    return None


def _extract_game_from_info(info: dict[str, Any], *, title: str = "", tags: list[str] | None = None) -> str | None:
    direct = _first_non_empty(
        info.get("game"),
        info.get("game_name"),
    )
    if direct and direct.lower() not in _GENERIC_CATEGORIES:
        return direct

    categories = info.get("categories")
    cleaned_cats: list[str] = []
    if isinstance(categories, list):
        cleaned_cats = [str(item).strip() for item in categories if isinstance(item, str) and item.strip()]
        specific = [item for item in cleaned_cats if item.lower() not in _GENERIC_CATEGORIES]
        if specific:
            return specific[0]

    cat_field = _first_non_empty(info.get("category") if isinstance(info.get("category"), str) else None)
    if cat_field and cat_field.lower() not in _GENERIC_CATEGORIES:
        return cat_field

    inferred = _infer_game_from_title_or_tags(
        title or _first_non_empty(info.get("title"), info.get("fulltitle")) or "",
        tags or [str(t).strip() for t in (info.get("tags") or []) if isinstance(t, str) and t.strip()],
    )
    if inferred:
        return inferred

    if direct:
        return direct
    if cat_field:
        return cat_field
    if cleaned_cats:
        return cleaned_cats[0]
    return None


def extract_media_metadata(info: dict[str, Any], fallback_title: str = "") -> dict[str, Any]:
    """Normalize creator, game, title, duration, and tags from yt-dlp or ffprobe metadata."""
    title = _first_non_empty(info.get("title"), info.get("fulltitle"), fallback_title) or ""
    creator = _first_non_empty(
        info.get("creator"),
        info.get("uploader"),
        info.get("channel"),
        info.get("artist"),
        info.get("uploader_id"),
    )
    categories = [str(c).strip() for c in (info.get("categories") or []) if isinstance(c, str) and c.strip()]
    tags = [str(t).strip() for t in (info.get("tags") or []) if isinstance(t, str) and t.strip()]
    game = _extract_game_from_info(info, title=title, tags=tags)

    raw_duration = info.get("duration")
    duration = 0.0
    if raw_duration is not None:
        try:
            duration = max(0.0, float(raw_duration))
        except (TypeError, ValueError):
            duration = 0.0

    return {
        "title": title,
        "creator": creator,
        "game": game,
        "duration": duration,
        "uploader": info.get("uploader"),
        "channel": info.get("channel"),
        "categories": categories,
        "tags": tags,
        "webpage_url": info.get("webpage_url"),
        "extractor": info.get("extractor"),
    }


def build_ytdlp_subtitle_command(
    source: str,
    work_dir: Path,
    ytdlp_bin: str = "yt-dlp",
    sub_langs: str = "en,-live_chat",
    sub_format: str = "json3/vtt",
) -> list[str]:
    """Build the yt-dlp command for Pass 1 subtitle-only ingest without triggering 429 translation storms."""
    output_template = str(work_dir / "ingest_subtitles.%(ext)s")
    return [
        ytdlp_bin,
        "--no-playlist",
        "--ignore-errors",
        "--sleep-subtitles",
        "1",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        sub_langs,
        "--sub-format",
        sub_format,
        "--skip-download",
        "--write-info-json",
        "--dump-single-json",
        "--force-overwrites",
        "-o",
        output_template,
        source,
    ]


def build_ytdlp_audio_ingest_command(
    source: str,
    work_dir: Path,
    ytdlp_bin: str = "yt-dlp",
    audio_format: str = "mp3",
) -> list[str]:
    """Build the yt-dlp command for audio-only ingest and JSON metadata capture."""
    output_template = str(work_dir / "ingest_audio.%(ext)s")
    return [
        ytdlp_bin,
        "--no-playlist",
        "-x",
        "--audio-format",
        audio_format,
        "--audio-quality",
        "0",
        "--write-info-json",
        "--no-simulate",
        "--dump-single-json",
        "--force-overwrites",
        "-o",
        output_template,
        source,
    ]


def _parse_json_from_stdout(stdout: str) -> dict[str, Any]:
    text = (stdout or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            candidate = line.strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    continue
    return {}


def _find_ingested_audio(work_dir: Path, preferred_ext: str = "mp3") -> Path | None:
    preferred = work_dir / f"ingest_audio.{preferred_ext}"
    if preferred.is_file():
        return preferred

    for ext in _AUDIO_EXTENSIONS:
        candidate = work_dir / f"ingest_audio{ext}"
        if candidate.is_file():
            return candidate

    for path in sorted(work_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in _AUDIO_EXTENSIONS:
            return path
    return None


def _find_info_json(work_dir: Path) -> Path | None:
    for name in ("ingest_audio.info.json", "ingest_subtitles.info.json"):
        preferred = work_dir / name
        if preferred.is_file():
            return preferred
    matches = sorted(work_dir.glob("*.info.json"))
    return matches[0] if matches else None


def _rank_subtitle_files(work_dir: Path) -> list[Path]:
    candidates = [
        p
        for p in sorted(work_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".json3", ".vtt"} and p.stat().st_size > 0
    ]

    def _sort_key(path: Path) -> tuple[int, int, str]:
        ext_prio = 0 if path.suffix.lower() == ".json3" else 1
        lower = path.name.lower()
        if ".en." in lower:
            lang_prio = 0
        elif ".en-orig." in lower:
            lang_prio = 1
        else:
            lang_prio = 2
        return (ext_prio, lang_prio, lower)

    return sorted(candidates, key=_sort_key)


def _load_info_dict(work_dir: Path, stdout: str) -> tuple[dict[str, Any], Path | None]:
    info_json_path = _find_info_json(work_dir)
    raw_info: dict[str, Any] = {}
    if info_json_path is not None:
        try:
            loaded = json.loads(info_json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw_info = loaded
        except (OSError, json.JSONDecodeError):
            raw_info = {}
    if not raw_info:
        raw_info = _parse_json_from_stdout(stdout)
    return raw_info, info_json_path


def _fetch_youtube_metadata_quick(
    source: str,
    work_dir: Path,
    ytdlp_bin: str,
) -> tuple[dict[str, Any], Path | None]:
    cmd = [
        ytdlp_bin,
        "--no-playlist",
        "--ignore-errors",
        "--skip-download",
        "--write-info-json",
        "--dump-single-json",
        "--force-overwrites",
        "-o",
        str(work_dir / "ingest_subtitles.%(ext)s"),
        source,
    ]
    try:
        proc = run_subprocess(cmd, AudioIngestError, "yt-dlp metadata probe", timeout=20.0)
        return _load_info_dict(work_dir, proc.stdout)
    except AudioIngestError:
        return _load_info_dict(work_dir, "")


def _try_ingest_youtube_subtitles(
    source: str,
    work_dir: Path,
    ytdlp_bin: str,
    sub_langs: str,
) -> tuple[AudioIngestResult | None, str | None, dict[str, Any], Path | None]:
    cmd = build_ytdlp_subtitle_command(
        source=source,
        work_dir=work_dir,
        ytdlp_bin=ytdlp_bin,
        sub_langs=sub_langs,
    )
    stdout_text = ""
    ytdlp_error: str | None = None
    try:
        proc = run_subprocess(cmd, AudioIngestError, "yt-dlp subtitle ingest", timeout=60.0)
        stdout_text = proc.stdout
    except AudioIngestError as exc:
        ytdlp_error = str(exc)
        logger.warning("yt-dlp subtitle command returned non-fatal/error status (%s); checking disk files.", exc)

    raw_info, info_json_path = _load_info_dict(work_dir, stdout_text)
    subtitle_files = _rank_subtitle_files(work_dir)
    if not subtitle_files:
        return None, ytdlp_error or "yt-dlp wrote no .json3 or .vtt subtitle files", raw_info, info_json_path

    normalized = extract_media_metadata(raw_info, fallback_title=work_dir.name)
    meta_duration = float(normalized.get("duration") or 0.0)

    parse_error: str | None = None
    for sub_path in subtitle_files:
        lang = "en"
        parts = sub_path.stem.split(".")
        if len(parts) >= 2 and parts[-1]:
            lang = parts[-1]
        try:
            transcript = parse_youtube_subtitles(
                sub_path,
                language=lang,
                total_duration=meta_duration if meta_duration > 0 else None,
            )
        except Exception as exc:
            parse_error = f"{sub_path.name}: {exc}"
            continue

        if not transcript.segments and not transcript.words:
            parse_error = f"{sub_path.name}: empty subtitle tracks"
            continue

        duration = meta_duration if meta_duration > 0 else transcript.duration
        normalized["duration"] = duration
        normalized["source"] = source
        normalized["is_remote"] = True
        normalized["subtitle_file"] = str(sub_path)
        normalized["transcript_source"] = "youtube_subtitles"

        return (
            AudioIngestResult(
                source=source,
                is_remote=True,
                audio_path=None,
                duration=duration,
                title=normalized["title"],
                creator=normalized["creator"],
                game=normalized["game"],
                metadata=normalized,
                info_json_path=info_json_path,
                subtitle_path=sub_path,
                transcript=transcript,
                transcript_source="youtube_subtitles",
            ),
            None,
            raw_info,
            info_json_path,
        )

    return None, parse_error or ytdlp_error or "subtitle parsing yielded no segments", raw_info, info_json_path


def _try_ingest_youtube_transcript_api(
    source: str,
    work_dir: Path,
    ytdlp_bin: str,
    raw_info: dict[str, Any],
    info_json_path: Path | None,
) -> tuple[AudioIngestResult | None, str | None]:
    video_id = extract_youtube_video_id(source)
    if not video_id:
        return None, "could not extract YouTube video_id from URL"

    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:
        return None, f"youtube-transcript-api unavailable: {exc}"

    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
    except Exception as exc:
        return None, f"youtube-transcript-api failed ({type(exc).__name__}: {exc})"

    if not raw_info:
        raw_info, fetched_info_path = _fetch_youtube_metadata_quick(source, work_dir, ytdlp_bin)
        info_json_path = info_json_path or fetched_info_path

    normalized = extract_media_metadata(raw_info, fallback_title=video_id)
    meta_duration = float(normalized.get("duration") or 0.0)
    transcript = parse_transcript_snippets(
        fetched,
        language="en",
        total_duration=meta_duration if meta_duration > 0 else None,
    )
    if not transcript.segments and not transcript.words:
        return None, "youtube-transcript-api returned empty transcript snippets"

    duration = meta_duration if meta_duration > 0 else transcript.duration
    normalized["duration"] = duration
    normalized["source"] = source
    normalized["is_remote"] = True
    normalized["transcript_source"] = "youtube_subtitles"
    normalized["subtitle_provider"] = "youtube-transcript-api"

    return (
        AudioIngestResult(
            source=source,
            is_remote=True,
            audio_path=None,
            duration=duration,
            title=normalized["title"],
            creator=normalized["creator"],
            game=normalized["game"],
            metadata=normalized,
            info_json_path=info_json_path,
            subtitle_path=None,
            transcript=transcript,
            transcript_source="youtube_subtitles",
        ),
        None,
    )


def _ingest_remote(
    source: str,
    work_dir: Path,
    ytdlp_bin: str,
    ffprobe_bin: str,
    audio_format: str = "mp3",
    sub_langs: str = "en,-live_chat",
    prefer_subtitles: bool = True,
) -> AudioIngestResult:
    subtitle_fallback_reason: str | None = None
    if prefer_subtitles and is_youtube_url(source):
        sub_res, ytdlp_err, raw_info, info_json_path = _try_ingest_youtube_subtitles(
            source=source,
            work_dir=work_dir,
            ytdlp_bin=ytdlp_bin,
            sub_langs=sub_langs,
        )
        if sub_res is not None:
            return sub_res

        api_res, api_err = _try_ingest_youtube_transcript_api(
            source=source,
            work_dir=work_dir,
            ytdlp_bin=ytdlp_bin,
            raw_info=raw_info,
            info_json_path=info_json_path,
        )
        if api_res is not None:
            return api_res

        subtitle_fallback_reason = f"yt-dlp: {ytdlp_err}; youtube-transcript-api: {api_err}"
        logger.warning(
            "YouTube subtitle ingest failed (%s); falling back to full audio download for '%s'.",
            subtitle_fallback_reason,
            source,
        )

    cmd = build_ytdlp_audio_ingest_command(
        source=source,
        work_dir=work_dir,
        ytdlp_bin=ytdlp_bin,
        audio_format=audio_format,
    )
    proc = run_subprocess(cmd, AudioIngestError, "yt-dlp audio ingest", timeout=900.0)

    raw_info, info_json_path = _load_info_dict(work_dir, proc.stdout)

    audio_path = _find_ingested_audio(work_dir, preferred_ext=audio_format)
    if audio_path is None:
        requested = raw_info.get("requested_downloads") or []
        if isinstance(requested, list):
            for item in requested:
                if isinstance(item, dict) and item.get("filepath"):
                    candidate = Path(str(item["filepath"]))
                    if candidate.is_file():
                        audio_path = candidate
                        break
    if audio_path is None:
        raise AudioIngestError(f"yt-dlp completed but no extracted audio file was found in '{work_dir}'.")

    normalized = extract_media_metadata(raw_info, fallback_title=audio_path.stem)
    duration = normalized["duration"]
    if duration <= 0:
        duration = probe_audio_duration(audio_path, ffprobe_bin=ffprobe_bin)
        normalized["duration"] = duration
    normalized["source"] = source
    normalized["is_remote"] = True
    normalized["transcript_source"] = "audio"
    if subtitle_fallback_reason:
        normalized["subtitle_fallback_reason"] = subtitle_fallback_reason

    return AudioIngestResult(
        source=source,
        is_remote=True,
        audio_path=audio_path,
        duration=duration,
        title=normalized["title"],
        creator=normalized["creator"],
        game=normalized["game"],
        metadata=normalized,
        info_json_path=info_json_path,
        transcript_source="audio",
        subtitle_fallback_reason=subtitle_fallback_reason,
    )


def _load_local_sidecar_info(source_path: Path) -> tuple[dict[str, Any], Path | None]:
    candidates = [
        source_path.with_suffix(".info.json"),
        Path(f"{source_path}.info.json"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            try:
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded, candidate
            except (OSError, json.JSONDecodeError):
                continue
    return {}, None


def _ingest_local(
    source: str,
    work_dir: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
) -> AudioIngestResult:
    source_path = Path(source)
    if not source_path.is_file():
        raise AudioIngestError(f"Local media file not found: '{source}'.")

    probe = probe_media_info(source_path, ffprobe_bin=ffprobe_bin)
    streams = probe.get("streams") or []
    has_audio = any(stream.get("codec_type") == "audio" for stream in streams if isinstance(stream, dict))
    if not has_audio:
        raise AudioIngestError(f"Local media file '{source}' contains no audio stream.")

    audio_path = work_dir / "ingest_audio.mp3"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        "64k",
        str(audio_path),
    ]
    run_subprocess(cmd, AudioIngestError, f"ffmpeg audio extract from '{source_path.name}'", timeout=900.0)
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        raise AudioIngestError(f"ffmpeg did not produce a valid audio file at '{audio_path}'.")

    duration = probe_audio_duration(audio_path, ffprobe_bin=ffprobe_bin)

    raw_info, sidecar_path = _load_local_sidecar_info(source_path)
    format_tags = (probe.get("format") or {}).get("tags") or {}
    merged_info: dict[str, Any] = {
        "title": format_tags.get("title") or source_path.stem,
        "creator": format_tags.get("artist") or format_tags.get("album_artist"),
        "game": format_tags.get("game") or format_tags.get("genre"),
        "duration": duration,
        **raw_info,
    }
    normalized = extract_media_metadata(merged_info, fallback_title=source_path.stem)
    normalized["duration"] = duration
    normalized["source"] = str(source_path)
    normalized["is_remote"] = False
    normalized["transcript_source"] = "audio"

    return AudioIngestResult(
        source=str(source_path),
        is_remote=False,
        audio_path=audio_path,
        duration=duration,
        title=normalized["title"],
        creator=normalized["creator"],
        game=normalized["game"],
        metadata=normalized,
        info_json_path=sidecar_path,
        transcript_source="audio",
    )


def ingest_audio(
    source: str,
    work_dir: Path,
    *,
    ytdlp_bin: str = "yt-dlp",
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    settings: Settings | None = None,
    prefer_subtitles: bool = True,
) -> AudioIngestResult:
    """Ingest YouTube subtitles (Pass 1) when available, else extract audio + metadata."""
    cleaned_source = source.strip()
    if not cleaned_source:
        raise AudioIngestError("Media source must not be empty.")

    sub_langs = "en,-live_chat"
    if settings is not None:
        ytdlp_bin = settings.YTDLP_BIN
        ffmpeg_bin = settings.FFMPEG_BIN
        ffprobe_bin = settings.FFPROBE_BIN
        sub_langs = settings.YOUTUBE_SUBTITLE_LANGS

    work_dir.mkdir(parents=True, exist_ok=True)
    if is_remote_url(cleaned_source):
        return _ingest_remote(
            source=cleaned_source,
            work_dir=work_dir,
            ytdlp_bin=ytdlp_bin,
            ffprobe_bin=ffprobe_bin,
            sub_langs=sub_langs,
            prefer_subtitles=prefer_subtitles,
        )
    return _ingest_local(
        source=cleaned_source,
        work_dir=work_dir,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
