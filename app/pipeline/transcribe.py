"""Groq Whisper transcription with automatic chunking, 429 backoff/model switch, and Pass 2 alignment."""

from __future__ import annotations

import math
import mimetypes
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from app.config import Settings
from app.models import TranscriptResult, TranscriptSegment, TranscriptWord
from app.pipeline.ingest import AudioIngestError, probe_audio_duration, run_subprocess
from app.pipeline.subtitles import parse_json3_subtitles, parse_vtt_subtitles, parse_youtube_subtitles


class AudioTranscriptionError(RuntimeError):
    """Raised when audio transcription fails or required credentials are missing."""


@dataclass(frozen=True)
class _AudioChunk:
    index: int
    start_offset: float
    duration: float
    path: Path


def _groq_transcriptions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/audio/transcriptions"
    return f"{base}/openai/v1/audio/transcriptions"


def _compute_chunk_seconds(duration: float, file_size: int, max_chunk_seconds: float, max_file_bytes: int) -> float:
    safe_chunk_secs = max(1.0, float(max_chunk_seconds))
    safe_max_bytes = max(1024, int(max_file_bytes))
    if file_size > safe_max_bytes:
        # Target <= 80% of max upload threshold so VBR/header overhead stays safely under limit.
        target_chunks = max(2, math.ceil(file_size / (safe_max_bytes * 0.8)))
        size_limited_secs = max(1.0, duration / target_chunks)
        return min(safe_chunk_secs, size_limited_secs)
    return safe_chunk_secs


def _split_audio_into_chunks(
    audio_path: Path,
    duration: float,
    chunk_seconds: float,
    chunk_dir: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
) -> list[_AudioChunk]:
    chunks: list[_AudioChunk] = []
    offset = 0.0
    idx = 0
    while offset < duration - 0.05:
        remaining = duration - offset
        seg_duration = min(chunk_seconds, remaining)
        chunk_path = chunk_dir / f"chunk_{idx:04d}.mp3"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{offset:.6f}",
            "-i",
            str(audio_path),
            "-t",
            f"{seg_duration:.6f}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(chunk_path),
        ]
        run_subprocess(cmd, AudioTranscriptionError, f"ffmpeg split audio chunk {idx}", timeout=300.0)
        if not chunk_path.is_file() or chunk_path.stat().st_size == 0:
            raise AudioTranscriptionError(f"Generated empty audio chunk at '{chunk_path}'.")
        try:
            actual_dur = probe_audio_duration(chunk_path, ffprobe_bin=ffprobe_bin)
        except AudioIngestError:
            actual_dur = seg_duration
        chunks.append(_AudioChunk(index=idx, start_offset=offset, duration=actual_dur, path=chunk_path))
        offset += seg_duration
        idx += 1
    return chunks


def _build_local_fallback_transcript(duration: float) -> TranscriptResult:
    """Create a natural-paced local fallback transcript across the full duration when GROQ_API_KEY is missing."""
    safe_duration = max(1.0, round(duration, 3))
    canned_phrases = [
        "Wait look at this clutch play right here on the objective!",
        "No way they push through the smoke without checking that angle.",
        "I rotated fast, hit the clean headshot, and locked down the round!",
        "That comeback play completely flipped the match momentum for our squad.",
        "Stick around to the end because the final takedown is pure chaos.",
        "Bro what just happened right there in the middle of the map!",
        "Watch this insane reaction when the whole lobby runs into the trap.",
        "Hold on wait until you see how we escaped with one health left!",
    ]

    word_step = 0.40 if safe_duration <= 3600.0 else 0.45
    pause_between_segments = 0.35 if safe_duration <= 3600.0 else 1.5

    segments: list[TranscriptSegment] = []
    all_words: list[TranscriptWord] = []
    cursor = 0.0
    seg_idx = 0

    while cursor < safe_duration - 0.1:
        phrase = canned_phrases[seg_idx % len(canned_phrases)]
        tokens = phrase.split()
        raw_span = len(tokens) * word_step
        seg_start = round(cursor, 3)
        seg_end = round(min(safe_duration, seg_start + raw_span), 3)
        if seg_end <= seg_start:
            break

        actual_word_span = (seg_end - seg_start) / max(1, len(tokens))
        seg_words: list[TranscriptWord] = []
        for word_idx, token in enumerate(tokens):
            w_start = round(seg_start + word_idx * actual_word_span, 3)
            w_end = round(
                seg_end if word_idx == len(tokens) - 1 else min(seg_end, w_start + actual_word_span * 0.90),
                3,
            )
            word_obj = TranscriptWord(word=token, start=w_start, end=max(w_start + 0.02, w_end))
            seg_words.append(word_obj)
            all_words.append(word_obj)

        segments.append(
            TranscriptSegment(
                id=seg_idx,
                start=seg_start,
                end=seg_end,
                text=phrase,
                words=seg_words,
            )
        )
        cursor = seg_end + pause_between_segments
        seg_idx += 1

    summary_text = " ".join(seg.text for seg in segments[:20])
    return TranscriptResult(
        language="en",
        duration=safe_duration,
        text=summary_text,
        segments=segments,
        words=all_words,
        is_fallback=True,
        warning=(
            "GROQ_API_KEY is missing; used simulated DRY_RUN fallback transcript "
            "(captions will not match real audio speech)."
        ),
    )


def _parse_retry_after(header_value: str | None, default_seconds: float = 2.0) -> float:
    if not header_value:
        return default_seconds
    try:
        parsed = float(header_value.strip())
        return max(0.1, min(60.0, parsed))
    except ValueError:
        return default_seconds


def _alternate_whisper_model(current_model: str, settings: Settings) -> str | None:
    configured_alt = settings.GROQ_FALLBACK_MODEL.strip()
    if configured_alt and configured_alt != current_model:
        return configured_alt
    if current_model == "whisper-large-v3-turbo":
        return "whisper-large-v3"
    if current_model == "whisper-large-v3":
        return "whisper-large-v3-turbo"
    return None


def _transcribe_single_chunk(
    chunk_path: Path,
    settings: Settings,
    client: httpx.Client,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_retries: int = 3,
    warnings_out: list[str] | None = None,
) -> dict[str, Any]:
    url = _groq_transcriptions_url(settings.GROQ_BASE_URL)
    mime_type = mimetypes.guess_type(chunk_path.name)[0] or "audio/mpeg"
    headers = {"Authorization": f"Bearer {settings.GROQ_API_KEY.strip()}"}
    active_model = settings.GROQ_WHISPER_MODEL
    switched_model = False

    last_detail = ""
    for attempt in range(max(1, max_retries)):
        form_data = {
            "model": active_model,
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["word", "segment"],
        }
        try:
            with chunk_path.open("rb") as audio_file:
                response = client.post(
                    url,
                    headers=headers,
                    data=form_data,
                    files={"file": (chunk_path.name, audio_file, mime_type)},
                )
        except httpx.HTTPError as exc:
            if attempt + 1 < max_retries:
                sleep_fn(min(5.0, float(attempt + 1)))
                continue
            raise AudioTranscriptionError(f"Groq Whisper HTTP request failed for '{chunk_path.name}': {exc}") from exc

        if response.status_code == 429:
            last_detail = response.text.strip()[:400]
            if attempt + 1 >= max_retries:
                raise AudioTranscriptionError(
                    f"Groq Whisper API rate-limited (HTTP 429) after {max_retries} attempts: {last_detail}"
                )
            retry_after = _parse_retry_after(response.headers.get("Retry-After"), default_seconds=2.0 * (attempt + 1))
            sleep_fn(retry_after)
            if settings.GROQ_ENABLE_MODEL_SWITCH_ON_429 and not switched_model:
                alt_model = _alternate_whisper_model(active_model, settings)
                if alt_model:
                    switched_model = True
                    if warnings_out is not None:
                        warnings_out.append(
                            f"Groq Whisper {active_model} hit HTTP 429; "
                            f"switched to {alt_model} after {retry_after:.1f}s."
                        )
                    active_model = alt_model
            continue

        if response.status_code >= 500 and attempt + 1 < max_retries:
            last_detail = response.text.strip()[:400]
            sleep_fn(min(5.0, 1.5 * (attempt + 1)))
            continue

        if response.status_code >= 400:
            detail = response.text.strip()[:400]
            raise AudioTranscriptionError(f"Groq Whisper API returned HTTP {response.status_code}: {detail}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise AudioTranscriptionError(f"Groq Whisper returned invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise AudioTranscriptionError("Groq Whisper response JSON must be an object.")
        return payload

    raise AudioTranscriptionError(f"Groq Whisper API failed for '{chunk_path.name}': {last_detail}")


def _parse_words(raw_words: Any, offset: float) -> list[TranscriptWord]:
    parsed: list[TranscriptWord] = []
    if not isinstance(raw_words, list):
        return parsed
    for item in raw_words:
        if not isinstance(item, dict):
            continue
        word_text = str(item.get("word", "")).strip()
        if not word_text:
            continue
        start = round(max(0.0, float(item.get("start", 0.0)) + offset), 3)
        end = round(max(start, float(item.get("end", start)) + offset), 3)
        parsed.append(TranscriptWord(word=word_text, start=start, end=end))
    return parsed


def _assign_words_to_segments(
    segments: list[TranscriptSegment],
    chunk_words: list[TranscriptWord],
) -> None:
    if not segments or not chunk_words:
        return
    for word in chunk_words:
        midpoint = (word.start + word.end) / 2.0
        matched = None
        for seg in segments:
            if seg.start - 0.05 <= midpoint <= seg.end + 0.05:
                matched = seg
                break
        if matched is None:
            matched = min(segments, key=lambda seg: min(abs(midpoint - seg.start), abs(midpoint - seg.end)))
        matched.words.append(word)
    for seg in segments:
        seg.words.sort(key=lambda item: (item.start, item.end))


def _synthesize_words_for_segment(seg: TranscriptSegment) -> list[TranscriptWord]:
    tokens = seg.text.strip().split()
    if not tokens:
        return []
    start = max(0.0, float(seg.start))
    end = max(start + 0.05 * len(tokens), float(seg.end))
    span = (end - start) / float(len(tokens))
    words: list[TranscriptWord] = []
    for idx, token in enumerate(tokens):
        w_start = round(start + idx * span, 3)
        w_end = round(end if idx == len(tokens) - 1 else min(end, w_start + span * 0.92), 3)
        words.append(TranscriptWord(word=token, start=w_start, end=max(w_start + 0.02, w_end)))
    return words


def stitch_chunk_transcripts(
    chunk_payloads: list[tuple[float, dict[str, Any]]],
    total_duration: float | None = None,
) -> TranscriptResult:
    """Shift chunk-local word/segment timestamps by chunk offset and stitch into one TranscriptResult."""
    all_segments: list[TranscriptSegment] = []
    all_words: list[TranscriptWord] = []
    text_parts: list[str] = []
    language = "en"
    max_observed_end = 0.0

    for offset, payload in chunk_payloads:
        chunk_lang = str(payload.get("language") or "").strip()
        if chunk_lang and language == "en":
            language = chunk_lang

        chunk_dur = payload.get("duration")
        if chunk_dur is not None:
            try:
                max_observed_end = max(max_observed_end, offset + float(chunk_dur))
            except (TypeError, ValueError):
                pass

        chunk_top_words = _parse_words(payload.get("words"), offset)
        raw_segments = payload.get("segments") or []
        chunk_segments: list[TranscriptSegment] = []

        if isinstance(raw_segments, list):
            for raw_seg in raw_segments:
                if not isinstance(raw_seg, dict):
                    continue
                seg_text = str(raw_seg.get("text") or "").strip()
                seg_start = round(max(0.0, float(raw_seg.get("start", 0.0)) + offset), 3)
                seg_end = round(max(seg_start, float(raw_seg.get("end", seg_start)) + offset), 3)
                nested_words = _parse_words(raw_seg.get("words"), offset)
                seg = TranscriptSegment(
                    id=len(all_segments) + len(chunk_segments),
                    start=seg_start,
                    end=seg_end,
                    text=seg_text,
                    words=nested_words,
                )
                chunk_segments.append(seg)
                max_observed_end = max(max_observed_end, seg_end)

        if chunk_top_words:
            all_words.extend(chunk_top_words)
            if chunk_segments and all(not seg.words for seg in chunk_segments):
                _assign_words_to_segments(chunk_segments, chunk_top_words)
        elif chunk_segments:
            for seg in chunk_segments:
                if not seg.words and seg.text:
                    seg.words = _synthesize_words_for_segment(seg)
                all_words.extend(seg.words)

        all_segments.extend(chunk_segments)
        chunk_text = str(payload.get("text") or "").strip()
        if chunk_text:
            text_parts.append(chunk_text)
        elif chunk_segments:
            joined = " ".join(seg.text for seg in chunk_segments if seg.text).strip()
            if joined:
                text_parts.append(joined)

    all_words.sort(key=lambda item: (item.start, item.end))
    if all_words:
        max_observed_end = max(max_observed_end, all_words[-1].end)

    final_duration = round(max(float(total_duration or 0.0), max_observed_end), 3)
    return TranscriptResult(
        language=language,
        duration=final_duration,
        text=" ".join(part for part in text_parts if part).strip(),
        segments=all_segments,
        words=all_words,
    )


def transcribe_audio(
    audio_path: Path,
    settings: Settings,
    client: httpx.Client | None = None,
    *,
    allow_fallback: bool | None = None,
    warnings_out: list[str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> TranscriptResult:
    """Transcribe an audio file via Groq Whisper API (chunked with 429 retry/switch) or dry-run fallback."""
    if not audio_path.is_file():
        raise AudioTranscriptionError(f"Audio file not found: '{audio_path}'.")

    try:
        duration = probe_audio_duration(audio_path, ffprobe_bin=settings.FFPROBE_BIN)
    except AudioIngestError as exc:
        raise AudioTranscriptionError(str(exc)) from exc

    use_fallback = settings.DRY_RUN if allow_fallback is None else allow_fallback
    if not settings.GROQ_API_KEY.strip():
        if use_fallback:
            res = _build_local_fallback_transcript(duration)
            if warnings_out is not None and res.warning:
                warnings_out.append(res.warning)
            return res
        raise AudioTranscriptionError("GROQ_API_KEY is missing; set GROQ_API_KEY or enable DRY_RUN fallback.")

    file_size = audio_path.stat().st_size
    needs_chunking = file_size > settings.GROQ_MAX_FILE_BYTES or duration > settings.GROQ_CHUNK_SECONDS

    own_client = client is None
    active_client = client or httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0))
    try:
        if not needs_chunking:
            payload = _transcribe_single_chunk(
                audio_path,
                settings,
                active_client,
                sleep_fn=sleep_fn,
                warnings_out=warnings_out,
            )
            return stitch_chunk_transcripts([(0.0, payload)], total_duration=duration)

        chunk_seconds = _compute_chunk_seconds(
            duration=duration,
            file_size=file_size,
            max_chunk_seconds=settings.GROQ_CHUNK_SECONDS,
            max_file_bytes=settings.GROQ_MAX_FILE_BYTES,
        )
        with tempfile.TemporaryDirectory(prefix="opus_chunks_") as tmp_dir:
            chunks = _split_audio_into_chunks(
                audio_path=audio_path,
                duration=duration,
                chunk_seconds=chunk_seconds,
                chunk_dir=Path(tmp_dir),
                ffmpeg_bin=settings.FFMPEG_BIN,
                ffprobe_bin=settings.FFPROBE_BIN,
            )
            chunk_payloads: list[tuple[float, dict[str, Any]]] = []
            for chunk in chunks:
                payload = _transcribe_single_chunk(
                    chunk.path,
                    settings,
                    active_client,
                    sleep_fn=sleep_fn,
                    warnings_out=warnings_out,
                )
                chunk_payloads.append((chunk.start_offset, payload))
            return stitch_chunk_transcripts(chunk_payloads, total_duration=duration)
    finally:
        if own_client:
            active_client.close()


def align_clip_with_groq(
    clip_video_path: Path,
    work_dir: Path,
    settings: Settings,
    *,
    fallback_words: list[TranscriptWord],
    clip_start: float,
    clip_end: float,
    client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    warnings_out: list[str] | None = None,
) -> tuple[list[TranscriptWord], float, float, str]:
    """Pass 2: Extract short clip audio and align words via Groq Whisper, falling back to YouTube captions."""
    if not settings.GROQ_API_KEY.strip():
        return fallback_words, clip_start, clip_end, "youtube_subtitles"

    clip_duration = max(0.1, float(clip_end) - float(clip_start))
    work_dir.mkdir(parents=True, exist_ok=True)
    clip_audio_path = work_dir / f"{clip_video_path.stem}_align.mp3"

    try:
        cmd = [
            settings.FFMPEG_BIN,
            "-y",
            "-i",
            str(clip_video_path),
            "-vn",
            "-acodec",
            "libmp3lame",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-b:a",
            "64k",
            str(clip_audio_path),
        ]
        run_subprocess(
            cmd,
            AudioTranscriptionError,
            f"ffmpeg extract clip audio '{clip_video_path.name}'",
            timeout=300.0,
        )
        aligned = transcribe_audio(
            clip_audio_path,
            settings,
            client=client,
            allow_fallback=False,
            warnings_out=warnings_out,
            sleep_fn=sleep_fn,
        )
        aligned_words = aligned.words
        if not aligned_words and aligned.segments:
            for seg in aligned.segments:
                aligned_words.extend(seg.words or _synthesize_words_for_segment(seg))
        if aligned_words:
            return aligned_words, 0.0, clip_duration, "groq_whisper"

        if warnings_out is not None:
            warnings_out.append(
                f"Pass 2 Groq Whisper returned 0 words for '{clip_video_path.name}'; using YouTube captions."
            )
    except Exception as exc:
        if warnings_out is not None:
            warnings_out.append(
                f"Pass 2 Groq alignment failed for '{clip_video_path.name}' ({exc}); "
                "falling back to shifted YouTube captions."
            )

    return fallback_words, clip_start, clip_end, "youtube_subtitles"


__all__ = [
    "AudioTranscriptionError",
    "align_clip_with_groq",
    "parse_json3_subtitles",
    "parse_vtt_subtitles",
    "parse_youtube_subtitles",
    "stitch_chunk_transcripts",
    "transcribe_audio",
]
