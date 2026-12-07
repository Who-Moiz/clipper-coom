"""Word-highlighted ASS subtitle generation and Windows-safe FFmpeg filter path escaping."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from app.models import TranscriptSegment, TranscriptWord
from app.publisher.zernio import sanitize_publish_text

_PLAY_RES_X = 1080
_PLAY_RES_Y = 1920
_PUNCTUATION_END_RE = re.compile(r"[.!?,;:]+$")
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def make_windows_safe_name(
    value: str,
    *,
    max_len: int = 48,
    fallback: str = "clip",
) -> str:
    """Sanitize a filename/subpath token and bound length so Windows MAX_PATH stays safe."""
    cleaned = _UNSAFE_FILENAME_RE.sub("_", (value or "").strip()).strip("._-")
    if not cleaned:
        cleaned = fallback
    limit = max(12, int(max_len))
    if len(cleaned) <= limit:
        return cleaned
    digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:8]
    keep = max(4, limit - len(digest) - 1)
    prefix = cleaned[:keep].rstrip("._-") or fallback[:keep]
    return f"{prefix}_{digest}"


def escape_ffmpeg_filter_path(path: Path | str) -> str:
    """Escape a file path for FFmpeg filtergraph arguments (`/` separators and escaped `:`)."""
    raw = str(path).replace("\\", "/")
    return raw.replace(":", r"\:")


def format_ffmpeg_ass_filter(ass_path: Path | str) -> str:
    """Build an FFmpeg `ass=filename='...'` filter expression safe on Windows paths."""
    resolved = Path(ass_path).resolve()
    escaped = escape_ffmpeg_filter_path(resolved).replace("'", r"'\\\''")
    return f"ass=filename='{escaped}'"


def words_from_segments(segments: list[TranscriptSegment]) -> list[TranscriptWord]:
    """Derive evenly-spaced word timestamps from segments when word-level timings are absent."""
    derived: list[TranscriptWord] = []
    for seg in segments:
        if seg.words:
            derived.extend(seg.words)
            continue
        tokens = seg.text.strip().split()
        if not tokens:
            continue
        seg_start = max(0.0, float(seg.start))
        seg_end = max(seg_start + 0.05 * len(tokens), float(seg.end))
        span = (seg_end - seg_start) / float(len(tokens))
        for idx, token in enumerate(tokens):
            w_start = round(seg_start + idx * span, 3)
            w_end = round(seg_end if idx == len(tokens) - 1 else min(seg_end, w_start + span * 0.92), 3)
            derived.append(TranscriptWord(word=token, start=w_start, end=max(w_start + 0.02, w_end)))
    derived.sort(key=lambda item: (float(item.start), float(item.end)))
    return derived


def _format_ass_timestamp(seconds: float) -> str:
    """Format non-negative seconds as H:MM:SS.cc (centiseconds)."""
    clamped_cs = max(0, int(round(seconds * 100.0)))
    cs = clamped_cs % 100
    total_sec = clamped_cs // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    return f"{hour}:{minute:02d}:{sec:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def _chunk_words(words: list[TranscriptWord]) -> list[list[TranscriptWord]]:
    """Group timed words into dynamic 2-4 word OpusClip-style caption chunks."""
    if not words:
        return []

    chunks: list[list[TranscriptWord]] = []
    current: list[TranscriptWord] = []
    current_chars = 0

    for idx, item in enumerate(words):
        token = item.word.strip()
        if not token:
            continue
        prev = current[-1] if current else None
        gap = (item.start - prev.end) if prev is not None else 0.0

        should_split = False
        if current:
            if len(current) >= 4:
                should_split = True
            elif len(current) >= 3 and (current_chars + len(token) + 1) > 22:
                should_split = True
            elif len(current) >= 2 and gap > 0.45:
                should_split = True
            elif len(current) >= 2 and _PUNCTUATION_END_RE.search(prev.word.strip()):  # type: ignore[union-attr]
                should_split = True

        if should_split:
            chunks.append(current)
            current = []
            current_chars = 0

        current.append(item)
        current_chars += len(token) + (1 if len(current) > 1 else 0)

        # Split cleanly at natural punctuation once at least 2 words are in the chunk.
        if idx + 1 < len(words) and len(current) >= 2 and _PUNCTUATION_END_RE.search(token):
            chunks.append(current)
            current = []
            current_chars = 0

    if current:
        chunks.append(current)

    # Rebalance a trailing 1-word orphan chunk so it forms a 2-word chunk when adjacent.
    if len(chunks) >= 2 and len(chunks[-1]) == 1 and len(chunks[-2]) >= 3:
        gap = chunks[-1][0].start - chunks[-2][-1].end
        if gap <= 0.65:
            moved = chunks[-2].pop()
            chunks[-1].insert(0, moved)

    return chunks


def generate_ass_subtitles(
    words: list[TranscriptWord],
    clip_start: float,
    clip_end: float,
    output_ass_path: Path | str,
    framing_mode: str = "split_screen",
) -> Path:
    """Generate a 1080x1920 ASS subtitle file with 2-4 word highlighted chunks relative to clip_start."""
    ass_path = Path(output_ass_path)
    ass_path.parent.mkdir(parents=True, exist_ok=True)

    clip_duration = max(0.0, float(clip_end) - float(clip_start))
    # Position safely: near split-screen seam (y ~ 760) or lower-middle safe zone (y ~ 1440).
    margin_v = 1150 if framing_mode == "split_screen" else 480

    ordered_words = sorted(words, key=lambda item: (float(item.start), float(item.end)))
    shifted_words: list[TranscriptWord] = []
    for word in ordered_words:
        raw_text = word.word.strip()
        if not raw_text:
            continue
        text = sanitize_publish_text(raw_text)
        if not text:
            continue
        w_start = float(word.start)
        w_end = float(word.end)
        if w_end <= clip_start or w_start >= clip_end:
            continue
        rel_start = max(0.0, min(clip_duration, w_start - float(clip_start)))
        rel_end = min(clip_duration, max(rel_start + 0.05, w_end - float(clip_start)))
        if rel_end > rel_start + 0.005:
            shifted_words.append(TranscriptWord(word=text, start=rel_start, end=rel_end))

    chunks = _chunk_words(shifted_words)

    header = "\n".join(
        [
            "[Script Info]",
            "Title: Opus Vertical Clip Captions",
            "ScriptType: v4.00+",
            f"PlayResX: {_PLAY_RES_X}",
            f"PlayResY: {_PLAY_RES_Y}",
            "WrapStyle: 0",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            (
                f"Style: Default,Arial,78,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,"
                f"-1,0,0,0,100,100,0,0,1,5,2,2,60,60,{margin_v},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    max_cs = max(1, int(round(clip_duration * 100.0))) if clip_duration > 0 else None
    prev_end_cs = 0
    events: list[str] = []

    for chunk_idx, chunk in enumerate(chunks):
        next_chunk_first_start = (
            chunks[chunk_idx + 1][0].start if chunk_idx + 1 < len(chunks) else None
        )
        for active_idx, active_word in enumerate(chunk):
            ev_start = active_word.start
            if active_idx + 1 < len(chunk):
                next_word = chunk[active_idx + 1]
                gap = next_word.start - active_word.end
                ev_end = next_word.start if gap <= 0.35 else active_word.end
                next_boundary = next_word.start
            else:
                ev_end = active_word.end
                next_boundary = next_chunk_first_start

            start_cs = max(prev_end_cs, int(round(ev_start * 100.0)))
            if max_cs is not None and start_cs >= max_cs:
                break

            raw_end_cs = max(start_cs + 1, int(round(ev_end * 100.0)))
            if next_boundary is not None:
                boundary_cs = int(round(next_boundary * 100.0))
                if boundary_cs > start_cs:
                    raw_end_cs = min(raw_end_cs, boundary_cs)
            end_cs = max(start_cs + 1, raw_end_cs)
            if max_cs is not None:
                end_cs = min(end_cs, max_cs)
            if end_cs <= start_cs:
                continue
            prev_end_cs = end_cs

            start_str = _format_ass_timestamp(start_cs / 100.0)
            end_str = _format_ass_timestamp(end_cs / 100.0)

            rendered_tokens: list[str] = []
            for token_idx, token in enumerate(chunk):
                safe_token = _escape_ass_text(token.word.strip())
                if token_idx == active_idx:
                    rendered_tokens.append(
                        r"{\c&H0000FFFF&\fscx108\fscy108}"
                        + safe_token
                        + r"{\c&H00FFFFFF&\fscx100\fscy100}"
                    )
                else:
                    rendered_tokens.append(r"{\c&H00FFFFFF&\fscx100\fscy100}" + safe_token)

            line_text = " ".join(rendered_tokens)
            events.append(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{line_text}")

    content = header + ("\n" + "\n".join(events) if events else "") + "\n"
    ass_path.write_text(content, encoding="utf-8")
    return ass_path
