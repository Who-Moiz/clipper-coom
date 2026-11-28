"""Parsers for YouTube json3 and WebVTT subtitle files into TranscriptResult."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from app.models import TranscriptResult, TranscriptSegment, TranscriptWord

_VTT_TIME_RE = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"
)
_VTT_INLINE_TS_RE = re.compile(r"<(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})>")
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def _hms_to_seconds(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    h = int(hours) if hours else 0
    m = int(minutes)
    s = int(seconds)
    ms_raw = millis.ljust(3, "0")[:3]
    return round(h * 3600.0 + m * 60.0 + s + int(ms_raw) / 1000.0, 3)


def _clean_caption_text(raw: str) -> str:
    unescaped = html.unescape(raw).replace("\u200b", "")
    return _SPACE_RE.sub(" ", unescaped).strip()


def _distribute_words(text: str, start: float, end: float) -> list[TranscriptWord]:
    tokens = text.split()
    if not tokens:
        return []
    safe_start = max(0.0, float(start))
    safe_end = max(safe_start + 0.05 * len(tokens), float(end))
    span = (safe_end - safe_start) / float(len(tokens))
    words: list[TranscriptWord] = []
    for idx, token in enumerate(tokens):
        w_start = round(safe_start + idx * span, 3)
        w_end = round(safe_end if idx == len(tokens) - 1 else min(safe_end, w_start + span * 0.92), 3)
        words.append(TranscriptWord(word=token, start=w_start, end=max(w_start + 0.02, w_end)))
    return words


def _group_cues_into_segments(
    cues: list[tuple[float, float, str, list[TranscriptWord]]],
    *,
    max_segment_seconds: float = 10.0,
) -> list[TranscriptSegment]:
    """Merge short adjacent caption cues into ~6-10s sentence-friendly segments preserving word timings."""
    if not cues:
        return []

    segments: list[TranscriptSegment] = []
    cur_start: float | None = None
    cur_end = 0.0
    cur_texts: list[str] = []
    cur_words: list[TranscriptWord] = []

    def _flush() -> None:
        nonlocal cur_start, cur_end, cur_texts, cur_words
        if cur_start is None or not cur_texts:
            cur_start = None
            cur_texts = []
            cur_words = []
            return
        merged_text = _SPACE_RE.sub(" ", " ".join(cur_texts)).strip()
        if merged_text:
            segments.append(
                TranscriptSegment(
                    id=len(segments),
                    start=round(cur_start, 3),
                    end=round(max(cur_start + 0.05, cur_end), 3),
                    text=merged_text,
                    words=list(cur_words),
                )
            )
        cur_start = None
        cur_end = 0.0
        cur_texts = []
        cur_words = []

    for cue_start, cue_end, text, cue_words in cues:
        if cur_start is None:
            cur_start = cue_start
            cur_end = cue_end
            cur_texts = [text]
            cur_words = list(cue_words)
            continue

        gap = cue_start - cur_end
        projected_span = cue_end - cur_start
        prev_ended_sentence = bool(cur_texts[-1]) and cur_texts[-1][-1] in ".!?"
        if gap > 1.5 or projected_span > max_segment_seconds or (prev_ended_sentence and projected_span >= 4.0):
            _flush()
            cur_start = cue_start
            cur_end = cue_end
            cur_texts = [text]
            cur_words = list(cue_words)
        else:
            cur_end = max(cur_end, cue_end)
            cur_texts.append(text)
            cur_words.extend(cue_words)

    _flush()
    return segments


def _normalize_word_sequence(words: list[TranscriptWord]) -> list[TranscriptWord]:
    """Sort words and clamp any rolling-caption backward overlaps."""
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (float(w.start), float(w.end)))
    normalized: list[TranscriptWord] = []
    prev_end = 0.0
    for item in ordered:
        token = item.word.strip()
        if not token:
            continue
        start = max(prev_end, float(item.start))
        end = max(start + 0.02, float(item.end))
        normalized.append(TranscriptWord(word=token, start=round(start, 3), end=round(end, 3)))
        prev_end = end
    return normalized


def parse_json3_subtitles(
    json3_path: Path | str,
    *,
    language: str = "en",
    total_duration: float | None = None,
) -> TranscriptResult:
    """Parse YouTube json3 caption JSON into a normalized TranscriptResult with word timestamps."""
    path = Path(json3_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(raw_events, list):
        raise ValueError(f"Invalid json3 subtitle file '{path}': missing 'events' list.")

    # Pre-filter non-empty text events so we can bound overlapping dDurationMs cleanly.
    cleaned_events: list[dict[str, Any]] = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        segs = ev.get("segs")
        if not isinstance(segs, list) or not segs:
            continue
        t_start_ms = ev.get("tStartMs")
        if t_start_ms is None:
            continue
        combined = _clean_caption_text("".join(str(seg.get("utf8", "")) for seg in segs if isinstance(seg, dict)))
        if not combined:
            continue
        cleaned_events.append(ev)

    cues: list[tuple[float, float, str, list[TranscriptWord]]] = []
    all_words: list[TranscriptWord] = []
    prev_cue_text = ""

    for idx, ev in enumerate(cleaned_events):
        ev_start_ms = max(0.0, float(ev["tStartMs"]))
        raw_dur_ms = float(ev.get("dDurationMs") or 0.0)
        next_start_ms = (
            float(cleaned_events[idx + 1]["tStartMs"]) if idx + 1 < len(cleaned_events) else None
        )
        if raw_dur_ms <= 0:
            fallback_dur = (
                (next_start_ms - ev_start_ms)
                if next_start_ms and next_start_ms > ev_start_ms
                else 2000.0
            )
            raw_dur_ms = max(500.0, fallback_dur)

        ev_end_ms = ev_start_ms + raw_dur_ms
        if next_start_ms is not None and next_start_ms > ev_start_ms:
            # YouTube auto-captions often give rolling 5s windows; clamp event tail at next cue start.
            ev_end_ms = min(ev_end_ms, next_start_ms)
        if ev_end_ms <= ev_start_ms:
            ev_end_ms = ev_start_ms + 200.0

        segs = ev["segs"]
        timed_segs: list[tuple[float, str]] = []
        has_offsets = False
        for seg in segs:
            if not isinstance(seg, dict):
                continue
            seg_text = _clean_caption_text(str(seg.get("utf8", "")))
            if not seg_text:
                continue
            t_off = seg.get("tOffsetMs")
            if t_off is not None:
                has_offsets = True
                abs_ms = ev_start_ms + max(0.0, float(t_off))
            else:
                abs_ms = ev_start_ms
            timed_segs.append((abs_ms, seg_text))

        if not timed_segs:
            continue

        cue_text = _SPACE_RE.sub(" ", " ".join(t for _, t in timed_segs)).strip()
        if not cue_text or cue_text == prev_cue_text:
            continue
        prev_cue_text = cue_text

        ev_start = round(ev_start_ms / 1000.0, 3)
        ev_end = round(max(ev_start + 0.05, ev_end_ms / 1000.0), 3)

        cue_words: list[TranscriptWord] = []
        if has_offsets:
            for seg_idx, (abs_ms, seg_text) in enumerate(timed_segs):
                seg_start = max(ev_start, abs_ms / 1000.0)
                if seg_idx + 1 < len(timed_segs):
                    next_seg_s = timed_segs[seg_idx + 1][0] / 1000.0
                    seg_end = min(ev_end, next_seg_s) if next_seg_s > seg_start else min(ev_end, seg_start + 0.35)
                else:
                    seg_end = ev_end
                cue_words.extend(_distribute_words(seg_text, seg_start, max(seg_start + 0.04, seg_end)))
        else:
            cue_words = _distribute_words(cue_text, ev_start, ev_end)

        cues.append((ev_start, ev_end, cue_text, cue_words))
        all_words.extend(cue_words)

    normalized_words = _normalize_word_sequence(all_words)
    segments = _group_cues_into_segments(cues)
    max_end = max([0.0, *(seg.end for seg in segments), *(w.end for w in normalized_words)])
    final_duration = round(max(float(total_duration or 0.0), max_end), 3)
    full_text = " ".join(seg.text for seg in segments).strip()

    return TranscriptResult(
        language=language,
        duration=final_duration,
        text=full_text,
        segments=segments,
        words=normalized_words,
        is_fallback=False,
    )


def parse_vtt_subtitles(
    vtt_path: Path | str,
    *,
    language: str = "en",
    total_duration: float | None = None,
) -> TranscriptResult:
    """Parse WebVTT (.vtt) subtitles (including YouTube rolling/inline-timestamp VTT) into TranscriptResult."""
    path = Path(vtt_path)
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", raw_text.strip())

    raw_cues: list[tuple[float, float, list[str]]] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        ts_idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if ts_idx is None:
            continue
        match = _VTT_TIME_RE.search(lines[ts_idx])
        if match is None:
            continue
        start_s = _hms_to_seconds(match.group(1), match.group(2), match.group(3), match.group(4))
        end_s = _hms_to_seconds(match.group(5), match.group(6), match.group(7), match.group(8))
        if end_s <= start_s:
            end_s = start_s + 0.2
        cue_lines = lines[ts_idx + 1 :]
        if cue_lines:
            raw_cues.append((start_s, end_s, cue_lines))

    cues: list[tuple[float, float, str, list[TranscriptWord]]] = []
    all_words: list[TranscriptWord] = []
    prev_plain_lines: list[str] = []

    for idx, (cue_start, raw_cue_end, cue_lines) in enumerate(raw_cues):
        next_start = raw_cues[idx + 1][0] if idx + 1 < len(raw_cues) else None
        cue_end = min(raw_cue_end, next_start) if next_start and next_start > cue_start else raw_cue_end
        if cue_end <= cue_start:
            cue_end = cue_start + 0.1

        # Deduplicate rolling 2-line WebVTT lines where line 0 repeats the previous cue's trailing line.
        plain_lines = [_clean_caption_text(_TAG_RE.sub("", line)) for line in cue_lines]
        plain_lines = [line for line in plain_lines if line]
        if not plain_lines:
            continue

        new_raw_lines = list(cue_lines)
        if prev_plain_lines and len(plain_lines) > 1 and plain_lines[0] == prev_plain_lines[-1]:
            plain_lines = plain_lines[1:]
            new_raw_lines = new_raw_lines[1:]
        elif prev_plain_lines and plain_lines == prev_plain_lines:
            continue
        prev_plain_lines = plain_lines

        combined_plain = _SPACE_RE.sub(" ", " ".join(plain_lines)).strip()
        if not combined_plain:
            continue

        raw_joined = " ".join(new_raw_lines)
        inline_matches = list(_VTT_INLINE_TS_RE.finditer(raw_joined))
        cue_words: list[TranscriptWord] = []
        if inline_matches:
            # Parse YouTube inline <00:01:02.340><c> word</c> timestamps
            prefix_text = _clean_caption_text(_TAG_RE.sub("", raw_joined[: inline_matches[0].start()]))
            first_ts = _hms_to_seconds(*inline_matches[0].groups())
            if prefix_text:
                cue_words.extend(_distribute_words(prefix_text, cue_start, max(cue_start + 0.05, first_ts)))
            for m_idx, m in enumerate(inline_matches):
                seg_start = max(cue_start, _hms_to_seconds(*m.groups()))
                seg_end = (
                    _hms_to_seconds(*inline_matches[m_idx + 1].groups())
                    if m_idx + 1 < len(inline_matches)
                    else cue_end
                )
                slice_end = inline_matches[m_idx + 1].start() if m_idx + 1 < len(inline_matches) else len(raw_joined)
                seg_text = _clean_caption_text(_TAG_RE.sub("", raw_joined[m.end() : slice_end]))
                if seg_text:
                    cue_words.extend(_distribute_words(seg_text, seg_start, max(seg_start + 0.04, seg_end)))
        else:
            cue_words = _distribute_words(combined_plain, cue_start, cue_end)

        cues.append((cue_start, cue_end, combined_plain, cue_words))
        all_words.extend(cue_words)

    normalized_words = _normalize_word_sequence(all_words)
    segments = _group_cues_into_segments(cues)
    max_end = max([0.0, *(seg.end for seg in segments), *(w.end for w in normalized_words)])
    final_duration = round(max(float(total_duration or 0.0), max_end), 3)
    full_text = " ".join(seg.text for seg in segments).strip()

    return TranscriptResult(
        language=language,
        duration=final_duration,
        text=full_text,
        segments=segments,
        words=normalized_words,
        is_fallback=False,
    )


def parse_youtube_subtitles(
    subtitle_path: Path | str,
    *,
    language: str = "en",
    total_duration: float | None = None,
) -> TranscriptResult:
    """Parse either a .json3 or .vtt subtitle file into a TranscriptResult."""
    path = Path(subtitle_path)
    if not path.is_file():
        raise FileNotFoundError(f"Subtitle file not found: '{path}'")
    suffix = path.suffix.lower()
    if suffix == ".json3":
        return parse_json3_subtitles(path, language=language, total_duration=total_duration)
    if suffix == ".vtt":
        return parse_vtt_subtitles(path, language=language, total_duration=total_duration)
    raise ValueError(f"Unsupported YouTube subtitle format '{path.suffix}' (expected .json3 or .vtt).")


def parse_transcript_snippets(
    snippets: Any,
    *,
    language: str = "en",
    total_duration: float | None = None,
) -> TranscriptResult:
    """Convert youtube-transcript-api snippets into a normalized TranscriptResult."""
    raw_items: list[tuple[float, float, str]] = []
    for item in snippets or []:
        if isinstance(item, dict):
            raw_text = str(item.get("text", ""))
            raw_start = item.get("start", 0.0)
            raw_dur = item.get("duration", 0.0)
        else:
            raw_text = str(getattr(item, "text", ""))
            raw_start = getattr(item, "start", 0.0)
            raw_dur = getattr(item, "duration", 0.0)

        cleaned = _clean_caption_text(raw_text)
        if not cleaned:
            continue
        try:
            start = max(0.0, float(raw_start))
            dur = max(0.2, float(raw_dur or 0.0))
        except (TypeError, ValueError):
            continue
        raw_items.append((start, dur, cleaned))

    cues: list[tuple[float, float, str, list[TranscriptWord]]] = []
    all_words: list[TranscriptWord] = []
    prev_text = ""

    for idx, (start, dur, text) in enumerate(raw_items):
        if text == prev_text:
            continue
        prev_text = text
        next_start = raw_items[idx + 1][0] if idx + 1 < len(raw_items) else None
        end = start + dur
        if next_start is not None and next_start > start:
            end = min(end, next_start)
        end = round(max(start + 0.05, end), 3)
        start_r = round(start, 3)
        cue_words = _distribute_words(text, start_r, end)
        cues.append((start_r, end, text, cue_words))
        all_words.extend(cue_words)

    normalized_words = _normalize_word_sequence(all_words)
    segments = _group_cues_into_segments(cues)
    max_end = max([0.0, *(seg.end for seg in segments), *(w.end for w in normalized_words)])
    final_duration = round(max(float(total_duration or 0.0), max_end), 3)
    full_text = " ".join(seg.text for seg in segments).strip()

    return TranscriptResult(
        language=language,
        duration=final_duration,
        text=full_text,
        segments=segments,
        words=normalized_words,
        is_fallback=False,
    )
