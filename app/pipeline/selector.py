"""Viral clip boundary and metadata selection using Gemini API with chunked VOD support and heuristic fallback."""

from __future__ import annotations

import json
import logging
import math
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import httpx

from app.config import Settings
from app.models import ClipCandidate, TranscriptResult, TranscriptSegment

logger = logging.getLogger(__name__)

_DEFAULT_WINDOW_SECONDS = 1500.0  # 25 minutes per Gemini window for multi-hour VODs
_DEFAULT_OVERLAP_SECONDS = 180.0  # 3-minute overlap so 35-120s stories never get cut at window edges
_LONG_TRANSCRIPT_THRESHOLD_SECONDS = 1800.0  # > 30 minutes triggers overlapping window chunking
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_DEFAULT_GEMINI_MAX_RETRIES = 4
_DEFAULT_GEMINI_RETRY_DELAYS = (2.0, 5.0, 12.0, 25.0)
_DEFAULT_WINDOW_PACE_SECONDS = 1.5
_MAX_413_SPLIT_DEPTH = 4
_DAILY_QUOTA_429_PATTERN = re.compile(
    r"free_tier_requests|requests per day|tokens per day|\brpd\b|\btpd\b",
    re.IGNORECASE,
)
_PAYLOAD_TOO_LARGE_PATTERN = re.compile(
    r"request\s+too\s+large|payload\s+too\s+large|context_length_exceeded"
    r"|reduce\s+(?:the\s+)?(?:message|length|tokens)"
    r"|tokens\s+per\s+minute.*limit\s+\d+,\s*requested\s+\d+",
    re.IGNORECASE,
)

_ENERGY_KEYWORDS = (
    "clutch",
    "insane",
    "crazy",
    "wait",
    "no way",
    "what",
    "how",
    "finally",
    "comeback",
    "headshot",
    "win",
    "secret",
    "watch",
    "bro",
    "chaos",
    "funny",
    "laugh",
    "lmao",
    "omg",
    "rage",
    "scream",
    "unbelievable",
    "clip",
    "chat",
    "yo",
)
_GENERIC_CATEGORIES = {"gaming", "entertainment", "people & blogs", "film & animation", "education"}


class ClipSelectionError(RuntimeError):
    """Raised when clip selection fails or receives invalid configuration."""


def compute_auto_max_clips(duration_seconds: float) -> int:
    """Dynamically scale target viral clip count from VOD duration (up to 100 for 24h streams)."""
    safe_dur = max(0.0, float(duration_seconds))
    if safe_dur < 600.0:
        return max(1, min(3, int(safe_dur // 180.0) + 1))
    return min(100, max(3, int(round(safe_dur / 720.0)) + 2))


def _first_non_empty(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned:
                return cleaned
    return None


def _extract_metadata_defaults(metadata: dict[str, Any]) -> tuple[str | None, str | None, list[str]]:
    creator = _first_non_empty(
        metadata.get("creator"),
        metadata.get("uploader"),
        metadata.get("channel"),
        metadata.get("artist"),
    )
    game = _first_non_empty(metadata.get("game"), metadata.get("game_name"), metadata.get("category"))
    if not game:
        categories = metadata.get("categories")
        if isinstance(categories, list):
            cleaned = [str(c).strip() for c in categories if isinstance(c, str) and c.strip()]
            specific = [c for c in cleaned if c.lower() not in _GENERIC_CATEGORIES]
            game = specific[0] if specific else (cleaned[0] if cleaned else None)

    raw_tags = metadata.get("tags") or []
    tags = [str(t).strip() for t in raw_tags if isinstance(t, str) and t.strip()]
    return creator, game, tags


def _gemini_generate_url(base_url: str, model: str) -> str:
    return f"{base_url.rstrip('/')}/models/{model}:generateContent"


def _groq_chat_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/chat/completions"


def _format_transcript_for_prompt(transcript: TranscriptResult) -> str:
    if transcript.segments:
        lines = [f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.text}" for seg in transcript.segments]
        return "\n".join(lines)
    return f"[0.00s - {transcript.duration:.2f}s] {transcript.text}"


def _build_selection_prompt(
    transcript: TranscriptResult,
    metadata: dict[str, Any],
    max_clips: int,
    min_duration: float,
    max_duration: float,
    *,
    window_start: float = 0.0,
    window_end: float | None = None,
) -> str:
    default_creator, default_game, _ = _extract_metadata_defaults(metadata)
    bound_end = float(transcript.duration if window_end is None else window_end)
    return (
        "You are an elite viral short-form video editor (OpusClip / livestream highlights expert).\n"
        f"Identify up to {max_clips} standout viral vertical clip candidates from the transcript window below.\n\n"
        "WHAT TO HUNT FOR:\n"
        "- High-energy streamer reactions, hilarious or chaotic moments, rage/hype peaks, "
        "shocking twists, or intense gameplay clutches and payoffs.\n"
        "- A complete, self-contained narrative arc: Setup -> Build-up -> Climax/Reaction -> Payoff.\n"
        "- SKIP dead air, quiet walking/driving/running, menu navigation, AFK pauses, or low-reaction filler.\n\n"
        "STRICT BOUNDARY RULES:\n"
        f"- Duration MUST be strictly between {min_duration:.1f} and {max_duration:.1f} seconds "
        "(target 35-95s sweet spot when the story fits naturally).\n"
        "- Snap `start` and `end` cleanly to complete sentence boundaries from the transcript timestamps: "
        "start on the opening sentence/hook and end after a full concluding sentence/payoff. NEVER cut mid-sentence.\n"
        f"- All timestamps MUST be absolute stream seconds strictly within {window_start:.2f} and {bound_end:.2f}.\n"
        "- Extract or confirm `creator` and `game` (or main topic), write a punchy scroll-stopping `title` and `hook`, "
        "score `viral_score` (0-100), explain `reason`, and provide concise `tags`.\n\n"
        f"Metadata hint: title={metadata.get('title', '')!r}, creator={default_creator!r}, game={default_game!r}\n\n"
        f"Transcript ({window_start:.1f}s - {bound_end:.1f}s):\n{_format_transcript_for_prompt(transcript)}"
    )


def _build_gemini_payload(
    transcript: TranscriptResult,
    metadata: dict[str, Any],
    max_clips: int,
    min_duration: float,
    max_duration: float,
    *,
    window_start: float = 0.0,
    window_end: float | None = None,
) -> dict[str, Any]:
    prompt = _build_selection_prompt(
        transcript,
        metadata,
        max_clips,
        min_duration,
        max_duration,
        window_start=window_start,
        window_end=window_end,
    )

    return {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "creator": {"type": "STRING", "nullable": True},
                    "game": {"type": "STRING", "nullable": True},
                    "clips": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "title": {"type": "STRING"},
                                "hook": {"type": "STRING"},
                                "start": {"type": "NUMBER"},
                                "end": {"type": "NUMBER"},
                                "viral_score": {"type": "NUMBER"},
                                "reason": {"type": "STRING"},
                                "creator": {"type": "STRING", "nullable": True},
                                "game": {"type": "STRING", "nullable": True},
                                "tags": {"type": "ARRAY", "items": {"type": "STRING"}},
                            },
                            "required": ["title", "hook", "start", "end", "viral_score", "reason", "tags"],
                        },
                    },
                },
                "required": ["clips"],
            },
        },
    }


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def _parse_selection_json_text(raw_text: str, provider: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        parsed = json.loads(_strip_json_fences(raw_text))
    except json.JSONDecodeError as exc:
        raise ClipSelectionError(f"{provider} returned invalid JSON payload: {exc}") from exc

    if isinstance(parsed, list):
        return {}, [item for item in parsed if isinstance(item, dict)]
    if isinstance(parsed, dict):
        clips = parsed.get("clips") or []
        if not isinstance(clips, list):
            raise ClipSelectionError(f"{provider} JSON field 'clips' must be an array.")
        return parsed, [item for item in clips if isinstance(item, dict)]
    raise ClipSelectionError(f"Unexpected {provider} JSON payload structure.")


def _parse_gemini_json(response_data: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    candidates = response_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ClipSelectionError("Gemini response contained no candidates.")
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    raw_text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
    if not raw_text:
        raise ClipSelectionError("Gemini candidate contained empty content.")
    return _parse_selection_json_text(raw_text, "Gemini")


def _parse_groq_chat_json(response_data: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ClipSelectionError("Groq chat completion returned no choices.")
    message = choices[0].get("message") or {}
    raw_text = str(message.get("content") or "").strip()
    if not raw_text:
        raise ClipSelectionError("Groq chat completion contained empty content.")
    return _parse_selection_json_text(raw_text, "Groq")


def _snap_end_within_max(
    start: float,
    end: float,
    min_duration: float,
    max_duration: float,
    segments: list[TranscriptSegment],
) -> float:
    max_allowed_end = start + max_duration
    if end <= max_allowed_end:
        return end
    for seg in reversed(segments):
        if start + min_duration <= seg.end <= max_allowed_end:
            return seg.end
    return max_allowed_end


def _dedupe_tags(tags: list[Any]) -> list[str]:
    """Deduplicate non-empty tags case-insensitively while preserving first-seen order."""
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(cleaned)
    return deduped


def _overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return 0.0
    shortest = max(1e-6, min(a_end - a_start, b_end - b_start))
    return inter / shortest


def validate_and_normalize_candidates(
    raw_clips: list[dict[str, Any]],
    transcript: TranscriptResult,
    metadata: dict[str, Any],
    *,
    top_creator: str | None = None,
    top_game: str | None = None,
    max_clips: int = 3,
    min_duration: float = 35.0,
    max_duration: float = 120.0,
) -> list[ClipCandidate]:
    """Enforce [0, transcript.duration] bounds, [min_duration, max_duration] length, and dedup."""
    meta_creator, meta_game, meta_tags = _extract_metadata_defaults(metadata)
    normalized: list[ClipCandidate] = []

    for item in raw_clips:
        try:
            raw_start = float(item["start"])
            raw_end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue

        start = round(max(0.0, min(raw_start, transcript.duration)), 3)
        end = round(max(0.0, min(raw_end, transcript.duration)), 3)
        if end <= start:
            continue

        end = round(
            _snap_end_within_max(
                start=start,
                end=end,
                min_duration=min_duration,
                max_duration=max_duration,
                segments=transcript.segments,
            ),
            3,
        )
        duration = round(end - start, 3)
        if duration < min_duration - 1e-6 or duration > max_duration + 1e-6:
            continue

        try:
            score = float(item.get("viral_score", 75.0))
        except (TypeError, ValueError):
            score = 75.0
        score = round(max(0.0, min(100.0, score)), 2)

        creator = _first_non_empty(item.get("creator"), top_creator, meta_creator)
        game = _first_non_empty(item.get("game"), top_game, meta_game)

        raw_tags = item.get("tags") if isinstance(item.get("tags"), list) else []
        tags = _dedupe_tags(raw_tags)
        if not tags:
            tags = _dedupe_tags([game, creator, *meta_tags[:4]])

        title = _first_non_empty(item.get("title"), metadata.get("title"), "Viral Moment") or "Viral Moment"
        hook = _first_non_empty(item.get("hook"), title) or title
        reason = _first_non_empty(item.get("reason"), "Complete narrative arc with high engagement.") or ""

        normalized.append(
            ClipCandidate(
                clip_id="pending",
                title=title,
                hook=hook,
                start=start,
                end=end,
                duration=duration,
                viral_score=score,
                reason=reason,
                creator=creator,
                game=game,
                tags=tags,
            )
        )

    normalized.sort(key=lambda clip: (-clip.viral_score, clip.start))
    selected: list[ClipCandidate] = []
    for candidate in normalized:
        if any(_overlap_ratio(candidate.start, candidate.end, prev.start, prev.end) > 0.5 for prev in selected):
            continue
        idx = len(selected) + 1
        selected.append(candidate.model_copy(update={"clip_id": f"clip_{idx:02d}"}))
        if len(selected) >= max_clips:
            break
    return selected


def _score_window_text(text: str, duration: float, *, speech_coverage: float = 1.0) -> float:
    lowered = text.lower()
    keyword_hits = sum(1 for kw in _ENERGY_KEYWORDS if kw in lowered)
    punctuation_bonus = min(10.0, text.count("!") * 2.5 + text.count("?") * 2.0)
    words = len(text.split())
    pace = words / max(1.0, duration)
    pace_bonus = min(14.0, pace * 5.0)
    sweet_spot_bonus = 8.0 if 35.0 <= duration <= 85.0 else 4.0
    dead_air_penalty = 14.0 if speech_coverage < 0.45 else 0.0
    score = 58.0 + keyword_hits * 4.0 + punctuation_bonus + pace_bonus + sweet_spot_bonus - dead_air_penalty
    return round(max(10.0, min(98.0, score)), 2)


def _heuristic_select_clips(
    transcript: TranscriptResult,
    metadata: dict[str, Any],
    max_clips: int,
    min_duration: float,
    max_duration: float,
) -> list[ClipCandidate]:
    if transcript.duration < min_duration:
        return []

    creator, game, meta_tags = _extract_metadata_defaults(metadata)
    base_title = _first_non_empty(metadata.get("title"), "Highlight") or "Highlight"
    target_window = min(max_duration, max(min_duration, min(55.0, transcript.duration)))
    raw_windows: list[dict[str, Any]] = []

    if transcript.segments:
        segments = transcript.segments
        # Sample starting indices efficiently so even 10-24h transcripts (10k+ segments) run in milliseconds.
        stride = max(1, len(segments) // max(40, max_clips * 4))
        for i in range(0, len(segments), stride):
            start_seg = segments[i]
            win_start = max(0.0, start_seg.start)
            texts: list[str] = []
            speech_secs = 0.0
            win_end = win_start
            for end_seg in segments[i:]:
                candidate_end = min(transcript.duration, end_seg.end)
                if candidate_end - win_start > max_duration:
                    break
                texts.append(end_seg.text)
                speech_secs += max(0.0, end_seg.end - end_seg.start)
                win_end = candidate_end
                if win_end - win_start >= target_window:
                    break

            span = win_end - win_start
            if span < min_duration or span > max_duration:
                continue

            combined_text = " ".join(t for t in texts if t).strip() or start_seg.text
            coverage = min(1.0, speech_secs / max(1.0, span))
            hook = start_seg.text.strip() or base_title
            raw_windows.append(
                {
                    "title": f"{base_title} - {hook[:48].rstrip('.!?')}",
                    "hook": hook,
                    "start": win_start,
                    "end": win_end,
                    "viral_score": _score_window_text(combined_text, span, speech_coverage=coverage),
                    "reason": (
                        "Heuristic sentence-aligned selection based on speech density, "
                        "reaction markers, and complete narrative span."
                    ),
                    "creator": creator,
                    "game": game,
                    "tags": _dedupe_tags([game, creator, *meta_tags[:3], "shorts"]),
                }
            )

    if not raw_windows:
        step = max(min_duration, min(max_duration, transcript.duration / max(1, max_clips)))
        cursor = 0.0
        while cursor + min_duration <= transcript.duration + 1e-6 and len(raw_windows) < max_clips * 2:
            win_end = min(transcript.duration, cursor + step)
            snippet = transcript.text[:80].strip() or base_title
            raw_windows.append(
                {
                    "title": f"{base_title} Part {len(raw_windows) + 1}",
                    "hook": snippet,
                    "start": round(cursor, 3),
                    "end": round(win_end, 3),
                    "viral_score": 74.0,
                    "reason": "Heuristic fallback window covering transcript timeline.",
                    "creator": creator,
                    "game": game,
                    "tags": _dedupe_tags([game, creator, *meta_tags[:3], "shorts"]),
                }
            )
            cursor = win_end

    return validate_and_normalize_candidates(
        raw_windows,
        transcript,
        metadata,
        top_creator=creator,
        top_game=game,
        max_clips=max_clips,
        min_duration=min_duration,
        max_duration=max_duration,
    )


def _chunk_transcript_windows(
    transcript: TranscriptResult,
    window_seconds: float = _DEFAULT_WINDOW_SECONDS,
    overlap_seconds: float = _DEFAULT_OVERLAP_SECONDS,
) -> list[tuple[float, float, TranscriptResult]]:
    """Split long VOD transcripts into overlapping 20-30 min windows preserving absolute timestamps."""
    total_dur = max(0.0, float(transcript.duration))
    if total_dur <= _LONG_TRANSCRIPT_THRESHOLD_SECONDS:
        return [(0.0, total_dur, transcript)]

    win_len = max(300.0, float(window_seconds))
    overlap = max(0.0, min(win_len * 0.5, float(overlap_seconds)))
    step = max(60.0, win_len - overlap)

    windows: list[tuple[float, float, TranscriptResult]] = []
    cursor = 0.0
    while cursor < total_dur - 1.0:
        win_start = round(cursor, 3)
        win_end = round(min(total_dur, win_start + win_len), 3)

        win_segments = [
            seg
            for seg in transcript.segments
            if seg.end > win_start and seg.start < win_end
        ]
        win_words = [
            w
            for w in transcript.words
            if w.end > win_start and w.start < win_end
        ]
        win_text = (
            " ".join(seg.text for seg in win_segments if seg.text).strip()
            if win_segments
            else transcript.text
        )
        if win_segments or win_words or win_text:
            windows.append(
                (
                    win_start,
                    win_end,
                    TranscriptResult(
                        language=transcript.language,
                        duration=total_dur,
                        text=win_text,
                        segments=win_segments,
                        words=win_words,
                    ),
                )
            )
        if win_end >= total_dur - 1e-6:
            break
        cursor += step

    return windows


def _gemini_candidate_models(settings: Settings) -> list[str]:
    models: list[str] = []
    for raw in [settings.GEMINI_MODEL, *(settings.GEMINI_FALLBACK_MODELS or [])]:
        cleaned = str(raw).strip()
        if cleaned and cleaned not in models:
            models.append(cleaned)
    return models or ["gemini-3.5-flash-lite"]


@dataclass(frozen=True)
class _PostJsonResult:
    parsed: tuple[dict[str, Any], list[dict[str, Any]]] | None
    error: str | None
    try_next_model: bool
    payload_too_large: bool = False


def is_model_circuit_breaker_trigger(status_code: int, body_text: str) -> tuple[bool, str | None]:
    """Return (True, reason) for permanent/daily model errors (HTTP 404 or daily-quota HTTP 429)."""
    if status_code == 404:
        return True, "HTTP 404 (model not found or retired)"
    if status_code == 429 and _DAILY_QUOTA_429_PATTERN.search(body_text or ""):
        return True, "HTTP 429 daily quota exhausted"
    return False, None


def is_payload_too_large_error(status_code: int, body_text: str) -> bool:
    """Return True for HTTP 413 or explicit request/TPM/context size rejections."""
    if status_code == 413:
        return True
    if status_code in {400, 429} and _PAYLOAD_TOO_LARGE_PATTERN.search(body_text or ""):
        return True
    return False


def _estimate_prompt_tokens(prompt: str, extra_text: str = "") -> int:
    combined = f"{extra_text}\n{prompt}" if extra_text else prompt
    word_est = int(len(combined.split()) * 1.45)
    char_est = math.ceil(len(combined) / 3.2)
    return max(word_est, char_est)


def _split_transcript_window(
    window_transcript: TranscriptResult,
    window_start: float,
    window_end: float,
    *,
    max_duration: float,
) -> list[tuple[float, float, TranscriptResult]]:
    """Split an oversized transcript window into two strictly smaller overlapping halves."""
    orig_formatted_len = len(_format_transcript_for_prompt(window_transcript))
    total_dur = max(window_transcript.duration, window_end)
    segs = window_transcript.segments
    words = window_transcript.words

    if len(segs) >= 2:
        span = max(0.1, window_end - window_start)
        mid_time = window_start + span / 2.0
        overlap = min(max_duration * 0.75, span * 0.15) if span > max_duration * 2.2 else 0.0
        time_ranges = (
            (window_start, min(window_end, round(mid_time + overlap, 3))),
            (max(window_start, round(mid_time - overlap, 3)), window_end),
        )
        sub_windows: list[tuple[float, float, TranscriptResult]] = []
        valid_time_split = True
        for sub_start, sub_end in time_ranges:
            sub_segs = [s for s in segs if s.end > sub_start and s.start < sub_end]
            if not sub_segs or len(sub_segs) >= len(segs):
                valid_time_split = False
                break
            sub_words = [w for w in words if w.end > sub_start and w.start < sub_end]
            sub_text = " ".join(s.text for s in sub_segs if s.text).strip()
            sub_tx = TranscriptResult(
                language=window_transcript.language,
                duration=total_dur,
                text=sub_text,
                segments=sub_segs,
                words=sub_words,
            )
            if len(_format_transcript_for_prompt(sub_tx)) >= int(orig_formatted_len * 0.90):
                valid_time_split = False
                break
            sub_windows.append((sub_start, sub_end, sub_tx))
        if valid_time_split and len(sub_windows) == 2:
            return sub_windows

        # Fallback: split cleanly by segment index (or char weight) when timestamps cluster unevenly.
        mid_idx = len(segs) // 2
        left_segs = segs[:mid_idx]
        right_segs = segs[mid_idx:]
        if left_segs and right_segs:
            left_end = min(window_end, max(window_start + 0.1, left_segs[-1].end))
            right_start = max(window_start, min(window_end - 0.1, right_segs[0].start))
            out: list[tuple[float, float, TranscriptResult]] = []
            for s_start, s_end, s_list in (
                (window_start, max(left_end, window_start + 0.1), left_segs),
                (right_start, max(window_end, right_start + 0.1), right_segs),
            ):
                s_words = [w for w in words if w.end > s_start and w.start < s_end]
                s_text = " ".join(s.text for s in s_list if s.text).strip()
                out.append(
                    (
                        round(s_start, 3),
                        round(s_end, 3),
                        TranscriptResult(
                            language=window_transcript.language,
                            duration=total_dur,
                            text=s_text,
                            segments=s_list,
                            words=s_words,
                        ),
                    )
                )
            return out

    if len(words) >= 4:
        mid_w = len(words) // 2
        left_words = words[:mid_w]
        right_words = words[mid_w:]
        left_end = min(window_end, max(window_start + 0.1, left_words[-1].end))
        right_start = max(window_start, min(window_end - 0.1, right_words[0].start))
        return [
            (
                round(window_start, 3),
                round(left_end, 3),
                TranscriptResult(
                    language=window_transcript.language,
                    duration=total_dur,
                    text=" ".join(w.word for w in left_words).strip(),
                    segments=[],
                    words=left_words,
                ),
            ),
            (
                round(right_start, 3),
                round(window_end, 3),
                TranscriptResult(
                    language=window_transcript.language,
                    duration=total_dur,
                    text=" ".join(w.word for w in right_words).strip(),
                    segments=[],
                    words=right_words,
                ),
            ),
        ]

    raw_text = (window_transcript.text or (segs[0].text if segs else "")).strip()
    if len(raw_text) >= 120:
        half = len(raw_text) // 2
        split_at = raw_text.rfind(" ", 0, half)
        if split_at <= 0:
            split_at = half
        left_text = raw_text[:split_at].strip()
        right_text = raw_text[split_at:].strip()
        if left_text and right_text:
            ratio = len(left_text) / float(len(raw_text))
            mid_t = round(window_start + (window_end - window_start) * ratio, 3)
            seg_base_id = segs[0].id if segs else 0
            return [
                (
                    round(window_start, 3),
                    mid_t,
                    TranscriptResult(
                        language=window_transcript.language,
                        duration=total_dur,
                        text=left_text,
                        segments=[
                            TranscriptSegment(id=seg_base_id, start=round(window_start, 3), end=mid_t, text=left_text)
                        ]
                        if segs
                        else [],
                    ),
                ),
                (
                    mid_t,
                    round(window_end, 3),
                    TranscriptResult(
                        language=window_transcript.language,
                        duration=total_dur,
                        text=right_text,
                        segments=[
                            TranscriptSegment(
                                id=seg_base_id + 1, start=mid_t, end=round(window_end, 3), text=right_text
                            )
                        ]
                        if segs
                        else [],
                    ),
                ),
            ]

    return []


def _parse_retry_after_seconds(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        return max(0.2, min(60.0, float(header_value.strip())))
    except ValueError:
        return None


def _compute_backoff_delay(
    retry_idx: int,
    retry_delays: tuple[float, ...],
    retry_after: float | None = None,
) -> float:
    base = retry_delays[min(retry_idx, len(retry_delays) - 1)]
    jittered = base * random.uniform(0.85, 1.15)
    if retry_after is not None:
        return round(min(60.0, max(jittered, retry_after)), 3)
    return round(jittered, 3)


def _post_json_with_retry(
    *,
    provider_name: str,
    model_name: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    active_client: httpx.Client,
    parse_fn: Callable[[dict[str, Any]], tuple[dict[str, Any], list[dict[str, Any]]]],
    sleep_fn: Callable[[float], None],
    max_retries: int,
    retry_delays: tuple[float, ...],
    disabled_models: set[str] | None = None,
) -> _PostJsonResult:
    """POST JSON payload with per-job circuit breaker (404 / daily 429), 413 short-circuit, and backoff."""
    if disabled_models is not None and model_name in disabled_models:
        return _PostJsonResult(
            None,
            f"{provider_name} model '{model_name}' skipped (circuit-breaker disabled).",
            True,
            False,
        )

    last_error = ""
    last_retryable = False
    total_attempts = max(1, max_retries + 1)

    for attempt in range(total_attempts):
        try:
            response = active_client.post(url, headers=headers, json=payload)
            if response.status_code >= 400:
                detail = response.text.strip()[:500]
                if is_payload_too_large_error(response.status_code, detail):
                    err = (
                        f"{provider_name} API ({model_name}) returned HTTP "
                        f"{response.status_code} (payload/TPM limit): {detail[:260]}"
                    )
                    logger.warning(
                        "%s; skipping identical retries so caller can shrink window or switch model.",
                        err,
                    )
                    return _PostJsonResult(None, err, True, True)

                trip_breaker, breaker_reason = is_model_circuit_breaker_trigger(response.status_code, detail)
                if trip_breaker:
                    err = (
                        f"{provider_name} API ({model_name}) returned HTTP {response.status_code} "
                        f"[{breaker_reason}]: {detail[:260]}"
                    )
                    if disabled_models is not None:
                        disabled_models.add(model_name)
                    logger.warning("Circuit breaker disabled %s model '%s': %s", provider_name, model_name, err)
                    return _PostJsonResult(None, err, True, False)

                if response.status_code in _RETRYABLE_STATUS_CODES:
                    last_error = (
                        f"{provider_name} API ({model_name}) returned HTTP "
                        f"{response.status_code}: {detail[:300]}"
                    )
                    last_retryable = True
                    if attempt < max_retries:
                        delay = _compute_backoff_delay(
                            attempt,
                            retry_delays,
                            _parse_retry_after_seconds(response.headers.get("Retry-After")),
                        )
                        logger.warning("%s; retrying in %.2fs (%d/%d).", last_error, delay, attempt + 1, max_retries)
                        sleep_fn(delay)
                        continue
                    return _PostJsonResult(None, last_error, True, False)

                err = f"{provider_name} API ({model_name}) returned HTTP {response.status_code}: {detail[:300]}"
                return _PostJsonResult(None, err, False, False)

            response_data = response.json()
            if not isinstance(response_data, dict):
                raise ClipSelectionError(f"{provider_name} API response must be a JSON object.")
            return _PostJsonResult(parse_fn(response_data), None, False, False)
        except (httpx.HTTPError, ValueError) as exc:
            last_error = f"{provider_name} clip selection request ({model_name}) failed: {exc}"
            last_retryable = True
            if attempt < max_retries:
                delay = _compute_backoff_delay(attempt, retry_delays)
                logger.warning("%s; retrying in %.2fs (%d/%d).", last_error, delay, attempt + 1, max_retries)
                sleep_fn(delay)
                continue
            return _PostJsonResult(None, last_error, True, False)

    return _PostJsonResult(
        None,
        last_error or f"{provider_name} request failed for model {model_name}",
        last_retryable,
        False,
    )


def _groq_candidate_models(settings: Settings) -> list[str]:
    models: list[str] = []
    for raw in [settings.GROQ_MODEL, *(settings.GROQ_FALLBACK_MODELS or [])]:
        cleaned = str(raw).strip()
        if cleaned and cleaned not in models:
            models.append(cleaned)
    return models or ["openai/gpt-oss-120b"]


def _build_groq_payload(
    transcript: TranscriptResult,
    metadata: dict[str, Any],
    max_clips: int,
    min_duration: float,
    max_duration: float,
    model_name: str,
    *,
    window_start: float = 0.0,
    window_end: float | None = None,
) -> dict[str, Any]:
    prompt = _build_selection_prompt(
        transcript,
        metadata,
        max_clips,
        min_duration,
        max_duration,
        window_start=window_start,
        window_end=window_end,
    )
    system_instruction = (
        "Respond strictly with a single valid JSON object matching this schema: "
        '{"creator": string|null, "game": string|null, "clips": [{"title": string, "hook": string, '
        '"start": number, "end": number, "viral_score": number, "reason": string, '
        '"creator": string|null, "game": string|null, "tags": string[]}]}.'
    )
    return {
        "model": model_name,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ],
    }


def _run_provider_chain(
    provider: Literal["groq", "gemini"],
    window_transcript: TranscriptResult,
    metadata: dict[str, Any],
    settings: Settings,
    active_client: httpx.Client,
    *,
    max_clips: int,
    min_duration: float,
    max_duration: float,
    window_start: float,
    window_end: float,
    sleep_fn: Callable[[float], None],
    max_retries: int,
    retry_delays: tuple[float, ...],
    disabled_models: set[str],
    split_depth: int = 0,
) -> tuple[tuple[dict[str, Any], list[dict[str, Any]]] | None, str | None, list[tuple[str, str]]]:
    """Try each enabled model for a provider, auto-splitting on Groq TPM/413 and honoring circuit breakers."""

    def _split_and_run_subwindows(
        reason_label: str,
    ) -> tuple[tuple[dict[str, Any], list[dict[str, Any]]] | None, str | None, list[tuple[str, str]]] | None:
        if split_depth >= _MAX_413_SPLIT_DEPTH:
            return None
        sub_windows = _split_transcript_window(
            window_transcript,
            window_start,
            window_end,
            max_duration=max_duration,
        )
        if len(sub_windows) < 2:
            return None
        logger.warning(
            "%s window %.0f-%.0fs (%s); splitting into %d smaller sub-windows (depth %d/%d).",
            provider,
            window_start,
            window_end,
            reason_label,
            len(sub_windows),
            split_depth + 1,
            _MAX_413_SPLIT_DEPTH,
        )
        sub_max_clips = max(2, min(max_clips, math.ceil(max_clips / len(sub_windows)) + 1))
        combined_clips: list[dict[str, Any]] = []
        sub_failures: list[tuple[str, str]] = []
        sub_creator: str | None = None
        sub_game: str | None = None
        last_used_model: str | None = None
        sub_successes = 0
        for sub_s, sub_e, sub_tx in sub_windows:
            sub_parsed, sub_model, sub_err = _run_provider_chain(
                provider,
                sub_tx,
                metadata,
                settings,
                active_client,
                max_clips=sub_max_clips,
                min_duration=min_duration,
                max_duration=max_duration,
                window_start=sub_s,
                window_end=sub_e,
                sleep_fn=sleep_fn,
                max_retries=max_retries,
                retry_delays=retry_delays,
                disabled_models=disabled_models,
                split_depth=split_depth + 1,
            )
            sub_failures.extend(sub_err)
            if sub_parsed is not None:
                sub_successes += 1
                last_used_model = sub_model or last_used_model
                top_obj, clips_list = sub_parsed
                sub_creator = sub_creator or _first_non_empty(top_obj.get("creator"))
                sub_game = sub_game or _first_non_empty(top_obj.get("game"))
                combined_clips.extend(clips_list)

        if sub_successes > 0:
            merged_top = {"creator": sub_creator, "game": sub_game, "clips": combined_clips}
            return (merged_top, combined_clips), last_used_model, sub_failures
        return None, None, sub_failures

    if provider == "groq":
        provider_label = "Groq"
        models = _groq_candidate_models(settings)
        enabled_models = [m for m in models if m not in disabled_models]
        if not enabled_models:
            return (
                None,
                None,
                [(m, f"{provider_label} model '{m}' skipped (circuit-breaker disabled).") for m in models],
            )
        headers = {
            "Authorization": f"Bearer {settings.GROQ_API_KEY.strip()}",
            "Content-Type": "application/json",
        }
        parse_fn = _parse_groq_chat_json
        shared_gemini_payload: dict[str, Any] | None = None

        max_input_tokens = max(500, int(getattr(settings, "GROQ_MAX_INPUT_TOKENS", 5500)))
        sample_payload = _build_groq_payload(
            window_transcript,
            metadata,
            max_clips,
            min_duration,
            max_duration,
            enabled_models[0],
            window_start=window_start,
            window_end=window_end,
        )
        est_tokens = _estimate_prompt_tokens(
            str(sample_payload["messages"][1]["content"]),
            str(sample_payload["messages"][0]["content"]),
        )
        if est_tokens > max_input_tokens:
            proactive = _split_and_run_subwindows(f"~{est_tokens} est tokens > {max_input_tokens} budget")
            if proactive is not None and proactive[0] is not None:
                return proactive
    else:
        provider_label = "Gemini"
        models = _gemini_candidate_models(settings)
        headers = {
            "x-goog-api-key": settings.GEMINI_API_KEY.strip(),
            "Content-Type": "application/json",
        }
        parse_fn = _parse_gemini_json
        shared_gemini_payload = _build_gemini_payload(
            window_transcript,
            metadata,
            max_clips,
            min_duration,
            max_duration,
            window_start=window_start,
            window_end=window_end,
        )

    failures: list[tuple[str, str]] = []
    split_attempted_on_413 = False
    for idx, model_name in enumerate(models):
        if model_name in disabled_models:
            continue

        if provider == "groq":
            url = _groq_chat_url(settings.GROQ_BASE_URL)
            payload = _build_groq_payload(
                window_transcript,
                metadata,
                max_clips,
                min_duration,
                max_duration,
                model_name,
                window_start=window_start,
                window_end=window_end,
            )
        else:
            url = _gemini_generate_url(settings.GEMINI_BASE_URL, model_name)
            assert shared_gemini_payload is not None
            payload = shared_gemini_payload

        res = _post_json_with_retry(
            provider_name=provider_label,
            model_name=model_name,
            url=url,
            headers=headers,
            payload=payload,
            active_client=active_client,
            parse_fn=parse_fn,
            sleep_fn=sleep_fn,
            max_retries=max_retries,
            retry_delays=retry_delays,
            disabled_models=disabled_models,
        )
        if res.parsed is not None:
            return res.parsed, model_name, failures

        if res.error:
            failures.append((model_name, res.error))

        if res.payload_too_large and not split_attempted_on_413:
            split_attempted_on_413 = True
            reactive = _split_and_run_subwindows(f"HTTP 413 on {model_name}")
            if reactive is not None:
                reactive_parsed, reactive_model, reactive_failures = reactive
                if reactive_parsed is not None:
                    return reactive_parsed, reactive_model, failures + reactive_failures

        if not res.try_next_model:
            break
        if idx + 1 < len(models):
            logger.warning(
                "%s model '%s' failed (%s); switching to next fallback model.",
                provider_label,
                model_name,
                res.error,
            )

    return None, None, failures


def _request_window(
    window_transcript: TranscriptResult,
    metadata: dict[str, Any],
    settings: Settings,
    active_client: httpx.Client,
    *,
    max_clips: int,
    min_duration: float,
    max_duration: float,
    window_start: float,
    window_end: float,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_retries: int = _DEFAULT_GEMINI_MAX_RETRIES,
    retry_delays: tuple[float, ...] = _DEFAULT_GEMINI_RETRY_DELAYS,
    warnings_out: list[str] | None = None,
    disabled_models: set[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    breaker_set = disabled_models if disabled_models is not None else set()
    primary: Literal["groq", "gemini"] = "groq" if settings.LLM_PRIMARY_PROVIDER == "groq" else "gemini"
    provider_order: tuple[Literal["groq", "gemini"], ...] = (
        ("groq", "gemini") if primary == "groq" else ("gemini", "groq")
    )
    available_providers = [
        prov
        for prov in provider_order
        if (settings.GROQ_API_KEY.strip() if prov == "groq" else settings.GEMINI_API_KEY.strip())
    ]

    all_failures: list[tuple[str, str, str]] = []
    for prov_idx, prov in enumerate(available_providers):
        parsed, used_model, failures = _run_provider_chain(
            prov,
            window_transcript,
            metadata,
            settings,
            active_client,
            max_clips=max_clips,
            min_duration=min_duration,
            max_duration=max_duration,
            window_start=window_start,
            window_end=window_end,
            sleep_fn=sleep_fn,
            max_retries=max_retries,
            retry_delays=retry_delays,
            disabled_models=breaker_set,
        )
        for failed_model, err in failures:
            all_failures.append((prov, failed_model, err))

        if parsed is not None:
            if all_failures and warnings_out is not None and used_model is not None:
                first_prov, first_model, first_err = all_failures[0]
                note = (
                    f"LLM primary {first_prov} model '{first_model}' failed ({first_err}); "
                    f"used fallback {prov} model '{used_model}'."
                )
                if note not in warnings_out:
                    warnings_out.append(note)
            return parsed

        if prov_idx + 1 < len(available_providers):
            logger.warning(
                "Provider '%s' exhausted for window %.0f-%.0fs; falling back to '%s'.",
                prov,
                window_start,
                window_end,
                available_providers[prov_idx + 1],
            )

    last_err = all_failures[-1][2] if all_failures else "LLM clip selection request failed."
    raise ClipSelectionError(last_err)


def _request_gemini_window(
    window_transcript: TranscriptResult,
    metadata: dict[str, Any],
    settings: Settings,
    active_client: httpx.Client,
    *,
    max_clips: int,
    min_duration: float,
    max_duration: float,
    window_start: float,
    window_end: float,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_retries: int = _DEFAULT_GEMINI_MAX_RETRIES,
    retry_delays: tuple[float, ...] = _DEFAULT_GEMINI_RETRY_DELAYS,
    warnings_out: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Backward-compatible wrapper around :func:`_request_window`."""
    return _request_window(
        window_transcript,
        metadata,
        settings,
        active_client,
        max_clips=max_clips,
        min_duration=min_duration,
        max_duration=max_duration,
        window_start=window_start,
        window_end=window_end,
        sleep_fn=sleep_fn,
        max_retries=max_retries,
        retry_delays=retry_delays,
        warnings_out=warnings_out,
    )


def select_viral_clips(
    transcript: TranscriptResult,
    metadata: dict[str, Any],
    settings: Settings,
    max_clips: int | None = None,
    min_duration: float | None = None,
    max_duration: float | None = None,
    client: httpx.Client | None = None,
    *,
    allow_heuristic_fallback: bool | None = None,
    warnings_out: list[str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    window_pace_seconds: float | None = None,
    max_retries: int | None = None,
    retry_delays: tuple[float, ...] | None = None,
) -> list[ClipCandidate]:
    """Select 35-120s viral clips via configured primary LLM provider with circuit-breaker fallback."""
    min_dur = float(settings.MIN_CLIP_SECONDS if min_duration is None else min_duration)
    max_dur = float(settings.MAX_CLIP_SECONDS if max_duration is None else max_duration)
    if min_dur <= 0 or max_dur < min_dur:
        raise ClipSelectionError(f"Invalid clip duration bounds: min={min_dur}, max={max_dur}.")

    eff_pace = float(settings.GEMINI_WINDOW_PACE_SECONDS if window_pace_seconds is None else window_pace_seconds)
    eff_max_retries = int(settings.GEMINI_MAX_RETRIES if max_retries is None else max_retries)
    eff_retry_delays = tuple(settings.GEMINI_RETRY_DELAYS if retry_delays is None else retry_delays)
    if not eff_retry_delays:
        eff_retry_delays = _DEFAULT_GEMINI_RETRY_DELAYS

    resolved_max = compute_auto_max_clips(transcript.duration) if max_clips is None else int(max_clips)
    if resolved_max < 1:
        return []
    if transcript.duration < min_dur:
        return []

    use_fallback = settings.DRY_RUN if allow_heuristic_fallback is None else allow_heuristic_fallback
    has_groq = bool(settings.GROQ_API_KEY.strip())
    has_gemini = bool(settings.GEMINI_API_KEY.strip())
    if not has_groq and not has_gemini:
        if use_fallback:
            if warnings_out is not None:
                warnings_out.append(
                    f"GROQ_API_KEY and GEMINI_API_KEY are missing; used heuristic {min_dur:.0f}-{max_dur:.0f}s "
                    "sentence-aligned fallback selector."
                )
            return _heuristic_select_clips(transcript, metadata, resolved_max, min_dur, max_dur)
        raise ClipSelectionError(
            "Both GROQ_API_KEY and GEMINI_API_KEY are missing; set an API key or enable DRY_RUN fallback."
        )

    windows = _chunk_transcript_windows(transcript)
    per_window_max = (
        resolved_max
        if len(windows) <= 1
        else max(3, min(10, math.ceil(resolved_max / len(windows)) + 2))
    )

    own_client = client is None
    active_client = client or httpx.Client(timeout=httpx.Timeout(90.0, connect=15.0))
    disabled_models: set[str] = set()
    all_raw_clips: list[dict[str, Any]] = []
    top_creator: str | None = None
    top_game: str | None = None
    succeeded_windows = 0
    window_errors: list[str] = []

    try:
        for idx, (win_start, win_end, win_transcript) in enumerate(windows):
            if idx > 0 and eff_pace > 0:
                sleep_fn(eff_pace)
            try:
                top_obj, raw_clips = _request_window(
                    win_transcript,
                    metadata,
                    settings,
                    active_client,
                    max_clips=per_window_max,
                    min_duration=min_dur,
                    max_duration=max_dur,
                    window_start=win_start,
                    window_end=win_end,
                    sleep_fn=sleep_fn,
                    max_retries=eff_max_retries,
                    retry_delays=eff_retry_delays,
                    warnings_out=warnings_out,
                    disabled_models=disabled_models,
                )
                succeeded_windows += 1
                top_creator = top_creator or _first_non_empty(top_obj.get("creator"))
                top_game = top_game or _first_non_empty(top_obj.get("game"))
                all_raw_clips.extend(raw_clips)
            except ClipSelectionError as exc:
                window_errors.append(f"window {idx + 1}/{len(windows)} ({win_start:.0f}-{win_end:.0f}s): {exc}")
    finally:
        if own_client:
            active_client.close()

    if succeeded_windows == 0:
        err_summary = window_errors[0] if window_errors else "LLM selection failed."
        if use_fallback:
            if warnings_out is not None:
                warnings_out.append(
                    f"LLM clip selection failed ({err_summary}); fell back to heuristic "
                    f"{min_dur:.0f}-{max_dur:.0f}s selector."
                )
            return _heuristic_select_clips(transcript, metadata, resolved_max, min_dur, max_dur)
        raise ClipSelectionError(err_summary)

    if window_errors and warnings_out is not None:
        warnings_out.append(
            f"LLM failed on {len(window_errors)}/{len(windows)} transcript window(s): {window_errors[0]}"
        )

    return validate_and_normalize_candidates(
        all_raw_clips,
        transcript,
        metadata,
        top_creator=top_creator,
        top_game=top_game,
        max_clips=resolved_max,
        min_duration=min_dur,
        max_duration=max_dur,
    )
