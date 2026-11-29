"""Cross-platform peak-hour learning engine and smart drip-slot scheduler."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any

SUPPORTED_ANALYTICS_PLATFORMS: tuple[str, ...] = ("youtube", "facebook", "tiktok", "instagram")
DEFAULT_OPTIMAL_HOURS: tuple[int, ...] = (11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23)
MAX_PEAK_JITTER_MINUTES = 25


def _resolve_local_tz(local_tz: tzinfo | None = None) -> tzinfo:
    if local_tz is not None:
        return local_tz
    return datetime.now().astimezone().tzinfo or timezone.utc


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_timestamp_utc(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime, returning None if invalid."""
    if isinstance(value, datetime):
        return _to_utc(value)
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return _to_utc(parsed)


def _extract_video_platform_views(video: dict[str, Any]) -> dict[str, int]:
    """Extract numeric view counts per supported platform from an analytics video record."""
    out: dict[str, int] = {}
    platforms = video.get("platforms")
    if isinstance(platforms, dict):
        for plat_raw, metrics in platforms.items():
            plat = str(plat_raw).strip().lower()
            if plat not in SUPPORTED_ANALYTICS_PLATFORMS or not isinstance(metrics, dict):
                continue
            raw_views = metrics.get("views")
            if raw_views is None or isinstance(raw_views, bool):
                continue
            try:
                out[plat] = max(0, int(float(raw_views)))
            except (TypeError, ValueError):
                continue
        if out:
            return out

    # Support flat single-platform analytics dicts as fallback input.
    plat = str(video.get("platform") or "").strip().lower()
    raw_views = video.get("views")
    if plat in SUPPORTED_ANALYTICS_PLATFORMS and raw_views is not None and not isinstance(raw_views, bool):
        try:
            out[plat] = max(0, int(float(raw_views)))
        except (TypeError, ValueError):
            pass
    return out


def _select_active_top_hours(hourly_breakdown: list[dict[str, Any]]) -> list[int]:
    """Select the highest-performing optimal hours once enough analytics samples are gathered."""
    scored = [entry for entry in hourly_breakdown if entry["posts_count"] > 0]
    if not scored:
        return list(DEFAULT_OPTIMAL_HOURS)

    scored.sort(
        key=lambda item: (
            -float(item["normalized_score"]),
            -float(item["avg_views"]),
            -int(item["posts_count"]),
            int(item["hour"]),
        )
    )
    min_keep = min(len(scored), max(1, min(6, len(scored) // 2)))
    above_avg = [entry for entry in scored if float(entry["normalized_score"]) >= 1.0][:10]
    chosen = above_avg if len(above_avg) >= min_keep else scored[:min_keep]
    return [int(entry["hour"]) for entry in chosen]


def compute_optimal_posting_hours(
    videos: Sequence[dict[str, Any]],
    *,
    min_samples: int = 12,
    smart_scheduler_enabled: bool = True,
    local_tz: tzinfo | None = None,
) -> dict[str, Any]:
    """Learn optimal local posting hours normalized evenly across all 4 platforms.

    Each platform's hourly average is normalized by that platform's overall mean views so
    high-volume channels (e.g. TikTok) do not overpower lower-volume channels (e.g. YouTube).
    While ``sample_count < min_samples``, falls back to ``mode="learning"`` with balanced
    default peak windows (local hours 11-15 and 18-23).
    """
    tz = _resolve_local_tz(local_tz)
    eff_min_samples = max(0, int(min_samples))

    clip_views_by_hour: dict[int, list[int]] = {h: [] for h in range(24)}
    plat_all_views: dict[str, list[int]] = {p: [] for p in SUPPORTED_ANALYTICS_PLATFORMS}
    plat_hour_views: dict[str, dict[int, list[int]]] = {
        p: {h: [] for h in range(24)} for p in SUPPORTED_ANALYTICS_PLATFORMS
    }
    sample_count = 0

    for video in videos:
        if not isinstance(video, dict):
            continue
        pub_dt = parse_timestamp_utc(video.get("published_at"))
        if pub_dt is None:
            continue
        plat_views = _extract_video_platform_views(video)
        if not plat_views:
            continue

        local_hour = pub_dt.astimezone(tz).hour
        sample_count += 1
        clip_views_by_hour[local_hour].append(sum(plat_views.values()))
        for plat, views in plat_views.items():
            plat_all_views[plat].append(views)
            plat_hour_views[plat][local_hour].append(views)

    plat_overall_avg: dict[str, float] = {
        plat: (sum(vals) / len(vals)) if vals else 0.0 for plat, vals in plat_all_views.items()
    }

    hourly_breakdown: list[dict[str, Any]] = []
    for hour in range(24):
        platform_breakdown: dict[str, dict[str, Any]] = {}
        norm_scores: list[float] = []

        for plat in SUPPORTED_ANALYTICS_PLATFORMS:
            vals = plat_hour_views[plat][hour]
            if not vals:
                continue
            p_count = len(vals)
            p_avg = sum(vals) / p_count
            overall = plat_overall_avg[plat]
            p_norm = (p_avg / overall) if overall > 0.0 else 0.0
            norm_scores.append(p_norm)
            platform_breakdown[plat] = {
                "avg_views": round(p_avg, 2),
                "posts_count": p_count,
                "normalized_score": round(p_norm, 4),
            }

        clip_vals = clip_views_by_hour[hour]
        posts_count = len(clip_vals)
        avg_views = round(sum(clip_vals) / posts_count, 2) if posts_count else 0.0
        agg_norm = round(sum(norm_scores) / len(norm_scores), 4) if norm_scores else 0.0

        hourly_breakdown.append(
            {
                "hour": hour,
                "label": f"{hour:02d}:00",
                "normalized_score": agg_norm,
                "avg_views": avg_views,
                "posts_count": posts_count,
                "is_optimal": False,
                "platform_breakdown": platform_breakdown,
            }
        )

    if sample_count < eff_min_samples or sample_count == 0:
        mode = "learning"
        top_hours = list(DEFAULT_OPTIMAL_HOURS)
    else:
        mode = "active"
        top_hours = _select_active_top_hours(hourly_breakdown)

    top_set = set(top_hours)
    for row in hourly_breakdown:
        row["is_optimal"] = row["hour"] in top_set

    return {
        "mode": mode,
        "sample_count": sample_count,
        "min_samples": eff_min_samples,
        "smart_scheduler_enabled": bool(smart_scheduler_enabled),
        "top_hours": top_hours,
        "hourly_breakdown": hourly_breakdown,
    }


def _resolve_jitter_minutes(
    *,
    jitter_minutes: int | None = None,
    jitter_fn: Callable[[int, int], int] | None = None,
) -> int:
    if jitter_minutes is not None:
        raw = int(jitter_minutes)
    elif jitter_fn is not None:
        raw = int(jitter_fn(0, MAX_PEAK_JITTER_MINUTES))
    else:
        raw = random.randint(0, MAX_PEAK_JITTER_MINUTES)
    return max(0, min(MAX_PEAK_JITTER_MINUTES, raw))


def find_next_optimal_slot(
    candidate_utc: datetime,
    *,
    optimal_hours: Sequence[int],
    min_allowed_utc: datetime,
    local_tz: tzinfo | None = None,
    jitter_minutes: int | None = None,
    jitter_fn: Callable[[int, int], int] | None = None,
) -> datetime:
    """Keep candidate time if inside an optimal hour, else nudge to next optimal hour start + jitter."""
    floor_utc = max(_to_utc(candidate_utc), _to_utc(min_allowed_utc))
    tz = _resolve_local_tz(local_tz)
    local_baseline = floor_utc.astimezone(tz)
    hours = sorted({int(h) for h in optimal_hours if 0 <= int(h) <= 23}) or list(DEFAULT_OPTIMAL_HOURS)

    if local_baseline.hour in hours:
        return floor_utc

    later_today = [h for h in hours if h > local_baseline.hour]
    if later_today:
        target_date = local_baseline.date()
        target_hour = later_today[0]
    else:
        target_date = local_baseline.date() + timedelta(days=1)
        target_hour = hours[0]

    j_mins = _resolve_jitter_minutes(jitter_minutes=jitter_minutes, jitter_fn=jitter_fn)
    target_local = datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        target_hour,
        j_mins,
        0,
        tzinfo=tz,
    )
    return max(_to_utc(target_local), _to_utc(min_allowed_utc))


def compute_tomorrow_first_optimal_slot(
    now_utc: datetime,
    *,
    optimal_hours: Sequence[int],
    min_delay_seconds: int = 0,
    local_tz: tzinfo | None = None,
    jitter_minutes: int | None = None,
    jitter_fn: Callable[[int, int], int] | None = None,
) -> datetime:
    """Schedule tomorrow's earliest optimal hour + 0-25 minute jitter when daily cap is reached."""
    utc_now = _to_utc(now_utc)
    tz = _resolve_local_tz(local_tz)
    local_now = utc_now.astimezone(tz)
    hours = sorted({int(h) for h in optimal_hours if 0 <= int(h) <= 23}) or list(DEFAULT_OPTIMAL_HOURS)

    tomorrow_date = local_now.date() + timedelta(days=1)
    first_hour = hours[0]
    j_mins = _resolve_jitter_minutes(jitter_minutes=jitter_minutes, jitter_fn=jitter_fn)

    target_local = datetime(
        tomorrow_date.year,
        tomorrow_date.month,
        tomorrow_date.day,
        first_hour,
        j_mins,
        0,
        tzinfo=tz,
    )
    min_allowed_utc = utc_now + timedelta(seconds=max(0, int(min_delay_seconds)))
    return max(_to_utc(target_local), min_allowed_utc)


def compute_today_morning_peak_slot(
    now_utc: datetime,
    *,
    optimal_hours: Sequence[int],
    local_tz: tzinfo | None = None,
    jitter_minutes: int | None = None,
    jitter_fn: Callable[[int, int], int] | None = None,
) -> datetime:
    """Schedule today's morning optimal hour + jitter (or next optimal slot if morning already passed)."""
    utc_now = _to_utc(now_utc)
    tz = _resolve_local_tz(local_tz)
    local_now = utc_now.astimezone(tz)
    hours = sorted({int(h) for h in optimal_hours if 0 <= int(h) <= 23}) or list(DEFAULT_OPTIMAL_HOURS)

    today_date = local_now.date()
    first_hour = hours[0]
    j_mins = _resolve_jitter_minutes(jitter_minutes=jitter_minutes, jitter_fn=jitter_fn)
    morning_local = datetime(
        today_date.year,
        today_date.month,
        today_date.day,
        first_hour,
        j_mins,
        0,
        tzinfo=tz,
    )
    morning_utc = _to_utc(morning_local)
    if morning_utc > utc_now:
        return morning_utc
    return find_next_optimal_slot(
        utc_now,
        optimal_hours=hours,
        min_allowed_utc=utc_now,
        local_tz=tz,
        jitter_minutes=jitter_minutes,
        jitter_fn=jitter_fn,
    )


def compute_adaptive_drip_bounds_minutes(
    normal_min_minutes: int,
    normal_max_minutes: int,
    *,
    effective_daily_cap: int,
    max_per_day: int,
    active_hours_per_day: float = 14.0,
) -> tuple[int, int]:
    """Widen drip interval cleanly across active peak hours when effective_daily_cap < max_per_day."""
    base_min = max(0, min(int(normal_min_minutes), int(normal_max_minutes)))
    base_max = max(base_min, max(int(normal_min_minutes), int(normal_max_minutes)))
    if max_per_day <= 0 or effective_daily_cap <= 0 or effective_daily_cap >= max_per_day:
        return base_min, base_max

    avg_gap = (max(1.0, float(active_hours_per_day)) * 60.0) / float(effective_daily_cap)
    widened_min = max(base_min, int(round(avg_gap * 0.90)))
    widened_max = max(base_max, widened_min, int(round(avg_gap * 1.15)))
    return widened_min, widened_max
