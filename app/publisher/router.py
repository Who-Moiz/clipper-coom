"""Multi-platform publisher router across two Zernio accounts and persistent queue worker."""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any

from app.config import Settings, get_settings
from app.models import PublishItem
from app.publisher.optimizer import (
    DEFAULT_OPTIMAL_HOURS,
    compute_adaptive_drip_bounds_minutes,
    compute_tomorrow_first_optimal_slot,
    find_next_optimal_slot,
    parse_timestamp_utc,
)
from app.publisher.queue import PublishQueue
from app.publisher.zernio import ZernioClient, ZernioPublishError, classify_publish_halt_error

logger = logging.getLogger(__name__)

PRIMARY_ZERNIO_PLATFORMS = ("tiktok", "instagram")
SECONDARY_ZERNIO_PLATFORMS = ("youtube", "facebook")
DEFAULT_PUBLISH_PLATFORMS = ["youtube", "facebook", "tiktok", "instagram"]


class MultiPlatformPublisher:
    """Route TikTok/Instagram to primary Zernio and YouTube/Facebook to secondary Zernio."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        zernio_client: ZernioClient | None = None,
        zernio_secondary_client: ZernioClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        self.zernio_client = zernio_client or ZernioClient(
            settings=self.settings,
            api_key=self.settings.ZERNIO_API_KEY,
            provider_label="zernio",
        )
        self._owns_zernio = zernio_client is None

        self.zernio_secondary_client = zernio_secondary_client or ZernioClient(
            settings=self.settings,
            api_key=self.settings.ZERNIO_API_KEY_2,
            provider_label="zernio_2",
            youtube_id=self.settings.ZERNIO_YOUTUBE_ID,
            facebook_id=self.settings.ZERNIO_FACEBOOK_ID,
        )
        self._owns_zernio_secondary = zernio_secondary_client is None

    def close(self) -> None:
        if self._owns_zernio:
            self.zernio_client.close()
        if self._owns_zernio_secondary:
            self.zernio_secondary_client.close()

    def __enter__(self) -> MultiPlatformPublisher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _run_provider(
        self,
        *,
        item: PublishItem,
        provider_name: str,
        targets: list[str],
        invoke: Callable[[], dict[str, Any]],
        effective_dry_run: bool,
        merged_results: dict[str, dict[str, Any]],
        provider_responses: dict[str, Any],
    ) -> None:
        """Execute a Zernio account publish call with strict error isolation."""
        if not targets:
            return
        try:
            res = invoke()
            provider_responses[provider_name] = res
            p_results = res.get("platform_results") or {}
            fallback_post_id = res.get("post_id") or res.get("external_post_id")
            for target in targets:
                if target in p_results:
                    merged_results[target] = dict(p_results[target])
                else:
                    merged_results[target] = {
                        "provider": provider_name,
                        "status": "dry_run" if effective_dry_run else "published",
                        "post_id": fallback_post_id,
                    }
        except ZernioPublishError as exc:
            logger.error("%s provider failed for job %s (%s): %s", provider_name, item.job_id, targets, exc)
            provider_responses[f"{provider_name}_error"] = str(exc)
            halt_kind = exc.pause_kind or classify_publish_halt_error(str(exc), status_code=exc.status_code)
            is_halt = bool(exc.is_quota_error or halt_kind is not None)
            for target in targets:
                merged_results[target] = {
                    "provider": provider_name,
                    "status": "failed",
                    "error": str(exc),
                    "retryable": exc.retryable,
                    "quota_error": is_halt,
                    "pause_kind": halt_kind or ("quota" if is_halt else None),
                    "status_code": exc.status_code,
                }
        except Exception as exc:
            logger.exception("Unexpected %s failure for job %s (%s)", provider_name, item.job_id, targets)
            provider_responses[f"{provider_name}_error"] = str(exc)
            halt_kind = classify_publish_halt_error(str(exc), status_code=getattr(exc, "status_code", None))
            is_halt = halt_kind is not None
            for target in targets:
                merged_results[target] = {
                    "provider": provider_name,
                    "status": "failed",
                    "error": str(exc),
                    "retryable": halt_kind == "quota",
                    "quota_error": is_halt,
                    "pause_kind": halt_kind,
                }

    def publish(self, item: PublishItem) -> dict[str, Any]:
        """Publish across primary and secondary Zernio accounts with quota detection and error isolation."""
        requested = [p.strip().lower() for p in (item.platforms or DEFAULT_PUBLISH_PLATFORMS) if p.strip()]
        if not requested:
            requested = list(DEFAULT_PUBLISH_PLATFORMS)

        effective_dry_run = bool(self.settings.DRY_RUN or item.dry_run)
        merged_results: dict[str, dict[str, Any]] = {
            str(k).strip().lower(): dict(v)
            for k, v in (item.platform_results or {}).items()
            if isinstance(v, dict)
        }

        # Idempotent retry guard: never duplicate-publish a platform already published or in-flight upstream.
        pending_platforms = [
            p
            for p in requested
            if not (
                not effective_dry_run
                and merged_results.get(p, {}).get("status") in {"published", "publishing"}
            )
        ]

        secondary_targets = [p for p in pending_platforms if p in SECONDARY_ZERNIO_PLATFORMS]
        primary_targets = [p for p in pending_platforms if p in PRIMARY_ZERNIO_PLATFORMS]
        unknown_targets = [
            p
            for p in pending_platforms
            if p not in SECONDARY_ZERNIO_PLATFORMS and p not in PRIMARY_ZERNIO_PLATFORMS
        ]
        for unknown in unknown_targets:
            merged_results[unknown] = {
                "provider": "router",
                "status": "failed",
                "error": f"Unsupported publish platform: {unknown}",
                "retryable": False,
                "quota_error": False,
            }

        provider_responses: dict[str, Any] = {}

        if secondary_targets:
            self._run_provider(
                item=item,
                provider_name=self.zernio_secondary_client.provider_label,
                targets=secondary_targets,
                invoke=lambda: self.zernio_secondary_client.publish(item, platforms=secondary_targets),
                effective_dry_run=effective_dry_run,
                merged_results=merged_results,
                provider_responses=provider_responses,
            )

        quota_hit_after_secondary = any(
            merged_results.get(p, {}).get("status") == "failed"
            and (
                bool(merged_results.get(p, {}).get("quota_error"))
                or bool(merged_results.get(p, {}).get("pause_kind"))
                or classify_publish_halt_error(
                    str(merged_results.get(p, {}).get("error") or ""),
                    status_code=merged_results.get(p, {}).get("status_code"),
                )
                is not None
            )
            for p in secondary_targets
        )

        if primary_targets and not quota_hit_after_secondary:
            self._run_provider(
                item=item,
                provider_name=self.zernio_client.provider_label,
                targets=primary_targets,
                invoke=lambda: self.zernio_client.publish(item, platforms=primary_targets),
                effective_dry_run=effective_dry_run,
                merged_results=merged_results,
                provider_responses=provider_responses,
            )

        return _summarize_platform_outcomes(
            requested=requested,
            merged_results=merged_results,
            effective_dry_run=effective_dry_run,
            provider_responses=provider_responses,
        )

    def confirm_item(self, item: PublishItem) -> dict[str, Any]:
        """Poll GET /v1/posts/{post_id} for all 'publishing' platforms on *item* and summarize outcome."""
        requested = [p.strip().lower() for p in (item.platforms or DEFAULT_PUBLISH_PLATFORMS) if p.strip()]
        if not requested:
            requested = list(DEFAULT_PUBLISH_PLATFORMS)

        merged_results: dict[str, dict[str, Any]] = {
            str(k).strip().lower(): dict(v)
            for k, v in (item.platform_results or {}).items()
            if isinstance(v, dict)
        }

        groups: dict[tuple[str, str], list[str]] = {}
        for plat in requested:
            info = merged_results.get(plat, {})
            if str(info.get("status") or "").lower() != "publishing":
                continue
            post_id = str(info.get("post_id") or "").strip()
            if not post_id:
                continue
            provider_label = str(
                info.get("provider")
                or (
                    self.zernio_secondary_client.provider_label
                    if plat in SECONDARY_ZERNIO_PLATFORMS
                    else self.zernio_client.provider_label
                )
            )
            groups.setdefault((provider_label, post_id), []).append(plat)

        for (provider_label, post_id), plats in groups.items():
            client = (
                self.zernio_secondary_client
                if provider_label == self.zernio_secondary_client.provider_label
                else self.zernio_client
            )
            try:
                checked = client.check_platforms_delivery(
                    post_id,
                    plats,
                    existing_results=merged_results,
                )
                merged_results.update(checked)
            except ZernioPublishError as exc:
                if exc.retryable:
                    logger.warning(
                        "Transient error confirming Zernio post %s (%s): %s",
                        post_id,
                        provider_label,
                        exc,
                    )
                    continue
                halt_kind = exc.pause_kind or classify_publish_halt_error(str(exc), status_code=exc.status_code)
                is_halt = bool(exc.is_quota_error or halt_kind is not None)
                for plat in plats:
                    prev = merged_results.get(plat, {})
                    merged_results[plat] = {
                        **prev,
                        "provider": provider_label,
                        "status": "failed",
                        "error": str(exc),
                        "retryable": halt_kind == "quota",
                        "quota_error": is_halt,
                        "pause_kind": halt_kind,
                        "status_code": exc.status_code,
                    }

        return _summarize_platform_outcomes(
            requested=requested,
            merged_results=merged_results,
            effective_dry_run=bool(self.settings.DRY_RUN or item.dry_run),
            provider_responses={},
        )


def _summarize_platform_outcomes(
    *,
    requested: list[str],
    merged_results: dict[str, dict[str, Any]],
    effective_dry_run: bool,
    provider_responses: dict[str, Any],
) -> dict[str, Any]:
    succeeded = [
        p for p in requested if merged_results.get(p, {}).get("status") in {"published", "dry_run"}
    ]
    publishing = [p for p in requested if merged_results.get(p, {}).get("status") == "publishing"]
    failed = [p for p in requested if merged_results.get(p, {}).get("status") == "failed"]
    any_retryable = any(bool(merged_results.get(p, {}).get("retryable")) for p in failed)

    quota_platforms: list[str] = []
    halt_kinds: list[str] = []
    for p in failed:
        info = merged_results.get(p, {})
        detected_kind = info.get("pause_kind") or classify_publish_halt_error(
            str(info.get("error") or ""),
            status_code=info.get("status_code"),
        )
        if bool(info.get("quota_error")) or detected_kind is not None:
            quota_platforms.append(p)
            halt_kinds.append(str(detected_kind or "quota"))
    quota_hit = bool(quota_platforms)
    pause_kind = "account_restricted" if "account_restricted" in halt_kinds else ("quota" if quota_hit else None)
    paused_platform = ", ".join(quota_platforms) if quota_platforms else None
    quota_reason = (
        "; ".join(f"{p}: {merged_results[p].get('error')}" for p in quota_platforms)
        if quota_platforms
        else None
    )

    external_ids: list[str] = []
    seen_ids: set[str] = set()
    for p in [*succeeded, *publishing]:
        pid = str(merged_results.get(p, {}).get("post_id") or "").strip()
        provider = str(merged_results.get(p, {}).get("provider") or p)
        label = f"{provider}:{pid}" if pid else ""
        if label and label not in seen_ids:
            seen_ids.add(label)
            external_ids.append(label)

    external_post_id = ", ".join(external_ids) if external_ids else None
    error_summary = (
        "; ".join(f"{p}: {merged_results[p].get('error')}" for p in failed) if failed else None
    )

    return {
        "dry_run": effective_dry_run,
        "external_post_id": external_post_id,
        "platforms": requested,
        "succeeded_platforms": succeeded,
        "publishing_platforms": publishing,
        "failed_platforms": failed,
        "still_publishing": bool(publishing),
        "partial": bool((succeeded or publishing) and failed),
        "all_failed": bool(failed and not succeeded and not publishing),
        "retryable": any_retryable,
        "quota_hit": quota_hit,
        "pause_kind": pause_kind,
        "quota_platforms": quota_platforms,
        "paused_platform": paused_platform,
        "quota_reason": quota_reason,
        "error_summary": error_summary,
        "platform_results": merged_results,
        "providers": provider_responses,
    }


def _extract_result_quota_info(result: dict[str, Any]) -> tuple[bool, str | None, str, str | None]:
    platform_results = result.get("platform_results")
    if isinstance(platform_results, dict):
        q_plats: list[str] = []
        kinds: list[str] = []
        for plat, info in platform_results.items():
            if not isinstance(info, dict):
                continue
            status_val = str(info.get("status") or "").strip().lower()
            err_text = str(info.get("error") or info.get("message") or "")
            if status_val not in {"failed", "error", "rejected"} and not err_text:
                continue
            detected_kind = info.get("pause_kind") or classify_publish_halt_error(
                err_text,
                status_code=info.get("status_code"),
            )
            if bool(info.get("quota_error")) or detected_kind is not None:
                q_plats.append(str(plat))
                kinds.append(str(detected_kind or "quota"))
        if q_plats:
            reason = "; ".join(
                f"{p}: {platform_results[p].get('error') or platform_results[p].get('message')}"
                for p in q_plats
                if isinstance(platform_results.get(p), dict)
            )
            final_kind = "account_restricted" if "account_restricted" in kinds else "quota"
            return True, ", ".join(q_plats), reason or "Daily publish quota reached", final_kind

    top_reason = str(result.get("quota_reason") or result.get("error_summary") or result.get("error") or "")
    top_kind = result.get("pause_kind") or classify_publish_halt_error(top_reason)
    if result.get("quota_hit") or top_kind is not None:
        return (
            True,
            result.get("paused_platform"),
            top_reason or "Daily publish quota reached",
            str(top_kind or "quota"),
        )

    return False, None, "", None


def _resolve_local_tz(local_tz: tzinfo | None = None) -> tzinfo:
    return local_tz if local_tz is not None else (datetime.now().astimezone().tzinfo or timezone.utc)


def _resolve_drip_bounds_seconds(
    client: Any,
    min_delay_minutes: int | None,
    max_delay_minutes: int | None,
    *,
    attr_min: str = "PUBLISH_MIN_DELAY_MINUTES",
    attr_max: str = "PUBLISH_MAX_DELAY_MINUTES",
    default_min: int = 90,
    default_max: int = 140,
) -> tuple[int, int]:
    client_settings = getattr(client, "settings", None)
    eff_min = (
        int(min_delay_minutes)
        if min_delay_minutes is not None
        else int(getattr(client_settings, attr_min, default_min))
    )
    eff_max = (
        int(max_delay_minutes)
        if max_delay_minutes is not None
        else int(getattr(client_settings, attr_max, default_max))
    )
    low_min = max(0, min(eff_min, eff_max))
    high_min = max(low_min, max(eff_min, eff_max))
    return low_min * 60, high_min * 60


def _ensure_tomorrow_cap_schedule(
    queue: PublishQueue,
    *,
    current_now: datetime,
    existing_next_scheduled_at: str | None,
    optimal_hours: Sequence[int],
    min_delay_seconds: int,
    local_tz: tzinfo | None,
    jitter_fn: Callable[[int, int], int] | None,
) -> datetime:
    tz = _resolve_local_tz(local_tz)
    local_now = current_now.astimezone(tz)
    tomorrow_start_local = datetime(local_now.year, local_now.month, local_now.day, 0, 0, 0, tzinfo=tz) + timedelta(
        days=1
    )
    tomorrow_start_utc = tomorrow_start_local.astimezone(timezone.utc)
    existing_dt = parse_timestamp_utc(existing_next_scheduled_at)

    if existing_dt is not None and existing_dt >= tomorrow_start_utc:
        tomorrow_slot = existing_dt
    else:
        tomorrow_slot = compute_tomorrow_first_optimal_slot(
            current_now,
            optimal_hours=optimal_hours,
            min_delay_seconds=min_delay_seconds,
            local_tz=tz,
            jitter_fn=jitter_fn,
        )
    queue.schedule_daily_cap_wait(tomorrow_slot, now=current_now)
    return tomorrow_slot


def apply_publish_outcome(
    queue: PublishQueue,
    item: PublishItem,
    result: Any,
    *,
    current_now: datetime,
    tz: tzinfo,
    base_backoff_seconds: float = 5,
    eff_max_per_day: int = 14,
    eff_adaptive: bool = True,
    eff_min_daily: int = 3,
    increment_attempt: bool = True,
) -> tuple[PublishItem, bool]:
    """Persist a provider outcome dictionary onto *item* in SQLite and return ``(updated, quota_paused)``."""
    quota_paused = False
    if isinstance(result, dict):
        quota_hit, paused_platform, quota_reason, halt_kind = _extract_result_quota_info(result)
        if quota_hit:
            updated, _ = queue.mark_quota_paused(
                item.job_id,
                error=quota_reason or str(result.get("error_summary") or "Daily publish quota reached"),
                platform=paused_platform,
                pause_kind=halt_kind or "quota",
                platform_results=dict(result.get("platform_results") or {}),
                external_post_id=result.get("external_post_id"),
                dry_run=bool(result.get("dry_run", False)),
                response_data=result,
                now=current_now,
                max_per_day=eff_max_per_day,
                adaptive_cap_enabled=eff_adaptive,
                min_daily_cap=eff_min_daily,
                local_tz=tz,
                increment_attempt=increment_attempt,
            )
            quota_paused = True
            logger.warning(
                "Publish halt (%s) on %s while processing %s (%s); publishing paused.",
                halt_kind or "quota",
                paused_platform or "unknown",
                item.job_id,
                quota_reason,
            )
        elif result.get("all_failed"):
            updated = queue.mark_failed_or_retry(
                item.job_id,
                error=str(result.get("error_summary") or "All publish providers failed"),
                retryable=bool(result.get("retryable", False)),
                base_backoff_seconds=base_backoff_seconds,
                now=current_now,
                platform_results=result.get("platform_results"),
                response_data=result,
                increment_attempt=increment_attempt,
            )
        elif result.get("still_publishing"):
            updated = queue.mark_publishing(
                item.job_id,
                external_post_id=result.get("external_post_id"),
                platform_results=dict(result.get("platform_results") or {}),
                response_data=result,
                now=current_now,
                error=result.get("error_summary"),
                increment_attempt=increment_attempt,
            )
        elif result.get("partial"):
            updated = queue.mark_partial(
                item.job_id,
                external_post_id=result.get("external_post_id"),
                error=str(result.get("error_summary") or "Partial publish failure"),
                platform_results=dict(result.get("platform_results") or {}),
                dry_run=bool(result.get("dry_run", False)),
                retryable=bool(result.get("retryable", False)),
                base_backoff_seconds=base_backoff_seconds,
                response_data=result,
                now=current_now,
                increment_attempt=increment_attempt,
            )
        else:
            updated = queue.mark_succeeded(
                item.job_id,
                external_post_id=result.get("external_post_id") or result.get("post_id"),
                dry_run=bool(result.get("dry_run", False)),
                response_data=result,
                platform_results=result.get("platform_results"),
                now=current_now,
                increment_attempt=increment_attempt,
            )
    else:
        updated = queue.mark_succeeded(
            item.job_id,
            external_post_id=None,
            dry_run=bool(item.dry_run),
            now=current_now,
            increment_attempt=increment_attempt,
        )
    return updated, quota_paused


def confirm_publishing_queue(
    queue: PublishQueue,
    client: Any,
    *,
    max_items: int = 20,
    max_per_day: int | None = None,
    adaptive_cap_enabled: bool | None = None,
    adaptive_cap_min_daily: int | None = None,
    base_backoff_seconds: float = 5,
    now: datetime | None = None,
    local_tz: tzinfo | None = None,
    on_item_processed: Callable[[PublishItem], Any] | None = None,
) -> list[PublishItem]:
    """Poll Zernio for terminal status of 'publishing' items before local media cleanup."""
    if max_items <= 0 or not hasattr(client, "confirm_item"):
        return []
    pending = queue.list_publishing_items(limit=max_items)
    if not pending:
        return []

    client_settings = getattr(client, "settings", None)
    eff_max_per_day = int(
        max_per_day if max_per_day is not None else getattr(client_settings, "PUBLISH_MAX_PER_DAY", 14)
    )
    eff_adaptive = (
        bool(adaptive_cap_enabled)
        if adaptive_cap_enabled is not None
        else bool(getattr(client_settings, "ADAPTIVE_CAP_ENABLED", True))
    )
    eff_min_daily = int(
        adaptive_cap_min_daily
        if adaptive_cap_min_daily is not None
        else getattr(client_settings, "ADAPTIVE_CAP_MIN_DAILY", 3)
    )

    current_now = now if now is not None else datetime.now(timezone.utc)
    if current_now.tzinfo is None:
        current_now = current_now.replace(tzinfo=timezone.utc)
    tz = _resolve_local_tz(local_tz)

    confirmed: list[PublishItem] = []
    for item in pending:
        try:
            outcome = client.confirm_item(item)
            updated, _ = apply_publish_outcome(
                queue,
                item,
                outcome,
                current_now=current_now,
                tz=tz,
                base_backoff_seconds=base_backoff_seconds,
                eff_max_per_day=eff_max_per_day,
                eff_adaptive=eff_adaptive,
                eff_min_daily=eff_min_daily,
                increment_attempt=False,
            )
            if on_item_processed is not None:
                on_item_processed(updated)
            confirmed.append(updated)
        except Exception:
            logger.exception("Failed confirming async delivery status for %s", item.job_id)
    return confirmed


def process_queue_batch(
    queue: PublishQueue,
    client: Any,
    max_items: int = 1,
    base_backoff_seconds: float = 5.0,
    on_item_processed: Callable[[PublishItem], Any] | None = None,
    *,
    min_delay_minutes: int | None = None,
    max_delay_minutes: int | None = None,
    force_min_delay_minutes: int | None = None,
    force_max_delay_minutes: int | None = None,
    max_per_day: int | None = None,
    adaptive_cap_enabled: bool | None = None,
    adaptive_cap_min_daily: int | None = None,
    adaptive_cap_recovery_clean_days: int | None = None,
    adaptive_cap_recovery_step: int | None = None,
    smart_scheduler_enabled: bool | None = None,
    optimal_hours: Sequence[int] | None = None,
    force: bool = False,
    now: datetime | None = None,
    delay_fn: Callable[[int, int], int] | None = None,
    jitter_fn: Callable[[int, int], int] | None = None,
    local_tz: tzinfo | None = None,
) -> list[PublishItem]:
    """Claim and process strictly ONE due clip per cycle with adaptive cap, peak-hour & halt safety."""
    if max_items <= 0:
        return []

    client_settings = getattr(client, "settings", None)
    eff_dry_mode = bool(getattr(client_settings, "DRY_RUN", False))
    eff_max_per_day = max(
        0,
        int(max_per_day) if max_per_day is not None else int(getattr(client_settings, "PUBLISH_MAX_PER_DAY", 14)),
    )
    eff_adaptive = (
        bool(adaptive_cap_enabled)
        if adaptive_cap_enabled is not None
        else bool(getattr(client_settings, "ADAPTIVE_CAP_ENABLED", True))
    )
    eff_min_daily = max(
        1,
        int(adaptive_cap_min_daily)
        if adaptive_cap_min_daily is not None
        else int(getattr(client_settings, "ADAPTIVE_CAP_MIN_DAILY", 3)),
    )
    eff_clean_days = max(
        1,
        int(adaptive_cap_recovery_clean_days)
        if adaptive_cap_recovery_clean_days is not None
        else int(getattr(client_settings, "ADAPTIVE_CAP_RECOVERY_CLEAN_DAYS", 2)),
    )
    eff_rec_step = max(
        1,
        int(adaptive_cap_recovery_step)
        if adaptive_cap_recovery_step is not None
        else int(getattr(client_settings, "ADAPTIVE_CAP_RECOVERY_STEP", 3)),
    )
    eff_smart = (
        bool(smart_scheduler_enabled)
        if smart_scheduler_enabled is not None
        else bool(getattr(client_settings, "SMART_SCHEDULER_ENABLED", True))
    )
    eff_hours = list(optimal_hours) if optimal_hours is not None else list(DEFAULT_OPTIMAL_HOURS)

    current_now = now if now is not None else datetime.now(timezone.utc)
    if current_now.tzinfo is None:
        current_now = current_now.replace(tzinfo=timezone.utc)

    tz = _resolve_local_tz(local_tz)
    pub_state = queue.evaluate_daily_rollover(
        now=current_now,
        max_per_day=eff_max_per_day,
        adaptive_cap_enabled=eff_adaptive,
        recovery_clean_days=eff_clean_days,
        recovery_step=eff_rec_step,
        optimal_hours=eff_hours,
        local_tz=tz,
        jitter_fn=jitter_fn,
    )
    if pub_state.publish_paused:
        logger.info("Publish scheduler is paused (%s); skipping queue processing.", pub_state.pause_kind or "quota")
        return []

    today_local_str = current_now.astimezone(tz).date().isoformat()
    del today_local_str
    active_daily_cap = pub_state.effective_daily_cap if eff_adaptive else eff_max_per_day

    if force:
        low_sec, high_sec = _resolve_drip_bounds_seconds(
            client,
            force_min_delay_minutes,
            force_max_delay_minutes,
            attr_min="FORCE_PUBLISH_MIN_DELAY_MINUTES",
            attr_max="FORCE_PUBLISH_MAX_DELAY_MINUTES",
            default_min=30,
            default_max=120,
        )
        apply_smart_nudging = False
    else:
        n_low_sec, n_high_sec = _resolve_drip_bounds_seconds(client, min_delay_minutes, max_delay_minutes)
        if eff_adaptive and eff_max_per_day > 0 and 0 < active_daily_cap < eff_max_per_day:
            w_min, w_max = compute_adaptive_drip_bounds_minutes(
                n_low_sec // 60,
                n_high_sec // 60,
                effective_daily_cap=active_daily_cap,
                max_per_day=eff_max_per_day,
            )
            low_sec, high_sec = w_min * 60, w_max * 60
        else:
            low_sec, high_sec = n_low_sec, n_high_sec
        apply_smart_nudging = eff_smart

    at_daily_cap = (
        not force
        and not eff_dry_mode
        and active_daily_cap > 0
        and pub_state.daily_cap_reached
    )
    if at_daily_cap and not queue.has_due_partial_item(now=current_now):
        tomorrow_slot = _ensure_tomorrow_cap_schedule(
            queue,
            current_now=current_now,
            existing_next_scheduled_at=pub_state.next_scheduled_at,
            optimal_hours=eff_hours,
            min_delay_seconds=low_sec,
            local_tz=tz,
            jitter_fn=jitter_fn,
        )
        logger.info(
            "Daily publish cap reached (%s/%s published today); pausing live publishes until %s.",
            pub_state.published_today,
            active_daily_cap,
            tomorrow_slot.isoformat(),
        )
        return []

    processed: list[PublishItem] = []
    item = queue.claim_next_due(
        now=current_now,
        respect_pause=True,
        ignore_schedule=force,
        partial_only=at_daily_cap,
    )
    if item is None:
        return processed

    quota_paused = False
    try:
        result = client.publish(item)
        updated, quota_paused = apply_publish_outcome(
            queue,
            item,
            result,
            current_now=current_now,
            tz=tz,
            base_backoff_seconds=base_backoff_seconds,
            eff_max_per_day=eff_max_per_day,
            eff_adaptive=eff_adaptive,
            eff_min_daily=eff_min_daily,
            increment_attempt=True,
        )

        if force and not quota_paused and not eff_dry_mode and updated.status in {"published", "publishing"}:
            queue.grant_daily_cap_bonus(
                now=current_now,
                max_per_day=eff_max_per_day,
                local_tz=tz,
            )
    except ZernioPublishError as exc:
        halt_kind = exc.pause_kind or classify_publish_halt_error(str(exc), status_code=exc.status_code)
        if exc.is_quota_error or halt_kind is not None:
            updated, _ = queue.mark_quota_paused(
                item.job_id,
                error=str(exc),
                platform=exc.platform,
                pause_kind=halt_kind or "quota",
                dry_run=bool(item.dry_run),
                now=current_now,
                max_per_day=eff_max_per_day,
                adaptive_cap_enabled=eff_adaptive,
                min_daily_cap=eff_min_daily,
                local_tz=tz,
            )
            quota_paused = True
            logger.warning("Zernio halt (%s) on %s; publishing paused: %s", halt_kind or "quota", item.job_id, exc)
        else:
            updated = queue.mark_failed_or_retry(
                item.job_id,
                error=str(exc),
                retryable=exc.retryable,
                base_backoff_seconds=base_backoff_seconds,
                now=current_now,
            )
    except Exception as exc:
        err_str = str(exc)
        halt_kind = classify_publish_halt_error(err_str, status_code=getattr(exc, "status_code", None))
        if halt_kind is not None:
            updated, _ = queue.mark_quota_paused(
                item.job_id,
                error=err_str,
                pause_kind=halt_kind,
                dry_run=bool(item.dry_run),
                now=current_now,
                max_per_day=eff_max_per_day,
                adaptive_cap_enabled=eff_adaptive,
                min_daily_cap=eff_min_daily,
                local_tz=tz,
            )
            quota_paused = True
            logger.warning("Publish halt (%s) on %s; publishing paused: %s", halt_kind, item.job_id, err_str)
        else:
            retryable = bool(getattr(exc, "retryable", False))
            updated = queue.mark_failed_or_retry(
                item.job_id,
                error=err_str,
                retryable=retryable,
                base_backoff_seconds=base_backoff_seconds,
                now=current_now,
            )

    if on_item_processed is not None:
        on_item_processed(updated)

    should_schedule_next = not quota_paused and (
        updated.status in {"published", "publishing"} or (force and updated.status == "dry_run")
    )
    if should_schedule_next:
        after_state = queue.get_publisher_state(max_per_day=eff_max_per_day, now=current_now, local_tz=tz)
        after_cap = after_state.effective_daily_cap if eff_adaptive else eff_max_per_day
        if not eff_dry_mode and after_cap > 0 and after_state.daily_cap_reached:
            tomorrow_slot = compute_tomorrow_first_optimal_slot(
                current_now,
                optimal_hours=eff_hours,
                min_delay_seconds=low_sec,
                local_tz=tz,
                jitter_fn=jitter_fn,
            )
            scheduled_next = queue.schedule_daily_cap_wait(tomorrow_slot, now=current_now)
            logger.info(
                "Daily publish cap (%s/%s) reached after %s; next publish scheduled for %s.",
                after_state.published_today,
                after_cap,
                updated.clip_id,
                tomorrow_slot.isoformat(),
            )
        else:
            delay_seconds = delay_fn(low_sec, high_sec) if delay_fn is not None else random.randint(low_sec, high_sec)
            clamped_delay = max(0, int(delay_seconds))
            candidate_utc = current_now + timedelta(seconds=clamped_delay)
            min_allowed_utc = current_now + timedelta(seconds=low_sec)
            if apply_smart_nudging:
                target_utc = find_next_optimal_slot(
                    candidate_utc,
                    optimal_hours=eff_hours,
                    min_allowed_utc=min_allowed_utc,
                    local_tz=tz,
                    jitter_fn=jitter_fn,
                )
            else:
                target_utc = candidate_utc
            scheduled_next = queue.schedule_next_at(
                target_utc,
                now=current_now,
                include_retries=force,
            )
            if scheduled_next is not None:
                logger.info(
                    "Scheduled next clip %s (%s) in %.1f minutes (%s).",
                    scheduled_next.clip_id,
                    scheduled_next.job_id,
                    (target_utc - current_now).total_seconds() / 60.0,
                    scheduled_next.next_attempt_at,
                )

    processed.append(updated)
    return processed
