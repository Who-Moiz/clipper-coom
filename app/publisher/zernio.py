"""Zernio REST API v1 client for TikTok, Instagram, YouTube, and Facebook publishing."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Literal

import httpx

from app.config import Settings, get_settings
from app.models import PublishItem

logger = logging.getLogger(__name__)

ZERNIO_SUPPORTED_PLATFORMS = ("tiktok", "instagram", "youtube", "facebook")


def is_retryable_status(status_code: int) -> bool:
    """Classify HTTP status codes: 408, 429, and 5xx are retryable; 400/401/403/404 are terminal."""
    return status_code in (408, 429) or 500 <= status_code < 600


_ACCOUNT_RESTRICTION_PHRASES = (
    "restricted from posting",
    "account has been restricted",
    "account-level error",
    "check your tiktok account status",
    "suspended",
    "banned",
)

_QUOTA_ERROR_PHRASES = (
    "429",
    "daily upload limit",
    "doesn't have enough quota",
    "does not have enough quota",
    "doesn\u2019t have enough quota",
    "quota",
    "rate limit",
    "rate_limit",
    "rate_limit_exceeded",
    "ratelimit",
    "daily limit",
    "daily_limit",
    "uploadlimitexceeded",
    "limit reached",
    "limit exceeded",
    "too many requests",
    "quotaexceeded",
    "spam_risk_too_many_posts",
    "spam_risk_too_many_pending_share",
    "reached_active_user_cap",
    "exceeded the number of videos",
)


def classify_publish_halt_error(
    message: str | None,
    *,
    status_code: int | None = None,
) -> Literal["account_restricted", "quota"] | None:
    """Classify per-platform or HTTP errors into 'account_restricted', 'quota', or None."""
    lower = str(message or "").lower()
    if lower and any(phrase in lower for phrase in _ACCOUNT_RESTRICTION_PHRASES):
        return "account_restricted"
    if status_code == 429:
        return "quota"
    if lower and any(phrase in lower for phrase in _QUOTA_ERROR_PHRASES):
        return "quota"
    return None


def is_quota_error_message(message: str | None, *, status_code: int | None = None) -> bool:
    """Return True if an HTTP status or Zernio platform error indicates quota or account-restriction halt."""
    return classify_publish_halt_error(message, status_code=status_code) is not None


_SHADOWBAN_TOKEN_SPLIT_RE = re.compile(r"(https?://\S+|#[A-Za-z0-9_]+|@[A-Za-z0-9_.]+)")
_CENSORED_BRACKET_RE = re.compile(r"\[\s*_+\s*\]")
_CENSORED_PROFANITY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\w)f\*+(s|ing|ed|er)?(?!\w)", re.IGNORECASE), "freak"),
    (re.compile(r"(?<!\w)s\*+(s|ing|ed|er)?(?!\w)", re.IGNORECASE), "mess"),
    (re.compile(r"(?<!\w)b\*+(s|es|ing|ed)?(?!\w)", re.IGNORECASE), "jerk"),
    (re.compile(r"(?<!\w)a\*+(s|es)?(?!\w)", re.IGNORECASE), "jerk"),
)
_SHADOWBAN_TRIGGER_REPLACEMENTS: dict[str, str] = {
    "kill": "defeat",
    "kills": "defeats",
    "killed": "defeated",
    "killing": "defeating",
    "killer": "hunter",
    "killers": "hunters",
    "murder": "takedown",
    "murders": "takedowns",
    "murdered": "took out",
    "murdering": "taking out",
    "suicide": "last-resort",
    "suicidal": "reckless",
    "dead": "down",
    "death": "defeat",
    "deaths": "defeats",
    "die": "fall",
    "dies": "falls",
    "died": "fell",
    "dying": "fading",
    "shooting": "firing",
    "shoot": "fire",
    "shoots": "fires",
    "shootout": "showdown",
    "gunfight": "showdown",
    "gunshot": "blast",
    "gunshots": "blasts",
    "gun": "blaster",
    "guns": "blasters",
    "weapon": "gear",
    "weapons": "gear",
    "bomb": "blast",
    "bombs": "blasts",
    "bombed": "blasted",
    "bombing": "blasting",
    "terrorist": "villain",
    "terrorists": "villains",
    "terrorism": "chaos",
    "kidnap": "ambush",
    "kidnaps": "ambushes",
    "kidnapped": "ambushed",
    "kidnapping": "ambush",
    "hijack": "seize",
    "hijacked": "seized",
    "hijacking": "seizing",
    "assault": "clash",
    "assassin": "hunter",
    "assassins": "hunters",
    "rob": "raid",
    "robs": "raids",
    "robbed": "raided",
    "robbing": "raiding",
    "robbery": "heist",
    "cocaine": "contraband",
    "heroin": "contraband",
    "meth": "contraband",
    "drug": "contraband",
    "drugs": "contraband",
    "overdose": "overload",
    "scam": "trick",
    "scams": "tricks",
    "scammed": "tricked",
    "scammer": "trickster",
    "scamming": "tricking",
    "fraud": "rigged",
    "blood": "intense",
    "bloody": "intense",
    "gore": "chaos",
    "porn": "wild",
    "nsfw": "uncut",
    "nudity": "chaos",
    "naked": "wild",
    "fuck": "freak",
    "fucking": "freaking",
    "fucked": "messed up",
    "fucker": "fool",
    "shit": "mess",
    "shitting": "messing",
    "bullshit": "nonsense",
    "bitch": "jerk",
    "bitches": "jerks",
    "asshole": "jerk",
    "piss": "tick",
    "pissed": "ticked",
}
_SHADOWBAN_WORD_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(k) for k in _SHADOWBAN_TRIGGER_REPLACEMENTS), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _preserve_word_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original and original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _sanitize_prose_segment(segment: str) -> str:
    had_bracket_censor = bool(_CENSORED_BRACKET_RE.search(segment))
    cleaned = _CENSORED_BRACKET_RE.sub("", segment)
    for pattern, repl in _CENSORED_PROFANITY_PATTERNS:
        cleaned = pattern.sub(
            lambda m, r=repl: _preserve_word_case(m.group(0), f"{r}{m.group(1) or ''}"),
            cleaned,
        )
    cleaned = _SHADOWBAN_WORD_RE.sub(
        lambda m: _preserve_word_case(m.group(0), _SHADOWBAN_TRIGGER_REPLACEMENTS[m.group(0).lower()]),
        cleaned,
    )
    lines = []
    for line in cleaned.split("\n"):
        collapsed = re.sub(r"[ \t]{2,}", " ", line)
        if had_bracket_censor:
            collapsed = re.sub(r" +([,!?;:]|\.(?!\.))", r"\1", collapsed)
        lines.append(collapsed.strip(" \t") if "\n" in cleaned else collapsed)
    return "\n".join(lines)


def sanitize_publish_text(text: str) -> str:
    """Soften common shadowban trigger words and censored placeholders while preserving hashtags, mentions, and URLs."""
    if not text:
        return ""
    parts = _SHADOWBAN_TOKEN_SPLIT_RE.split(text)
    rebuilt: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            rebuilt.append(part)
        else:
            rebuilt.append(_sanitize_prose_segment(part))
    joined = "".join(rebuilt)
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in joined.split("\n")]
    return "\n".join(lines).strip()


def _sanitize_hashtag(raw: str) -> str | None:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "", raw.lstrip("#").strip())
    if not cleaned:
        return None
    return f"#{cleaned}"


def build_post_caption(
    caption: str,
    creator: str | None = None,
    game: str | None = None,
    tags: list[str] | None = None,
) -> str:
    """Build sanitized caption appended with deduplicated creator, game, and clip hashtags."""
    base = sanitize_publish_text(caption.strip())
    existing_lower = set(re.findall(r"#[A-Za-z0-9_]+", base.lower()))

    candidates: list[str] = []
    if creator:
        candidates.append(creator)
    if game:
        candidates.append(game)
    if tags:
        candidates.extend(tags)

    hashtags: list[str] = []
    seen_lower = set(existing_lower)
    for item in candidates:
        tag = _sanitize_hashtag(item)
        if tag is None:
            continue
        lower = tag.lower()
        if lower not in seen_lower:
            seen_lower.add(lower)
            hashtags.append(tag)

    if not hashtags:
        return base
    if not base:
        return " ".join(hashtags)
    return f"{base}\n\n{' '.join(hashtags)}"


_MAX_POST_CONTENT_CHARS = 2150
_MAX_YOUTUBE_TAGS_CHARS = 450
_TERMINAL_PUBLISHED_STATUSES = frozenset({"published", "completed", "success", "succeeded"})
_TERMINAL_FAILED_STATUSES = frozenset({"failed", "error", "rejected", "cancelled", "canceled"})


def _cap_post_content(
    content: str,
    *,
    priority_hashtags: list[str] | None = None,
    max_chars: int = _MAX_POST_CONTENT_CHARS,
) -> str:
    """Truncate prose to *max_chars* on a word boundary while preserving priority hashtags."""
    cleaned = content.strip()
    if len(cleaned) <= max_chars:
        return cleaned

    lines = cleaned.splitlines()
    preserved_tags: list[str] = []
    seen_lower: set[str] = set()
    for raw_tag in priority_hashtags or ():
        tag = _sanitize_hashtag(str(raw_tag))
        if tag is not None and tag.lower() not in seen_lower:
            seen_lower.add(tag.lower())
            preserved_tags.append(tag)
    if not preserved_tags and lines:
        for tok in lines[-1].split():
            if tok.startswith("#"):
                tag = _sanitize_hashtag(tok)
                if tag is not None and tag.lower() not in seen_lower:
                    seen_lower.add(tag.lower())
                    preserved_tags.append(tag)

    # Strip trailing pure-hashtag line so we can re-append bounded priority hashtags cleanly
    if lines and all(tok.startswith("#") for tok in lines[-1].split() if tok):
        prose = "\n".join(lines[:-1]).strip()
    else:
        prose = cleaned

    chosen_tags: list[str] = []
    tags_budget = min(400, max(0, max_chars // 3))
    used_tag_chars = 0
    for tag in preserved_tags:
        needed = len(tag) + (1 if chosen_tags else 0)
        if used_tag_chars + needed > tags_budget:
            break
        chosen_tags.append(tag)
        used_tag_chars += needed

    tag_block = " ".join(chosen_tags)
    sep = "\n\n" if tag_block and prose else ""
    prose_budget = max_chars - len(sep) - len(tag_block)
    if prose_budget <= 10:
        return (tag_block or cleaned)[:max_chars].strip()

    if len(prose) > prose_budget:
        cutoff = max(0, prose_budget - 3)
        trimmed = prose[:cutoff].rstrip()
        if " " in trimmed:
            trimmed = trimmed.rsplit(" ", 1)[0].rstrip()
        prose = f"{trimmed}..." if trimmed else prose[:prose_budget]

    if tag_block and prose:
        return f"{prose}\n\n{tag_block}"[:max_chars].strip()
    return (prose or tag_block)[:max_chars].strip()


def format_description_with_hashtags(item: PublishItem) -> str:
    """Build sanitized publish description including creator credit, game keywords, and hashtags."""
    base = sanitize_publish_text(item.description.strip() or item.caption.strip())
    creator_clean = sanitize_publish_text(item.creator.strip()) if item.creator and item.creator.strip() else None
    game_clean = sanitize_publish_text(item.game.strip()) if item.game and item.game.strip() else None
    credit_parts: list[str] = []
    if creator_clean and creator_clean.lower() not in base.lower():
        credit_parts.append(f"Creator: {creator_clean}")
    if game_clean and game_clean.lower() not in base.lower():
        credit_parts.append(f"Game: {game_clean}")
    if credit_parts:
        base = f"{base}\n\n{' | '.join(credit_parts)}" if base else " | ".join(credit_parts)
    return build_post_caption(
        base,
        creator=creator_clean,
        game=game_clean,
        tags=item.tags,
    )


def _collect_keyword_tags(
    item: PublishItem,
    *,
    max_total_chars: int = _MAX_YOUTUBE_TAGS_CHARS,
) -> list[str]:
    """Collect deduplicated keyword strings capped safely within YouTube's combined tag limit."""
    candidates: list[str] = []
    if item.tags:
        candidates.extend(str(t) for t in item.tags)
    if item.game:
        candidates.append(item.game)
    if item.creator:
        candidates.append(item.creator)

    cleaned_tags: list[str] = []
    seen_lower: set[str] = set()
    used_chars = 0
    for raw in candidates:
        cleaned = sanitize_publish_text(str(raw).lstrip("#").strip()).lstrip("#").strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen_lower:
            continue
        needed = len(cleaned) + (1 if cleaned_tags else 0)
        if used_chars + needed > max_total_chars:
            continue
        seen_lower.add(key)
        cleaned_tags.append(cleaned)
        used_chars += needed
    return cleaned_tags


class ZernioPublishError(RuntimeError):
    """Raised when Zernio presign, upload, or post creation fails."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status_code: int | None = None,
        is_quota_error: bool | None = None,
        pause_kind: str | None = None,
        platform: str | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.platform = platform
        detected_kind = classify_publish_halt_error(message, status_code=status_code)
        self.pause_kind = pause_kind if pause_kind is not None else detected_kind
        self.is_quota_error = (
            is_quota_error
            if is_quota_error is not None
            else (self.pause_kind is not None)
        )


def _build_endpoint(base_url: str, path: str) -> str:
    clean_base = base_url.strip().rstrip("/")
    clean_path = "/" + path.lstrip("/")
    if clean_base.endswith("/v1") and clean_path.startswith("/v1/"):
        clean_path = clean_path[len("/v1") :]
    return f"{clean_base}{clean_path}"


def _default_timeout(timeout: float | httpx.Timeout | None) -> httpx.Timeout:
    if isinstance(timeout, httpx.Timeout):
        return timeout
    if isinstance(timeout, (int, float)):
        return httpx.Timeout(timeout=float(timeout), connect=15.0, write=max(float(timeout), 300.0))
    return httpx.Timeout(timeout=120.0, connect=15.0, write=300.0, read=120.0, pool=15.0)


def _infer_title(item: PublishItem) -> str:
    if item.title and item.title.strip():
        return sanitize_publish_text(item.title.strip())
    source_text = sanitize_publish_text(item.description.strip() or item.caption.strip())
    for line in source_text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped[:100]
    return "Viral Highlight Clip"


def _build_post_content(item: PublishItem) -> str:
    title = _infer_title(item)[:100]
    formatted = format_description_with_hashtags(item)
    combined = (
        f"{title}\n\n{formatted}".strip()
        if (title and not formatted.startswith(title) and formatted)
        else (formatted or title)
    )
    priority_tags: list[str] = ["shorts"]
    if item.game and item.game.strip():
        priority_tags.append(sanitize_publish_text(item.game.strip()))
    if item.creator and item.creator.strip():
        priority_tags.append(sanitize_publish_text(item.creator.strip()))
    if item.tags:
        priority_tags.extend(str(t) for t in item.tags)
    return _cap_post_content(combined, priority_hashtags=priority_tags)


def _extract_post_platforms_map(post_obj: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_platform: dict[str, dict[str, Any]] = {}
    raw_platform_entries = post_obj.get("platforms")
    if isinstance(raw_platform_entries, list):
        for entry in raw_platform_entries:
            if isinstance(entry, dict) and entry.get("platform"):
                by_platform[str(entry["platform"]).strip().lower()] = entry
    elif isinstance(raw_platform_entries, dict):
        for plat_k, entry in raw_platform_entries.items():
            if isinstance(entry, dict):
                by_platform[str(plat_k).strip().lower()] = entry
    raw_pr_map = post_obj.get("platformResults")
    if isinstance(raw_pr_map, dict):
        for plat_k, entry in raw_pr_map.items():
            if isinstance(entry, dict) and str(plat_k).strip().lower() not in by_platform:
                by_platform[str(plat_k).strip().lower()] = entry
    return by_platform


def _interpret_zernio_platform_entry(
    platform: str,
    entry: dict[str, Any],
    *,
    post_obj: dict[str, Any],
    post_id: str,
    account_id: str | None = None,
    public_url: str | None = None,
    provider_label: str = "zernio",
) -> dict[str, Any]:
    """Normalize a Zernio platform post status into 'published', 'publishing', or 'failed'."""
    has_error = bool(entry.get("error") or entry.get("errorMessage"))
    raw_entry_status = str(entry.get("status") or "").strip().lower()
    raw_post_status = str(post_obj.get("status") or "").strip().lower()
    eff_status = raw_entry_status or raw_post_status

    if has_error or eff_status in _TERMINAL_FAILED_STATUSES:
        err_msg = str(
            entry.get("error")
            or entry.get("errorMessage")
            or entry.get("message")
            or post_obj.get("error")
            or "Zernio platform publish failed"
        )
        raw_code = entry.get("statusCode") or entry.get("status_code") or entry.get("code")
        entry_code = int(raw_code) if isinstance(raw_code, int) else None
        halt_kind = classify_publish_halt_error(err_msg, status_code=entry_code)
        is_halt = halt_kind is not None
        return {
            "provider": provider_label,
            "status": "failed",
            "error": err_msg,
            "retryable": halt_kind == "quota" or (entry_code is not None and is_retryable_status(entry_code)),
            "quota_error": is_halt,
            "pause_kind": halt_kind,
            "status_code": entry_code,
            "platform": platform,
            "post_id": post_id,
            "account_id": account_id,
        }

    if eff_status in _TERMINAL_PUBLISHED_STATUSES:
        return {
            "provider": provider_label,
            "status": "published",
            "post_id": post_id,
            "platform_post_id": entry.get("platformPostId"),
            "platform_post_url": entry.get("platformPostUrl"),
            "account_id": account_id,
            "media_url": public_url,
        }

    # Non-terminal statuses ('pending', 'processing', 'uploading', 'scheduled') or missing confirmation
    # stay 'publishing' until Zernio confirms terminal delivery via GET /v1/posts/{post_id}.
    return {
        "provider": provider_label,
        "status": "publishing",
        "post_id": post_id,
        "remote_status": eff_status or "pending",
        "platform_post_id": entry.get("platformPostId"),
        "platform_post_url": entry.get("platformPostUrl"),
        "account_id": account_id,
        "media_url": public_url,
    }


def _extract_accounts_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ("accounts", "data", "items"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                return [x for x in candidate if isinstance(x, dict)]
    return []


def _extract_post_object(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        nested = payload.get("post")
        if isinstance(nested, dict):
            return nested
        nested_data = payload.get("data")
        if isinstance(nested_data, dict):
            return nested_data
        return payload
    return {}


class ZernioClient:
    """Client for Zernio v1 media presign/upload and TikTok/Instagram/YouTube/Facebook publishing."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
        timeout: float | httpx.Timeout | None = None,
        *,
        api_key: str | None = None,
        provider_label: str = "zernio",
        tiktok_id: str | None = None,
        instagram_id: str | None = None,
        youtube_id: str | None = None,
        facebook_id: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._owns_client = client is None
        self.timeout = _default_timeout(timeout)
        self._api_key_override = api_key
        self.provider_label = provider_label
        self._account_overrides = {
            k: v.strip()
            for k, v in {
                "tiktok": tiktok_id or "",
                "instagram": instagram_id or "",
                "youtube": youtube_id or "",
                "facebook": facebook_id or "",
            }.items()
            if v and v.strip()
        }
        self._discovered_accounts: dict[str, str] = {}

    @property
    def api_key(self) -> str:
        if self._api_key_override is not None:
            return self._api_key_override.strip()
        return self.settings.ZERNIO_API_KEY.strip()

    def _get_http_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout)
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> ZernioClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "clipper-coom-publisher/1.0",
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _resolve_account_ids(self, target_platforms: list[str]) -> dict[str, str]:
        resolved: dict[str, str] = {}
        configured = {
            "tiktok": self._account_overrides.get("tiktok") or self.settings.ZERNIO_TIKTOK_ID.strip(),
            "instagram": self._account_overrides.get("instagram") or self.settings.ZERNIO_INSTAGRAM_ID.strip(),
            "youtube": self._account_overrides.get("youtube") or self.settings.ZERNIO_YOUTUBE_ID.strip(),
            "facebook": self._account_overrides.get("facebook") or self.settings.ZERNIO_FACEBOOK_ID.strip(),
        }
        for platform in target_platforms:
            cid = configured.get(platform) or self._discovered_accounts.get(platform, "")
            if cid:
                resolved[platform] = cid

        missing = [p for p in target_platforms if p not in resolved]
        if missing:
            accounts = self.list_accounts()
            for acct in accounts:
                platform_name = str(acct.get("platform") or "").strip().lower()
                if not platform_name:
                    continue
                if acct.get("disabled") is True or acct.get("isActive") is False:
                    continue
                acct_id = str(acct.get("_id") or acct.get("id") or "").strip()
                if acct_id and platform_name not in self._discovered_accounts:
                    self._discovered_accounts[platform_name] = acct_id
                if platform_name in missing and acct_id and platform_name not in resolved:
                    resolved[platform_name] = acct_id

        still_missing = [p for p in target_platforms if not resolved.get(p)]
        if still_missing:
            raise ZernioPublishError(
                f"No connected Zernio account found for platform(s): {', '.join(still_missing)}.",
                retryable=False,
            )
        return resolved

    def list_accounts(self) -> list[dict[str, Any]]:
        """Fetch connected accounts from GET /v1/accounts."""
        if not self.api_key:
            raise ZernioPublishError("Zernio API key is required.", retryable=False)

        endpoint = _build_endpoint(self.settings.ZERNIO_API_URL, "/accounts")
        http = self._get_http_client()
        try:
            resp = http.get(endpoint, headers=self._headers(), timeout=self.timeout)
        except httpx.RequestError as exc:
            logger.error("Zernio /accounts request error: %s", exc)
            raise ZernioPublishError(
                f"Zernio account discovery request error: {exc}",
                retryable=True,
            ) from exc

        if resp.status_code >= 400:
            body_preview = resp.text[:600]
            logger.error("Zernio /accounts failed (%s): %s", resp.status_code, body_preview)
            raise ZernioPublishError(
                f"Zernio account discovery failed with HTTP {resp.status_code}: {body_preview[:300]}",
                retryable=is_retryable_status(resp.status_code),
                status_code=resp.status_code,
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ZernioPublishError(
                f"Zernio /accounts returned invalid JSON: {exc}",
                retryable=False,
                status_code=resp.status_code,
            ) from exc
        return _extract_accounts_list(payload)

    def publish(
        self,
        item: PublishItem,
        *,
        platforms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Publish a clip via Zernio to requested platforms (respects DRY_RUN)."""
        raw_targets = platforms if platforms is not None else item.platforms
        target_platforms = [
            p.strip().lower()
            for p in raw_targets
            if p.strip().lower() in ZERNIO_SUPPORTED_PLATFORMS
        ]
        if not target_platforms:
            target_platforms = ["tiktok", "instagram"]

        formatted_content = _build_post_content(item)
        title = _infer_title(item)[:100]
        keyword_tags = _collect_keyword_tags(item)

        if self.settings.DRY_RUN or item.dry_run:
            post_id = f"dry_{self.provider_label}_{item.job_id}"
            platform_results = {
                platform: {
                    "provider": self.provider_label,
                    "status": "dry_run",
                    "post_id": f"{post_id}_{platform}",
                    "dry_run": True,
                }
                for platform in target_platforms
            }
            return {
                "dry_run": True,
                "provider": self.provider_label,
                "post_id": post_id,
                "media_url": f"dry://{self.provider_label}/{Path(item.video_path).name}",
                "formatted_caption": formatted_content,
                "platforms": target_platforms,
                "platform_results": platform_results,
            }

        if not self.api_key:
            raise ZernioPublishError(
                f"Zernio API key ({self.provider_label}) is required when DRY_RUN=false.",
                retryable=False,
            )

        video_path = Path(item.video_path)
        if not video_path.is_file():
            raise ZernioPublishError(
                f"Clip video file not found for Zernio upload: {video_path}",
                retryable=False,
            )

        clip_duration: float | None = None
        if item.clip_start is not None and item.clip_end is not None:
            diff = float(item.clip_end) - float(item.clip_start)
            if diff > 0:
                clip_duration = diff
        if clip_duration is None and item.duration is not None and float(item.duration) > 0:
            clip_duration = float(item.duration)

        account_map = self._resolve_account_ids(target_platforms)
        public_url = self._upload_media(video_path)
        post_response = self._create_post(
            title=title,
            content=formatted_content,
            tags=keyword_tags,
            public_url=public_url,
            account_map=account_map,
            target_platforms=target_platforms,
            clip_duration=clip_duration,
        )

        post_obj = _extract_post_object(post_response)
        post_id = str(post_obj.get("_id") or post_obj.get("id") or f"{self.provider_label}_{item.job_id}")
        by_platform = _extract_post_platforms_map(post_obj)

        platform_results: dict[str, dict[str, Any]] = {}
        for platform in target_platforms:
            entry = by_platform.get(platform, {})
            platform_results[platform] = _interpret_zernio_platform_entry(
                platform,
                entry,
                post_obj=post_obj,
                post_id=post_id,
                account_id=account_map[platform],
                public_url=public_url,
                provider_label=self.provider_label,
            )

        return {
            "dry_run": False,
            "provider": self.provider_label,
            "post_id": post_id,
            "media_url": public_url,
            "formatted_caption": formatted_content,
            "platforms": target_platforms,
            "platform_results": platform_results,
            "post_response": post_response,
        }

    def get_post_status(self, post_id: str) -> dict[str, Any]:
        """Fetch latest post delivery statuses from GET /v1/posts/{post_id}."""
        clean_id = str(post_id or "").strip()
        if not clean_id:
            raise ZernioPublishError("Post ID is required to inspect status.", retryable=False)
        if not self.api_key:
            raise ZernioPublishError(
                f"Zernio API key ({self.provider_label}) is required to inspect post status.",
                retryable=False,
            )

        endpoint = _build_endpoint(self.settings.ZERNIO_API_URL, f"/posts/{clean_id}")
        http = self._get_http_client()
        try:
            resp = http.get(endpoint, headers=self._headers(), timeout=self.timeout)
        except httpx.RequestError as exc:
            logger.warning("Zernio GET /posts/%s network error (%s): %s", clean_id, self.provider_label, exc)
            raise ZernioPublishError(
                f"Zernio status check network error: {exc}",
                retryable=True,
            ) from exc

        if resp.status_code >= 400:
            body_preview = resp.text[:400]
            raise ZernioPublishError(
                f"Zernio post status check failed with HTTP {resp.status_code}: {body_preview[:250]}",
                retryable=is_retryable_status(resp.status_code),
                status_code=resp.status_code,
            )

        try:
            payload = resp.json() if resp.content else {}
        except ValueError as exc:
            raise ZernioPublishError(
                f"Zernio GET /posts/{clean_id} returned invalid JSON: {exc}",
                retryable=False,
                status_code=resp.status_code,
            ) from exc

        post_obj = _extract_post_object(payload)
        return {
            "post_id": str(post_obj.get("_id") or post_obj.get("id") or clean_id),
            "post_obj": post_obj,
            "by_platform": _extract_post_platforms_map(post_obj),
            "raw": payload,
        }

    def check_platforms_delivery(
        self,
        post_id: str,
        platforms: list[str],
        existing_results: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Query GET /v1/posts/{post_id} and re-interpret each target platform's delivery status."""
        status_res = self.get_post_status(post_id)
        post_obj = status_res["post_obj"]
        by_platform = status_res["by_platform"]
        resolved_post_id = status_res["post_id"]
        prior = existing_results or {}
        updated: dict[str, dict[str, Any]] = {}
        for plat in platforms:
            prev_entry = prior.get(plat, {})
            entry = by_platform.get(plat, {})
            updated[plat] = _interpret_zernio_platform_entry(
                plat,
                entry,
                post_obj=post_obj,
                post_id=resolved_post_id,
                account_id=prev_entry.get("account_id"),
                public_url=prev_entry.get("media_url"),
                provider_label=str(prev_entry.get("provider") or self.provider_label),
            )
        return updated

    def _upload_media(self, video_path: Path) -> str:
        file_size = video_path.stat().st_size
        presign_url = _build_endpoint(self.settings.ZERNIO_API_URL, "/media/presign")
        http = self._get_http_client()

        try:
            presign_resp = http.post(
                presign_url,
                headers=self._headers(json_body=True),
                json={
                    "filename": video_path.name,
                    "contentType": "video/mp4",
                    "size": file_size,
                },
                timeout=self.timeout,
            )
        except httpx.RequestError as exc:
            logger.error("Zernio presign request error: %s", exc)
            raise ZernioPublishError(
                f"Zernio media presign network error: {exc}",
                retryable=True,
            ) from exc

        if presign_resp.status_code >= 400:
            body_preview = presign_resp.text[:600]
            logger.error("Zernio presign failed (%s): %s", presign_resp.status_code, body_preview)
            raise ZernioPublishError(
                f"Zernio media presign failed with HTTP {presign_resp.status_code}: {body_preview[:300]}",
                retryable=is_retryable_status(presign_resp.status_code),
                status_code=presign_resp.status_code,
            )

        try:
            presign_data = presign_resp.json()
        except ValueError as exc:
            raise ZernioPublishError(
                f"Zernio presign response is not valid JSON: {exc}",
                retryable=False,
                status_code=presign_resp.status_code,
            ) from exc

        if isinstance(presign_data, dict) and isinstance(presign_data.get("data"), dict):
            presign_data = presign_data["data"]

        upload_url = ""
        public_url = ""
        if isinstance(presign_data, dict):
            upload_url = str(presign_data.get("uploadUrl") or presign_data.get("upload_url") or "").strip()
            public_url = str(
                presign_data.get("publicUrl")
                or presign_data.get("public_url")
                or presign_data.get("url")
                or ""
            ).strip()

        if not upload_url or not public_url:
            raise ZernioPublishError(
                "Zernio presign response missing uploadUrl or publicUrl.",
                retryable=False,
                status_code=presign_resp.status_code,
            )

        def _iter_video_chunks(chunk_size: int = 1024 * 1024):
            with video_path.open("rb") as handle:
                while chunk := handle.read(chunk_size):
                    yield chunk

        try:
            put_resp = http.put(
                upload_url,
                headers={"Content-Type": "video/mp4", "Content-Length": str(file_size)},
                content=_iter_video_chunks(),
                timeout=self.timeout,
            )
        except httpx.RequestError as exc:
            logger.error("Zernio storage upload error: %s", exc)
            raise ZernioPublishError(
                f"Zernio binary upload network error: {exc}",
                retryable=True,
            ) from exc

        if put_resp.status_code >= 400:
            body_preview = put_resp.text[:600]
            logger.error("Zernio binary upload failed (%s): %s", put_resp.status_code, body_preview)
            raise ZernioPublishError(
                f"Zernio binary upload failed with HTTP {put_resp.status_code}: {body_preview[:300]}",
                retryable=is_retryable_status(put_resp.status_code),
                status_code=put_resp.status_code,
            )

        return public_url

    def _create_post(
        self,
        *,
        title: str,
        content: str,
        tags: list[str],
        public_url: str,
        account_map: dict[str, str],
        target_platforms: list[str],
        clip_duration: float | None = None,
    ) -> Any:
        posts_url = _build_endpoint(self.settings.ZERNIO_API_URL, "/posts")
        platforms_payload: list[dict[str, Any]] = []
        for platform in target_platforms:
            account_id = account_map[platform]
            if platform == "tiktok":
                platforms_payload.append(
                    {
                        "platform": "tiktok",
                        "accountId": account_id,
                        "platformSpecificData": {
                            "tiktokSettings": {
                                "draft": False,
                                "privacyLevel": "PUBLIC_TO_EVERYONE",
                                "allowComment": True,
                                "allowDuet": True,
                                "allowStitch": True,
                                "contentPreviewConfirmed": True,
                                "expressConsentGiven": True,
                            }
                        },
                    }
                )
            elif platform == "instagram":
                platforms_payload.append(
                    {
                        "platform": "instagram",
                        "accountId": account_id,
                        "platformSpecificData": {
                            "shareToFeed": True,
                        },
                    }
                )
            elif platform == "youtube":
                platforms_payload.append(
                    {
                        "platform": "youtube",
                        "accountId": account_id,
                        "platformSpecificData": {
                            "title": title[:100],
                            "visibility": "public",
                            "madeForKids": False,
                            "containsSyntheticMedia": False,
                        },
                    }
                )
            elif platform == "facebook":
                fb_data: dict[str, Any] = {}
                if clip_duration is not None and 3.0 <= clip_duration <= 90.0:
                    fb_data["contentType"] = "reel"
                platforms_payload.append(
                    {
                        "platform": "facebook",
                        "accountId": account_id,
                        "platformSpecificData": fb_data,
                    }
                )

        payload: dict[str, Any] = {
            "content": content,
            "mediaItems": [{"type": "video", "url": public_url}],
            "platforms": platforms_payload,
            "publishNow": True,
        }
        if tags and "youtube" in target_platforms:
            payload["tags"] = tags

        http = self._get_http_client()
        try:
            resp = http.post(
                posts_url,
                headers=self._headers(json_body=True),
                json=payload,
                timeout=self.timeout,
            )
        except httpx.RequestError as exc:
            logger.error("Zernio /posts request error: %s", exc)
            raise ZernioPublishError(
                f"Zernio post creation network error: {exc}",
                retryable=True,
            ) from exc

        if resp.status_code >= 400:
            body_preview = resp.text[:600]
            logger.error("Zernio /posts failed (%s): %s", resp.status_code, body_preview)
            raise ZernioPublishError(
                f"Zernio post creation failed with HTTP {resp.status_code}: {body_preview[:300]}",
                retryable=is_retryable_status(resp.status_code),
                status_code=resp.status_code,
            )

        if not resp.content:
            return {"status": "ok"}
        try:
            return resp.json()
        except ValueError:
            return {"raw": resp.text}

    def _get_analytics_json(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute GET against Zernio analytics endpoints with graceful 402/429/202 handling."""
        if not self.api_key:
            return {
                "analytics_unavailable": True,
                "provider": self.provider_label,
                "status_code": None,
                "reason": f"Zernio API key ({self.provider_label}) is not configured.",
            }

        endpoint = _build_endpoint(self.settings.ZERNIO_API_URL, path)
        query_params = {k: v for k, v in (params or {}).items() if v is not None}
        http = self._get_http_client()

        try:
            resp = http.get(
                endpoint,
                headers=self._headers(),
                params=query_params,
                timeout=self.timeout,
            )
        except httpx.RequestError as exc:
            logger.warning("Zernio analytics request error (%s %s): %s", self.provider_label, path, exc)
            return {
                "analytics_unavailable": True,
                "provider": self.provider_label,
                "status_code": None,
                "reason": f"Zernio analytics network error: {exc}",
            }

        if resp.status_code == 402:
            detail = resp.text.strip()[:300]
            return {
                "analytics_unavailable": True,
                "provider": self.provider_label,
                "status_code": 402,
                "reason": (
                    "Analytics add-on is not enabled on this Zernio account's plan (HTTP 402)."
                    + (f" ({detail})" if detail else "")
                ),
            }

        if resp.status_code == 429:
            return {
                "analytics_unavailable": True,
                "rate_limited": True,
                "provider": self.provider_label,
                "status_code": 429,
                "reason": "Zernio analytics rate limit exceeded (HTTP 429); try refreshing in a moment.",
            }

        if resp.status_code == 202:
            parsed: dict[str, Any] = {}
            if resp.content:
                try:
                    raw = resp.json()
                    if isinstance(raw, dict):
                        parsed = raw
                except ValueError:
                    parsed = {}
            return {
                "analytics_unavailable": False,
                "syncing": True,
                "status_code": 202,
                "provider": self.provider_label,
                "reason": str(
                    parsed.get("message")
                    or "Zernio analytics metrics are currently syncing (HTTP 202)."
                ),
                **parsed,
            }

        if resp.status_code >= 400:
            detail = resp.text.strip()[:300]
            logger.warning(
                "Zernio analytics failed (%s %s -> %s): %s",
                self.provider_label,
                path,
                resp.status_code,
                detail,
            )
            return {
                "analytics_unavailable": True,
                "provider": self.provider_label,
                "status_code": resp.status_code,
                "reason": f"Zernio analytics error (HTTP {resp.status_code}): {detail or 'request failed'}",
            }

        if not resp.content:
            return {"analytics_unavailable": False, "provider": self.provider_label, "status_code": resp.status_code}
        try:
            payload = resp.json()
        except ValueError:
            return {
                "analytics_unavailable": True,
                "provider": self.provider_label,
                "status_code": resp.status_code,
                "reason": "Zernio analytics returned invalid JSON.",
            }

        if isinstance(payload, list):
            return {
                "analytics_unavailable": False,
                "provider": self.provider_label,
                "status_code": resp.status_code,
                "posts": payload,
            }
        if isinstance(payload, dict):
            nested_data = payload.get("data")
            merged = dict(nested_data) if isinstance(nested_data, dict) and "posts" in nested_data else dict(payload)
            merged.setdefault("analytics_unavailable", False)
            merged.setdefault("provider", self.provider_label)
            merged.setdefault("status_code", resp.status_code)
            return merged
        return {"analytics_unavailable": False, "provider": self.provider_label, "status_code": resp.status_code}

    def get_analytics(
        self,
        from_date: str | None = None,
        to_date: str | None = None,
        limit: int = 100,
        *,
        max_pages: int = 25,
    ) -> dict[str, Any]:
        """Fetch all paginated post-level analytics pages from GET /v1/analytics."""
        first_page = self._get_analytics_json(
            "/analytics",
            params={
                "fromDate": from_date,
                "toDate": to_date,
                "limit": limit,
            },
        )
        if (
            first_page.get("analytics_unavailable")
            or first_page.get("syncing")
            or int(first_page.get("status_code") or 200) >= 400
            or not isinstance(first_page.get("posts"), list)
        ):
            return first_page

        pagination = first_page.get("pagination")
        total_pages = 1
        if isinstance(pagination, dict):
            try:
                total_pages = max(1, min(max_pages, int(pagination.get("pages") or 1)))
            except (TypeError, ValueError):
                total_pages = 1

        if total_pages <= 1:
            return first_page

        all_posts = list(first_page["posts"])
        for page_num in range(2, total_pages + 1):
            next_page = self._get_analytics_json(
                "/analytics",
                params={
                    "fromDate": from_date,
                    "toDate": to_date,
                    "limit": limit,
                    "page": page_num,
                },
            )
            if (
                next_page.get("analytics_unavailable")
                or next_page.get("syncing")
                or int(next_page.get("status_code") or 200) >= 400
            ):
                logger.warning(
                    "Stopping Zernio /analytics pagination on page %s (%s): %s",
                    page_num,
                    self.provider_label,
                    next_page.get("reason") or next_page.get("status_code"),
                )
                break
            page_posts = next_page.get("posts")
            if not isinstance(page_posts, list) or not page_posts:
                break
            all_posts.extend(page_posts)

        merged = dict(first_page)
        merged["posts"] = all_posts
        return merged

    def get_analytics_dashboard(
        self,
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> dict[str, Any]:
        """Fetch aggregated analytics overview from GET /v1/analytics/dashboard."""
        return self._get_analytics_json(
            "/analytics/dashboard",
            params={
                "fromDate": from_date,
                "toDate": to_date,
            },
        )

    def get_accounts_health(self, *, timeout: float = 15.0) -> dict[str, Any]:
        """Fetch channel connection, token, and restriction health from GET /v1/accounts/health."""
        if not self.api_key:
            return {
                "health_unavailable": True,
                "provider": self.provider_label,
                "status_code": None,
                "reason": f"Zernio API key ({self.provider_label}) is not configured.",
                "summary": {},
                "accounts": [],
            }

        endpoint = _build_endpoint(self.settings.ZERNIO_API_URL, "/accounts/health")
        http = self._get_http_client()
        req_timeout = max(1.0, float(timeout))
        if isinstance(self.timeout, (int, float)):
            req_timeout = min(float(self.timeout), req_timeout)

        try:
            resp = http.get(
                endpoint,
                headers=self._headers(),
                timeout=req_timeout,
            )
        except httpx.RequestError as exc:
            logger.warning("Zernio /accounts/health network error (%s): %s", self.provider_label, exc)
            return {
                "health_unavailable": True,
                "provider": self.provider_label,
                "status_code": None,
                "reason": f"Zernio health network error: {exc}",
                "summary": {},
                "accounts": [],
            }

        if resp.status_code >= 400:
            detail = resp.text.strip()[:300]
            logger.warning(
                "Zernio /accounts/health failed (%s -> %s): %s",
                self.provider_label,
                resp.status_code,
                detail,
            )
            return {
                "health_unavailable": True,
                "provider": self.provider_label,
                "status_code": resp.status_code,
                "reason": f"Zernio health error (HTTP {resp.status_code}): {detail or 'request failed'}",
                "summary": {},
                "accounts": [],
            }

        try:
            payload = resp.json() if resp.content else {}
        except ValueError:
            return {
                "health_unavailable": True,
                "provider": self.provider_label,
                "status_code": resp.status_code,
                "reason": "Zernio /accounts/health returned invalid JSON.",
                "summary": {},
                "accounts": [],
            }

        if isinstance(payload, list):
            return {
                "health_unavailable": False,
                "provider": self.provider_label,
                "status_code": resp.status_code,
                "summary": {},
                "accounts": [entry for entry in payload if isinstance(entry, dict)],
            }
        if isinstance(payload, dict):
            data_node = payload.get("data") if isinstance(payload.get("data"), dict) else payload
            raw_accounts = data_node.get("accounts") if isinstance(data_node, dict) else None
            if raw_accounts is None and isinstance(payload.get("accounts"), list):
                raw_accounts = payload["accounts"]
            accounts = [entry for entry in (raw_accounts or []) if isinstance(entry, dict)]
            summary: dict[str, Any] = {}
            if isinstance(data_node, dict) and isinstance(data_node.get("summary"), dict):
                summary = data_node["summary"]
            elif isinstance(payload.get("summary"), dict):
                summary = payload["summary"]
            return {
                "health_unavailable": False,
                "provider": self.provider_label,
                "status_code": resp.status_code,
                "summary": summary,
                "accounts": accounts,
            }
        return {
            "health_unavailable": False,
            "provider": self.provider_label,
            "status_code": resp.status_code,
            "summary": {},
            "accounts": [],
        }
