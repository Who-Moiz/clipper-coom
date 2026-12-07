"""SQLite-backed persistent publishing queue with WAL mode and exponential backoff."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
from uuid import uuid4

from app.models import PublisherState, PublishItem, SourceQueueItem
from app.publisher.optimizer import DEFAULT_OPTIMAL_HOURS, compute_today_morning_peak_slot

_PRIORITY_ORDER_SQL = (
    "CASE WHEN status = 'partial' THEN 0 ELSE 1 END ASC, "
    "COALESCE(viral_score, 0.0) DESC, "
    "CASE WHEN duration IS NULL THEN 1 ELSE 0 END ASC, "
    "duration ASC, "
    "created_at ASC, "
    "rowid ASC"
)


def _normalize_title_key(title: str | None) -> str:
    """Normalize a clip title (lowercase, strip punctuation/whitespace) for duplicate checks."""
    raw = str(title or "").strip().lower()
    if not raw:
        return ""
    raw = re.sub(r"['\u2018\u2019`]", "", raw)
    raw = re.sub(r"[^\w]+", " ", raw, flags=re.UNICODE).replace("_", " ")
    return re.sub(r"\s+", " ", raw).strip()


class PublishRetryConflictError(RuntimeError):
    """Raised when attempting to manually retry a publish item in an invalid active state."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_dt(dt: datetime) -> str:
    return _to_utc(dt).isoformat()


def _parse_dt(value: str) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    dt = datetime.fromisoformat(cleaned)
    return _to_utc(dt)


def _resolve_local_tz(local_tz: tzinfo | None = None) -> tzinfo:
    if local_tz is not None:
        return local_tz
    return datetime.now().astimezone().tzinfo or timezone.utc


def clips_overlap(
    start_a: float,
    end_a: float,
    start_b: float,
    end_b: float,
    *,
    min_overlap_ratio: float = 0.5,
    tolerance_seconds: float = 10.0,
) -> bool:
    """Return True if [start_a, end_a] overlaps [start_b, end_b] by >= min_overlap_ratio or within 10s edges."""
    if abs(start_a - start_b) <= tolerance_seconds and abs(end_a - end_b) <= tolerance_seconds:
        return True
    inter = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    if inter <= 0.0:
        return False
    shortest = max(1e-6, min(end_a - start_a, end_b - start_b))
    return (inter / shortest) >= min_overlap_ratio


def _row_to_item(row: sqlite3.Row) -> PublishItem:
    keys = set(row.keys())
    tags = json.loads(row["tags_json"]) if row["tags_json"] else []
    platforms = json.loads(row["platforms_json"]) if row["platforms_json"] else []
    response_data = json.loads(row["response_json"]) if row["response_json"] else None
    raw_pr = row["platform_results_json"] if "platform_results_json" in keys else None
    platform_results = json.loads(raw_pr) if raw_pr else {}
    next_retry_at = row["next_retry_at"]
    raw_next_attempt = row["next_attempt_at"] if "next_attempt_at" in keys else None
    next_attempt_at = raw_next_attempt if raw_next_attempt is not None else next_retry_at
    raw_clip_start = row["clip_start"] if "clip_start" in keys else None
    raw_clip_end = row["clip_end"] if "clip_end" in keys else None
    raw_viral_score = row["viral_score"] if "viral_score" in keys else None
    raw_duration = row["duration"] if "duration" in keys else None
    raw_safety_flags = row["safety_flags_json"] if "safety_flags_json" in keys else None
    safety_flags = json.loads(raw_safety_flags) if raw_safety_flags else []
    safety_status = (
        str(row["safety_status"])
        if "safety_status" in keys and row["safety_status"] is not None
        else "safe"
    )
    return PublishItem(
        job_id=row["job_id"],
        clip_id=row["clip_id"],
        pipeline_job_id=row["pipeline_job_id"] if "pipeline_job_id" in keys else None,
        source_key=row["source_key"] if "source_key" in keys else None,
        clip_start=float(raw_clip_start) if raw_clip_start is not None else None,
        clip_end=float(raw_clip_end) if raw_clip_end is not None else None,
        viral_score=float(raw_viral_score) if raw_viral_score is not None else 0.0,
        duration=float(raw_duration) if raw_duration is not None else None,
        video_path=row["video_path"],
        title=row["title"] if "title" in keys and row["title"] is not None else "",
        description=row["description"] if "description" in keys and row["description"] is not None else "",
        caption=row["caption"],
        creator=row["creator"],
        game=row["game"],
        tags=tags,
        platforms=platforms,
        status=row["status"],
        safety_status=safety_status,
        safety_flags=safety_flags,
        attempts=int(row["attempts"]),
        max_attempts=int(row["max_attempts"]),
        last_error=row["last_error"],
        external_post_id=row["external_post_id"],
        dry_run=bool(row["dry_run"]),
        next_retry_at=next_retry_at,
        next_attempt_at=next_attempt_at,
        published_at=row["published_at"] if "published_at" in keys else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        platform_results=platform_results,
        response_data=response_data,
    )


def _row_to_source_item(row: sqlite3.Row) -> SourceQueueItem:
    platforms = json.loads(row["platforms_json"]) if row["platforms_json"] else []
    return SourceQueueItem(
        id=row["id"],
        url=row["url"],
        position=int(row["position"]),
        status=row["status"],
        job_id=row["job_id"],
        max_clips=int(row["max_clips"]) if row["max_clips"] is not None else None,
        dry_run=bool(row["dry_run"]) if row["dry_run"] is not None else None,
        prefer_qsv=bool(row["prefer_qsv"]) if row["prefer_qsv"] is not None else None,
        platforms=platforms,
        error=row["error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class PublishQueue:
    """Thread-safe SQLite persistent queue for clip publishing jobs."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        prioritize_short_clips: bool = True,
        short_clip_max_seconds: int = 55,
    ) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        self._prioritize_short_clips = bool(prioritize_short_clips)
        self._short_clip_max_seconds = max(1, int(short_clip_max_seconds))
        self._lock = threading.RLock()
        self._memory_conn: sqlite3.Connection | None = None

        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_db()

    def _priority_order_sql(self) -> str:
        if not self._prioritize_short_clips:
            return _PRIORITY_ORDER_SQL
        cutoff = int(self._short_clip_max_seconds)
        return (
            "CASE WHEN status = 'partial' THEN 0 ELSE 1 END ASC, "
            f"CASE WHEN duration IS NOT NULL AND duration > 0 AND duration <= {cutoff} THEN 0 ELSE 1 END ASC, "
            "COALESCE(viral_score, 0.0) DESC, "
            "CASE WHEN duration IS NULL THEN 1 ELSE 0 END ASC, "
            "duration ASC, "
            "created_at ASC, "
            "rowid ASC"
        )

    def _open_connection(self) -> sqlite3.Connection:
        target = ":memory:" if self._is_memory else str(self.db_path)
        conn = sqlite3.connect(
            target,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._is_memory:
                if self._memory_conn is None:
                    self._memory_conn = self._open_connection()
                yield self._memory_conn
            else:
                conn = self._open_connection()
                try:
                    yield conn
                finally:
                    conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            if not self._is_memory:
                conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS publish_queue (
                    job_id TEXT PRIMARY KEY,
                    clip_id TEXT NOT NULL,
                    pipeline_job_id TEXT,
                    source_key TEXT,
                    clip_start REAL,
                    clip_end REAL,
                    viral_score REAL NOT NULL DEFAULT 0.0,
                    duration REAL,
                    video_path TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    caption TEXT NOT NULL,
                    creator TEXT,
                    game TEXT,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    platforms_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'pending',
                    safety_status TEXT NOT NULL DEFAULT 'safe',
                    safety_flags_json TEXT NOT NULL DEFAULT '[]',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    last_error TEXT,
                    external_post_id TEXT,
                    dry_run INTEGER NOT NULL DEFAULT 1,
                    platform_results_json TEXT NOT NULL DEFAULT '{}',
                    response_json TEXT,
                    next_retry_at TEXT,
                    next_attempt_at TEXT,
                    published_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            existing_cols = {
                str(col_row["name"])
                for col_row in conn.execute("PRAGMA table_info(publish_queue)").fetchall()
            }
            for col_name, col_ddl in (
                ("title", "TEXT NOT NULL DEFAULT ''"),
                ("description", "TEXT NOT NULL DEFAULT ''"),
                ("platform_results_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("pipeline_job_id", "TEXT"),
                ("source_key", "TEXT"),
                ("clip_start", "REAL"),
                ("clip_end", "REAL"),
                ("viral_score", "REAL NOT NULL DEFAULT 0.0"),
                ("duration", "REAL"),
                ("next_attempt_at", "TEXT"),
                ("published_at", "TEXT"),
                ("safety_status", "TEXT NOT NULL DEFAULT 'safe'"),
                ("safety_flags_json", "TEXT NOT NULL DEFAULT '[]'"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE publish_queue ADD COLUMN {col_name} {col_ddl};")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_publish_queue_clip_id ON publish_queue(clip_id);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_publish_queue_pipeline_job ON publish_queue(pipeline_job_id);"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_publish_queue_source_key ON publish_queue(source_key);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_publish_queue_status_retry ON publish_queue(status, next_retry_at);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_publish_queue_status_attempt ON publish_queue(status, next_attempt_at);"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_publish_queue_created_at ON publish_queue(created_at);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_publish_queue_status_pub_at "
                "ON publish_queue(status, dry_run, published_at);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_publish_queue_priority "
                "ON publish_queue(status, viral_score DESC, duration ASC, created_at ASC);"
            )

            now_iso = _format_dt(_utc_now())
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS publisher_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    publish_paused INTEGER NOT NULL DEFAULT 0,
                    pause_reason TEXT,
                    paused_platform TEXT,
                    paused_at TEXT,
                    pause_kind TEXT,
                    next_scheduled_at TEXT,
                    daily_cap_override_date TEXT,
                    daily_cap_bonus_today INTEGER NOT NULL DEFAULT 0,
                    daily_cap_bonus_date TEXT,
                    effective_daily_cap INTEGER,
                    throttled_by_platform TEXT,
                    throttle_reason TEXT,
                    clean_days_at_cap INTEGER NOT NULL DEFAULT 0,
                    last_cap_eval_date TEXT,
                    last_error_date TEXT,
                    analytics_snapshot_json TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )
            pub_state_cols = {
                str(col_row["name"])
                for col_row in conn.execute("PRAGMA table_info(publisher_state)").fetchall()
            }
            for col_name, col_ddl in (
                ("pause_kind", "TEXT"),
                ("daily_cap_override_date", "TEXT"),
                ("daily_cap_bonus_today", "INTEGER NOT NULL DEFAULT 0"),
                ("daily_cap_bonus_date", "TEXT"),
                ("effective_daily_cap", "INTEGER"),
                ("throttled_by_platform", "TEXT"),
                ("throttle_reason", "TEXT"),
                ("clean_days_at_cap", "INTEGER NOT NULL DEFAULT 0"),
                ("last_cap_eval_date", "TEXT"),
                ("last_error_date", "TEXT"),
                ("analytics_snapshot_json", "TEXT"),
            ):
                if col_name not in pub_state_cols:
                    conn.execute(f"ALTER TABLE publisher_state ADD COLUMN {col_name} {col_ddl};")
            conn.execute(
                """
                INSERT OR IGNORE INTO publisher_state (id, publish_paused, updated_at)
                VALUES (1, 0, ?)
                """,
                (now_iso,),
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS source_queue (
                    id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    job_id TEXT,
                    max_clips INTEGER,
                    dry_run INTEGER,
                    prefer_qsv INTEGER,
                    platforms_json TEXT NOT NULL DEFAULT '[]',
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_source_queue_status_pos ON source_queue(status, position);"
            )

    def close(self) -> None:
        """Close any held connection (used for in-memory test databases)."""
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    def __enter__(self) -> PublishQueue:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def enqueue(
        self,
        clip_id: str,
        video_path: str | Path,
        caption: str = "",
        creator: str | None = None,
        game: str | None = None,
        tags: list[str] | None = None,
        platforms: list[str] | None = None,
        dry_run: bool = True,
        max_attempts: int = 3,
        job_id: str | None = None,
        deduplicate: bool = True,
        title: str = "",
        description: str = "",
        platform_results: dict[str, dict[str, Any]] | None = None,
        pipeline_job_id: str | None = None,
        next_attempt_at: str | None = None,
        source_key: str | None = None,
        clip_start: float | None = None,
        clip_end: float | None = None,
        viral_score: float = 0.0,
        duration: float | None = None,
        safety_status: str = "safe",
        safety_flags: Sequence[str] | None = None,
        initial_status: str | None = None,
    ) -> PublishItem:
        """Persist a new publish item or return an existing item when deduplicating by clip_id."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

        eff_duration = float(duration) if duration is not None else None
        if eff_duration is None and clip_start is not None and clip_end is not None:
            span = float(clip_end) - float(clip_start)
            if span > 0:
                eff_duration = span

        effective_caption = caption or (
            f"{title} — {description}" if title and description else (title or description)
        )
        now_iso = _format_dt(_utc_now())
        assigned_job_id = job_id or f"pub_{uuid4().hex[:12]}"
        tags_list = list(tags or [])
        platforms_list = list(platforms or [])
        pr_dict = dict(platform_results or {})
        clean_safety_status = str(safety_status or "safe").strip().lower() or "safe"
        flags_list = [str(flag).strip() for flag in (safety_flags or ()) if str(flag).strip()]
        eff_initial_status = (
            str(initial_status).strip().lower()
            if initial_status is not None and str(initial_status).strip()
            else ("needs_review" if clean_safety_status in {"needs_review", "blocked"} else "pending")
        )

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if deduplicate:
                    if job_id is not None:
                        existing_by_job = conn.execute(
                            "SELECT * FROM publish_queue WHERE job_id = ?",
                            (job_id,),
                        ).fetchone()
                        if existing_by_job is not None:
                            conn.execute("COMMIT")
                            return _row_to_item(existing_by_job)

                    existing_by_clip = conn.execute(
                        "SELECT * FROM publish_queue WHERE clip_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                        (clip_id,),
                    ).fetchone()
                    if existing_by_clip is not None:
                        conn.execute("COMMIT")
                        return _row_to_item(existing_by_clip)

                    title_key = _normalize_title_key(title)
                    if title_key:
                        cand_rows = conn.execute(
                            """
                            SELECT * FROM publish_queue
                            WHERE status IN ('published', 'publishing', 'pending')
                              AND dry_run = ?
                              AND TRIM(title) != ''
                            ORDER BY created_at DESC, rowid DESC
                            """,
                            (1 if dry_run else 0,),
                        ).fetchall()
                        for cand_row in cand_rows:
                            if _normalize_title_key(cand_row["title"]) == title_key:
                                conn.execute("COMMIT")
                                return _row_to_item(cand_row)

                conn.execute(
                    """
                    INSERT INTO publish_queue (
                        job_id, clip_id, pipeline_job_id, source_key, clip_start, clip_end,
                        viral_score, duration, video_path, title, description, caption, creator, game,
                        tags_json, platforms_json, status, safety_status, safety_flags_json,
                        attempts, max_attempts,
                        last_error, external_post_id, dry_run, platform_results_json, response_json,
                        next_retry_at, next_attempt_at, published_at, created_at, updated_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, 0, ?, NULL, NULL, ?, ?, NULL, ?, ?, NULL, ?, ?
                    )
                    """,
                    (
                        assigned_job_id,
                        clip_id,
                        pipeline_job_id,
                        source_key,
                        float(clip_start) if clip_start is not None else None,
                        float(clip_end) if clip_end is not None else None,
                        float(viral_score or 0.0),
                        eff_duration,
                        str(video_path),
                        title,
                        description,
                        effective_caption,
                        creator,
                        game,
                        json.dumps(tags_list),
                        json.dumps(platforms_list),
                        eff_initial_status,
                        clean_safety_status,
                        json.dumps(flags_list),
                        int(max_attempts),
                        1 if dry_run else 0,
                        json.dumps(pr_dict),
                        next_attempt_at,
                        next_attempt_at,
                        now_iso,
                        now_iso,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (assigned_job_id,),
                ).fetchone()
                conn.execute("COMMIT")
                assert row is not None
                return _row_to_item(row)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get(self, job_id: str) -> PublishItem | None:
        """Fetch a single publish item by job_id."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM publish_queue WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return _row_to_item(row) if row is not None else None

    def list_items(self, limit: int = 50, status: str | None = None) -> list[PublishItem]:
        """List queued publish items (priority-ordered for active/pending statuses, newest-first otherwise)."""
        if limit <= 0:
            return []
        order_sql = self._priority_order_sql()
        with self._connection() as conn:
            if status is not None:
                row_order = order_sql if status in {"pending", "retry", "partial"} else "created_at DESC, rowid DESC"
                rows = conn.execute(
                    f"SELECT * FROM publish_queue WHERE status = ? ORDER BY {row_order} LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM publish_queue ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [_row_to_item(row) for row in rows]

    def list_active_items(self, limit: int = 200) -> list[PublishItem]:
        """List active/pending/scheduled/partial/failed publish items in priority publish order."""
        if limit <= 0:
            return []
        order_sql = self._priority_order_sql()
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM publish_queue
                WHERE status NOT IN ('published', 'dry_run', 'rejected')
                ORDER BY {order_sql}
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [_row_to_item(row) for row in rows]

    def count_items(self, *, status: str | None = None, active_only: bool = False) -> int:
        """Count publish_queue rows matching optional status or active_only filter."""
        with self._connection() as conn:
            if status is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM publish_queue WHERE status = ?",
                    (status,),
                ).fetchone()
            elif active_only:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM publish_queue WHERE status NOT IN ('published', 'dry_run', 'rejected')"
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS c FROM publish_queue").fetchone()
            return int(row["c"]) if row is not None else 0

    def list_unresolved_error_items(self, limit: int = 50) -> list[PublishItem]:
        """List newest failed, retry, or partial queue items for local platform alert inspection."""
        if limit <= 0:
            return []
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM publish_queue
                WHERE status IN ('failed', 'retry', 'partial')
                  AND (last_error IS NOT NULL OR platform_results_json != '{}')
                ORDER BY updated_at DESC, rowid DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [_row_to_item(row) for row in rows]

    def backfill_clip_metrics(self, metrics_by_clip: dict[str, tuple[float, float | None]]) -> int:
        """Backfill missing viral_score or duration onto existing publish_queue rows by clip_id."""
        if not metrics_by_clip:
            return 0
        updated_count = 0
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                rows = conn.execute(
                    """
                    SELECT job_id, clip_id, viral_score, duration
                    FROM publish_queue
                    WHERE COALESCE(viral_score, 0.0) = 0.0 OR duration IS NULL
                    """
                ).fetchall()
                for row in rows:
                    entry = metrics_by_clip.get(str(row["clip_id"]))
                    if entry is None:
                        continue
                    score_val, dur_val = entry
                    cur_score = float(row["viral_score"] or 0.0)
                    next_score = float(score_val) if cur_score == 0.0 and score_val else cur_score
                    next_dur = row["duration"] if row["duration"] is not None else dur_val
                    if next_score != cur_score or (row["duration"] is None and next_dur is not None):
                        conn.execute(
                            """
                            UPDATE publish_queue
                            SET viral_score = ?, duration = COALESCE(duration, ?)
                            WHERE job_id = ?
                            """,
                            (next_score, next_dur, row["job_id"]),
                        )
                        updated_count += 1
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return updated_count

    def list_clip_statuses(self) -> dict[str, tuple[str, bool]]:
        """Return newest-first (status, dry_run) keyed by clip_id across all queue rows."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT clip_id, status, dry_run FROM publish_queue ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        statuses: dict[str, tuple[str, bool]] = {}
        for row in rows:
            clip_id = str(row["clip_id"])
            if clip_id not in statuses:
                statuses[clip_id] = (str(row["status"]), bool(row["dry_run"]))
        return statuses

    def list_published_items(
        self,
        *,
        include_dry_run: bool = False,
        limit: int = 200,
    ) -> list[PublishItem]:
        """List published clips newest-first, optionally including historical dry_run entries."""
        if limit <= 0:
            return []
        with self._connection() as conn:
            if include_dry_run:
                rows = conn.execute(
                    """
                    SELECT * FROM publish_queue
                    WHERE status IN ('published', 'dry_run')
                    ORDER BY COALESCE(published_at, updated_at) DESC, rowid DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM publish_queue
                    WHERE status = 'published'
                    ORDER BY COALESCE(published_at, updated_at) DESC, rowid DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
            return [_row_to_item(row) for row in rows]

    def count_unfinished_for_pipeline_job(self, pipeline_job_id: str) -> tuple[int, int]:
        """Return (total_clips, unfinished_clips) belonging to a pipeline job."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_count,
                    SUM(CASE WHEN status NOT IN ('published', 'rejected') THEN 1 ELSE 0 END) AS unfinished_count
                FROM publish_queue
                WHERE pipeline_job_id = ?
                """,
                (pipeline_job_id,),
            ).fetchone()
            if row is None:
                return (0, 0)
            return int(row["total_count"] or 0), int(row["unfinished_count"] or 0)

    def has_overlapping_clip(
        self,
        source_key: str,
        start: float,
        end: float,
        min_overlap_ratio: float = 0.5,
        *,
        exclude_dry_run: bool = True,
    ) -> bool:
        """Return True if any queued or published clip for source_key overlaps [start, end]."""
        normalized_key = str(source_key or "").strip()
        if not normalized_key:
            return False

        statuses = ("pending", "needs_review", "processing", "publishing", "retry", "partial", "published")
        if not exclude_dry_run:
            statuses = (*statuses, "dry_run")
        placeholders = ", ".join("?" for _ in statuses)
        query = (
            f"SELECT clip_start, clip_end FROM publish_queue "
            f"WHERE source_key = ? "
            f"AND clip_start IS NOT NULL AND clip_end IS NOT NULL "
            f"AND status IN ({placeholders})"
        )
        params: list[Any] = [normalized_key, *statuses]
        if exclude_dry_run:
            query += " AND dry_run = 0"

        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        for row in rows:
            if clips_overlap(
                start,
                end,
                float(row["clip_start"]),
                float(row["clip_end"]),
                min_overlap_ratio=min_overlap_ratio,
            ):
                return True
        return False

    def _count_published_today_conn(
        self,
        conn: sqlite3.Connection,
        *,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> int:
        tz = _resolve_local_tz(local_tz)
        current_now = _utc_now() if now is None else _to_utc(now)
        target_date = current_now.astimezone(tz).date()
        rows = conn.execute(
            """
            SELECT published_at FROM publish_queue
            WHERE status = 'published' AND dry_run = 0 AND published_at IS NOT NULL
            """
        ).fetchall()
        count = 0
        for row in rows:
            raw_pub = row["published_at"]
            if not raw_pub:
                continue
            try:
                pub_local = _parse_dt(str(raw_pub)).astimezone(tz)
            except ValueError:
                continue
            if pub_local.date() == target_date:
                count += 1
        return count

    def _count_platform_published_today_conn(
        self,
        conn: sqlite3.Connection,
        platform: str | None,
        *,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> int:
        tz = _resolve_local_tz(local_tz)
        current_now = _utc_now() if now is None else _to_utc(now)
        target_date = current_now.astimezone(tz).date()
        target_plat = str(platform or "").strip().lower()
        if not target_plat:
            return self._count_published_today_conn(conn, now=current_now, local_tz=tz)

        rows = conn.execute(
            """
            SELECT status, published_at, updated_at, platform_results_json
            FROM publish_queue
            WHERE dry_run = 0 AND status IN ('published', 'partial', 'retry', 'publishing')
            """
        ).fetchall()
        count = 0
        for row in rows:
            raw_dt = row["published_at"] or row["updated_at"]
            if not raw_dt:
                continue
            try:
                row_local = _parse_dt(str(raw_dt)).astimezone(tz)
            except ValueError:
                continue
            if row_local.date() != target_date:
                continue

            raw_pr = row["platform_results_json"]
            pr = json.loads(raw_pr) if raw_pr else {}
            if isinstance(pr, dict) and pr:
                plat_info = pr.get(target_plat)
                if isinstance(plat_info, dict) and plat_info.get("status") == "published":
                    count += 1
            elif row["status"] == "published":
                count += 1
        return count

    def count_published_today(
        self,
        now: datetime | None = None,
        *,
        local_tz: tzinfo | None = None,
    ) -> int:
        """Count live clips successfully published today in local time."""
        with self._connection() as conn:
            return self._count_published_today_conn(conn, now=now, local_tz=local_tz)

    def save_analytics_snapshot(self, videos: list[dict[str, Any]]) -> None:
        """Persist the latest Zernio analytics video view snapshot for offline peak-hour learning."""
        now_iso = _format_dt(_utc_now())
        payload = json.dumps(list(videos))
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE publisher_state SET analytics_snapshot_json = ?, updated_at = ? WHERE id = 1",
                    (payload, now_iso),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def load_analytics_snapshot(self) -> list[dict[str, Any]]:
        """Load the persisted Zernio analytics snapshot if present."""
        with self._connection() as conn:
            row = conn.execute("SELECT analytics_snapshot_json FROM publisher_state WHERE id = 1").fetchone()
            if row is None or not row["analytics_snapshot_json"]:
                return []
            try:
                parsed = json.loads(row["analytics_snapshot_json"])
            except ValueError:
                return []
            return parsed if isinstance(parsed, list) else []

    def _build_publisher_state(
        self,
        conn: sqlite3.Connection,
        *,
        max_per_day: int = 14,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> PublisherState:
        state_row = conn.execute("SELECT * FROM publisher_state WHERE id = 1").fetchone()
        order_sql = self._priority_order_sql()
        actionable_rows = conn.execute(
            f"""
            SELECT clip_id, status, next_retry_at, next_attempt_at
            FROM publish_queue
            WHERE status IN ('pending', 'retry')
               OR (status = 'partial' AND COALESCE(next_attempt_at, next_retry_at) IS NOT NULL)
            ORDER BY {order_sql}
            """
        ).fetchall()

        tz = _resolve_local_tz(local_tz)
        current_now = _utc_now() if now is None else _to_utc(now)
        today_local_str = current_now.astimezone(tz).date().isoformat()
        state_keys = set(state_row.keys()) if state_row is not None else set()
        raw_bonus_date = (
            state_row["daily_cap_bonus_date"]
            if state_row is not None and "daily_cap_bonus_date" in state_keys
            else None
        )
        raw_bonus_count = (
            state_row["daily_cap_bonus_today"]
            if state_row is not None and "daily_cap_bonus_today" in state_keys
            else 0
        )

        raw_eff_cap = (
            state_row["effective_daily_cap"]
            if state_row is not None and "effective_daily_cap" in state_keys
            else None
        )
        throttled_by = (
            state_row["throttled_by_platform"]
            if state_row is not None and "throttled_by_platform" in state_keys
            else None
        )
        throttle_reason = (
            state_row["throttle_reason"]
            if state_row is not None and "throttle_reason" in state_keys
            else None
        )
        pause_kind = (
            state_row["pause_kind"]
            if state_row is not None and "pause_kind" in state_keys
            else None
        )
        clean_days = (
            int(state_row["clean_days_at_cap"] or 0)
            if state_row is not None and "clean_days_at_cap" in state_keys
            else 0
        )
        last_cap_eval = (
            state_row["last_cap_eval_date"]
            if state_row is not None and "last_cap_eval_date" in state_keys
            else None
        )

        published_today = self._count_published_today_conn(conn, now=current_now, local_tz=tz)
        eff_max_per_day = max(0, int(max_per_day))
        resolved_daily_cap = (
            min(eff_max_per_day, max(1, int(raw_eff_cap)))
            if (raw_eff_cap is not None and eff_max_per_day > 0)
            else eff_max_per_day
        )
        is_throttled = eff_max_per_day > 0 and resolved_daily_cap < eff_max_per_day
        bonus_today = (
            max(0, int(raw_bonus_count or 0))
            if (not is_throttled and raw_bonus_date and str(raw_bonus_date) == today_local_str)
            else 0
        )
        effective_cap_limit = (
            resolved_daily_cap
            if is_throttled
            else (resolved_daily_cap + bonus_today if resolved_daily_cap > 0 else 0)
        )
        is_paused = bool(state_row["publish_paused"]) if state_row is not None else False
        daily_cap_reached = (
            effective_cap_limit > 0
            and published_today >= effective_cap_limit
            and not is_paused
        )

        state_sched = state_row["next_scheduled_at"] if state_row is not None else None
        drip_gate = _parse_dt(str(state_sched)) if state_sched else None

        next_clip_id: str | None = None
        next_sched: str | None = None
        if actionable_rows:
            due_now_entry: tuple[sqlite3.Row, datetime, bool] | None = None
            future_entries: list[tuple[sqlite3.Row, datetime]] = []
            for row in actionable_rows:
                raw_attempt = row["next_attempt_at"]
                due_str = raw_attempt if raw_attempt is not None else row["next_retry_at"]
                row_due_dt = _parse_dt(str(due_str)) if due_str is not None else None
                if row["status"] == "pending":
                    gates = [dt for dt in (row_due_dt, drip_gate) if dt is not None]
                    eff_dt = max(gates) if gates else current_now
                    has_explicit_sched = bool(gates)
                else:
                    eff_dt = row_due_dt if row_due_dt is not None else current_now
                    has_explicit_sched = row_due_dt is not None
                if eff_dt <= current_now:
                    due_now_entry = (row, eff_dt, has_explicit_sched)
                    break
                future_entries.append((row, eff_dt))

            if due_now_entry is not None:
                chosen_row, chosen_dt, has_explicit = due_now_entry
                next_clip_id = str(chosen_row["clip_id"])
                if has_explicit:
                    next_sched = _format_dt(chosen_dt)
                elif state_sched and daily_cap_reached:
                    next_sched = str(state_sched)
            elif future_entries:
                earliest_dt = min(dt for _, dt in future_entries)
                for row, eff_dt in future_entries:
                    if eff_dt == earliest_dt:
                        next_clip_id = str(row["clip_id"])
                        next_sched = _format_dt(earliest_dt)
                        break
        elif state_sched and daily_cap_reached:
            next_sched = str(state_sched)

        if state_row is None:
            return PublisherState(
                next_scheduled_at=next_sched,
                next_scheduled_clip_id=next_clip_id,
                published_today=published_today,
                publish_max_per_day=eff_max_per_day,
                effective_daily_cap=resolved_daily_cap,
                daily_cap_reached=daily_cap_reached,
                daily_cap_bonus_today=bonus_today,
            )

        return PublisherState(
            publish_paused=is_paused,
            pause_reason=state_row["pause_reason"],
            paused_platform=state_row["paused_platform"],
            paused_at=state_row["paused_at"],
            pause_kind=pause_kind,
            next_scheduled_at=next_sched,
            next_scheduled_clip_id=next_clip_id,
            published_today=published_today,
            publish_max_per_day=eff_max_per_day,
            effective_daily_cap=resolved_daily_cap,
            throttled_by_platform=throttled_by,
            throttle_reason=throttle_reason,
            clean_days_at_cap=clean_days,
            last_cap_eval_date=last_cap_eval,
            daily_cap_reached=daily_cap_reached,
            daily_cap_bonus_today=bonus_today,
            updated_at=state_row["updated_at"],
        )

    def has_actionable_items(self) -> bool:
        """Return True when at least one pending, retry, or partial item exists in the queue."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM publish_queue WHERE status IN ('pending', 'retry', 'partial') LIMIT 1"
            ).fetchone()
            return row is not None

    def grant_daily_cap_bonus(
        self,
        *,
        now: datetime | None = None,
        max_per_day: int = 14,
        local_tz: tzinfo | None = None,
    ) -> tuple[bool, PublisherState]:
        """Increment today's single-use forced-publish bonus by +1 when not under an active throttle."""
        tz = _resolve_local_tz(local_tz)
        current_now = _utc_now() if now is None else _to_utc(now)
        now_iso = _format_dt(current_now)
        today_str = current_now.astimezone(tz).date().isoformat()
        eff_max_per_day = max(0, int(max_per_day))
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                state_row = conn.execute("SELECT * FROM publisher_state WHERE id = 1").fetchone()
                state_keys = set(state_row.keys()) if state_row is not None else set()
                raw_eff_cap = (
                    state_row["effective_daily_cap"]
                    if state_row is not None and "effective_daily_cap" in state_keys
                    else None
                )
                resolved_cap = (
                    min(eff_max_per_day, max(1, int(raw_eff_cap)))
                    if (raw_eff_cap is not None and eff_max_per_day > 0)
                    else eff_max_per_day
                )
                if eff_max_per_day > 0 and resolved_cap < eff_max_per_day:
                    state = self._build_publisher_state(
                        conn, max_per_day=max_per_day, now=current_now, local_tz=tz
                    )
                    conn.execute("COMMIT")
                    return False, state

                cur_bonus_date = (
                    state_row["daily_cap_bonus_date"]
                    if state_row is not None and "daily_cap_bonus_date" in state_keys
                    else None
                )
                cur_bonus = (
                    int(state_row["daily_cap_bonus_today"] or 0)
                    if state_row is not None
                    and "daily_cap_bonus_today" in state_keys
                    and cur_bonus_date == today_str
                    else 0
                )
                conn.execute(
                    """
                    UPDATE publisher_state
                    SET daily_cap_bonus_today = ?,
                        daily_cap_bonus_date = ?,
                        daily_cap_override_date = NULL,
                        updated_at = ?
                    WHERE id = 1
                    """,
                    (cur_bonus + 1, today_str, now_iso),
                )
                state = self._build_publisher_state(
                    conn, max_per_day=max_per_day, now=current_now, local_tz=tz
                )
                conn.execute("COMMIT")
                return True, state
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_publisher_state(
        self,
        *,
        max_per_day: int = 14,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> PublisherState:
        """Return persistent drip scheduler pause, daily cap, and next scheduled publish timestamps."""
        with self._connection() as conn:
            return self._build_publisher_state(conn, max_per_day=max_per_day, now=now, local_tz=local_tz)

    def pause_publishing(
        self,
        *,
        platform: str | None,
        reason: str,
        pause_kind: str = "quota",
        now: datetime | None = None,
        max_per_day: int = 14,
        local_tz: tzinfo | None = None,
    ) -> PublisherState:
        """Persist publish_paused=True in SQLite so quota/restriction halts survive restarts."""
        tz = _resolve_local_tz(local_tz)
        current_now = now if now is not None else _utc_now()
        current_now = _to_utc(current_now)
        now_iso = _format_dt(current_now)
        today_local_str = current_now.astimezone(tz).date().isoformat()
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE publisher_state
                    SET publish_paused = 1,
                        pause_reason = ?,
                        paused_platform = ?,
                        paused_at = COALESCE(paused_at, ?),
                        pause_kind = ?,
                        clean_days_at_cap = 0,
                        last_cap_eval_date = ?,
                        last_error_date = ?,
                        updated_at = ?
                    WHERE id = 1
                    """,
                    (str(reason), platform, now_iso, pause_kind, today_local_str, today_local_str, now_iso),
                )
                state = self._build_publisher_state(
                    conn, max_per_day=max_per_day, now=current_now, local_tz=tz
                )
                conn.execute("COMMIT")
                return state
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def resume_publishing(
        self,
        *,
        now: datetime | None = None,
        max_per_day: int = 14,
        local_tz: tzinfo | None = None,
    ) -> PublisherState:
        """Clear persistent quota/restriction pause state so publishing can resume immediately."""
        current_now = now if now is not None else _utc_now()
        current_now = _to_utc(current_now)
        now_iso = _format_dt(current_now)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE publisher_state
                    SET publish_paused = 0,
                        pause_reason = NULL,
                        paused_platform = NULL,
                        paused_at = NULL,
                        pause_kind = NULL,
                        next_scheduled_at = NULL,
                        updated_at = ?
                    WHERE id = 1
                    """,
                    (now_iso,),
                )
                rows = conn.execute(
                    """
                    SELECT job_id, next_retry_at, next_attempt_at
                    FROM publish_queue
                    WHERE status IN ('retry', 'partial')
                      AND COALESCE(next_attempt_at, next_retry_at) IS NOT NULL
                    """
                ).fetchall()
                for row in rows:
                    raw_retry = row["next_retry_at"]
                    raw_attempt = row["next_attempt_at"]
                    eff_retry = (
                        now_iso
                        if raw_retry is not None and _parse_dt(str(raw_retry)) > current_now
                        else raw_retry
                    )
                    eff_attempt = (
                        now_iso
                        if raw_attempt is not None and _parse_dt(str(raw_attempt)) > current_now
                        else raw_attempt
                    )
                    conn.execute(
                        """
                        UPDATE publish_queue
                        SET next_retry_at = ?,
                            next_attempt_at = ?,
                            updated_at = ?
                        WHERE job_id = ?
                        """,
                        (eff_retry, eff_attempt, now_iso, row["job_id"]),
                    )
                conn.execute("COMMIT")
                return self._build_publisher_state(
                    conn, max_per_day=max_per_day, now=current_now, local_tz=local_tz
                )
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def evaluate_daily_rollover(
        self,
        *,
        now: datetime | None = None,
        max_per_day: int = 14,
        adaptive_cap_enabled: bool = True,
        recovery_clean_days: int = 2,
        recovery_step: int = 3,
        optimal_hours: Sequence[int] | None = None,
        local_tz: tzinfo | None = None,
        jitter_fn: Callable[[int, int], int] | None = None,
    ) -> PublisherState:
        """Auto-unpause prior-day quota pauses at day rollover and step up throttled caps cleanly."""
        tz = _resolve_local_tz(local_tz)
        current_now = now if now is not None else _utc_now()
        current_now = _to_utc(current_now)
        now_iso = _format_dt(current_now)
        today_str = current_now.astimezone(tz).date().isoformat()
        configured_max = max(0, int(max_per_day))
        hours = list(optimal_hours) if optimal_hours is not None else list(DEFAULT_OPTIMAL_HOURS)

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                state_row = conn.execute("SELECT * FROM publisher_state WHERE id = 1").fetchone()
                if state_row is None:
                    conn.execute("COMMIT")
                    return self._build_publisher_state(
                        conn, max_per_day=configured_max, now=current_now, local_tz=tz
                    )

                keys = set(state_row.keys())
                is_paused = bool(state_row["publish_paused"])
                p_kind = state_row["pause_kind"] if "pause_kind" in keys else None
                paused_at_raw = state_row["paused_at"]
                paused_date_str = (
                    _parse_dt(str(paused_at_raw)).astimezone(tz).date().isoformat()
                    if paused_at_raw
                    else None
                )
                raw_eff_cap = state_row["effective_daily_cap"] if "effective_daily_cap" in keys else None
                eff_cap = (
                    min(configured_max, max(1, int(raw_eff_cap)))
                    if (raw_eff_cap is not None and configured_max > 0)
                    else configured_max
                )
                clean_days = int(state_row["clean_days_at_cap"] or 0) if "clean_days_at_cap" in keys else 0
                last_eval = state_row["last_cap_eval_date"] if "last_cap_eval_date" in keys else None
                last_err = state_row["last_error_date"] if "last_error_date" in keys else None
                throttled_by = (
                    state_row["throttled_by_platform"] if "throttled_by_platform" in keys else None
                )
                throttle_reason = state_row["throttle_reason"] if "throttle_reason" in keys else None
                bonus_date = (
                    state_row["daily_cap_bonus_date"] if "daily_cap_bonus_date" in keys else None
                )
                cur_bonus = (
                    int(state_row["daily_cap_bonus_today"] or 0)
                    if "daily_cap_bonus_today" in keys
                    else 0
                )
                if bonus_date and str(bonus_date) == today_str:
                    new_bonus_date = bonus_date
                    new_bonus_today = cur_bonus
                else:
                    new_bonus_date = None
                    new_bonus_today = 0
                auto_unpause_quota = (
                    is_paused
                    and p_kind != "account_restricted"
                    and paused_date_str is not None
                    and paused_date_str < today_str
                )

                if last_eval is not None and str(last_eval) < today_str:
                    # Only count yesterday as clean when it had zero quota/restriction hits and is not stuck paused.
                    prev_had_error = bool(last_err and str(last_err) >= str(last_eval)) or bool(
                        paused_date_str and paused_date_str >= str(last_eval)
                    )
                    if (
                        adaptive_cap_enabled
                        and configured_max > 0
                        and eff_cap < configured_max
                        and not prev_had_error
                        and not (is_paused and not auto_unpause_quota)
                    ):
                        clean_days += 1
                        if clean_days >= max(1, int(recovery_clean_days)):
                            eff_cap = min(configured_max, eff_cap + max(1, int(recovery_step)))
                            clean_days = 0
                            if eff_cap >= configured_max:
                                throttled_by = None
                                throttle_reason = None
                    elif prev_had_error:
                        clean_days = 0
                    last_eval = today_str
                elif last_eval is None and eff_cap < configured_max and configured_max > 0:
                    last_eval = today_str

                stored_eff_cap = eff_cap if (configured_max > 0 and eff_cap < configured_max) else None

                if auto_unpause_quota:
                    morning_utc = compute_today_morning_peak_slot(
                        current_now,
                        optimal_hours=hours,
                        local_tz=tz,
                        jitter_fn=jitter_fn,
                    )
                    morning_iso = _format_dt(morning_utc)
                    conn.execute(
                        """
                        UPDATE publisher_state
                        SET publish_paused = 0,
                            pause_reason = NULL,
                            paused_platform = NULL,
                            paused_at = NULL,
                            pause_kind = NULL,
                            daily_cap_override_date = NULL,
                            daily_cap_bonus_today = ?,
                            daily_cap_bonus_date = ?,
                            effective_daily_cap = ?,
                            throttled_by_platform = ?,
                            throttle_reason = ?,
                            clean_days_at_cap = ?,
                            last_cap_eval_date = ?,
                            next_scheduled_at = ?,
                            updated_at = ?
                        WHERE id = 1
                        """,
                        (
                            new_bonus_today,
                            new_bonus_date,
                            stored_eff_cap,
                            throttled_by,
                            throttle_reason,
                            clean_days,
                            last_eval,
                            morning_iso,
                            now_iso,
                        ),
                    )
                    next_row = conn.execute(
                        f"""
                        SELECT job_id, status FROM publish_queue
                        WHERE status IN ('pending', 'retry')
                           OR (status = 'partial' AND COALESCE(next_attempt_at, next_retry_at) IS NOT NULL)
                        ORDER BY {self._priority_order_sql()}
                        LIMIT 1
                        """
                    ).fetchone()
                    if next_row is not None:
                        if next_row["status"] in {"retry", "partial"}:
                            conn.execute(
                                """
                                UPDATE publish_queue
                                SET next_attempt_at = ?, next_retry_at = ?, updated_at = ?
                                WHERE job_id = ?
                                """,
                                (morning_iso, morning_iso, now_iso, next_row["job_id"]),
                            )
                        else:
                            conn.execute(
                                """
                                UPDATE publish_queue
                                SET next_attempt_at = ?, updated_at = ?
                                WHERE job_id = ?
                                """,
                                (morning_iso, now_iso, next_row["job_id"]),
                            )
                    else:
                        conn.execute(
                            "UPDATE publisher_state SET next_scheduled_at = NULL WHERE id = 1"
                        )
                else:
                    conn.execute(
                        """
                        UPDATE publisher_state
                        SET daily_cap_override_date = NULL,
                            daily_cap_bonus_today = ?,
                            daily_cap_bonus_date = ?,
                            effective_daily_cap = ?,
                            throttled_by_platform = ?,
                            throttle_reason = ?,
                            clean_days_at_cap = ?,
                            last_cap_eval_date = ?,
                            updated_at = ?
                        WHERE id = 1
                        """,
                        (
                            new_bonus_today,
                            new_bonus_date,
                            stored_eff_cap,
                            throttled_by,
                            throttle_reason,
                            clean_days,
                            last_eval,
                            now_iso,
                        ),
                    )

                state = self._build_publisher_state(
                    conn, max_per_day=configured_max, now=current_now, local_tz=tz
                )
                conn.execute("COMMIT")
                return state
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def reset_adaptive_cap(
        self,
        *,
        max_per_day: int = 14,
        now: datetime | None = None,
        local_tz: tzinfo | None = None,
    ) -> PublisherState:
        """Manually restore effective_daily_cap back to configured PUBLISH_MAX_PER_DAY."""
        tz = _resolve_local_tz(local_tz)
        current_now = now if now is not None else _utc_now()
        current_now = _to_utc(current_now)
        now_iso = _format_dt(current_now)
        today_str = current_now.astimezone(tz).date().isoformat()
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                state_row = conn.execute("SELECT * FROM publisher_state WHERE id = 1").fetchone()
                is_paused = bool(state_row["publish_paused"]) if state_row is not None else False
                published_today = self._count_published_today_conn(conn, now=current_now, local_tz=tz)
                cap_open = max_per_day <= 0 or published_today < max_per_day

                conn.execute(
                    """
                    UPDATE publisher_state
                    SET effective_daily_cap = NULL,
                        throttled_by_platform = NULL,
                        throttle_reason = NULL,
                        clean_days_at_cap = 0,
                        last_cap_eval_date = ?,
                        updated_at = ?
                    WHERE id = 1
                    """,
                    (today_str, now_iso),
                )
                if not is_paused and cap_open and state_row is not None and state_row["next_scheduled_at"]:
                    sched_dt = _parse_dt(str(state_row["next_scheduled_at"]))
                    if sched_dt.astimezone(tz).date().isoformat() > today_str:
                        conn.execute(
                            "UPDATE publisher_state SET next_scheduled_at = NULL, updated_at = ? WHERE id = 1",
                            (now_iso,),
                        )
                        conn.execute(
                            """
                            UPDATE publish_queue
                            SET next_attempt_at = CASE WHEN next_attempt_at > ? THEN ? ELSE next_attempt_at END,
                                next_retry_at = CASE WHEN next_retry_at > ? THEN ? ELSE next_retry_at END,
                                updated_at = ?
                            WHERE status IN ('pending', 'retry', 'partial')
                            """,
                            (now_iso, now_iso, now_iso, now_iso, now_iso),
                        )
                state = self._build_publisher_state(
                    conn, max_per_day=max_per_day, now=current_now, local_tz=tz
                )
                conn.execute("COMMIT")
                return state
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def has_due_partial_item(self, now: datetime | None = None) -> bool:
        """Return True if a partial item has an expired retry/attempt timer and is due right now."""
        current_now = now if now is not None else _utc_now()
        current_now = _to_utc(current_now)
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT next_attempt_at, next_retry_at
                FROM publish_queue
                WHERE status = 'partial'
                  AND COALESCE(next_attempt_at, next_retry_at) IS NOT NULL
                """
            ).fetchall()
        for row in rows:
            raw_attempt = row["next_attempt_at"]
            due_str = raw_attempt if raw_attempt is not None else row["next_retry_at"]
            if due_str is not None and _parse_dt(str(due_str)) <= current_now:
                return True
        return False

    def claim_next_due(
        self,
        now: datetime | None = None,
        exclude_job_ids: set[str] | None = None,
        *,
        respect_pause: bool = True,
        ignore_schedule: bool = False,
        partial_only: bool = False,
    ) -> PublishItem | None:
        """Atomically claim the highest-priority due item (optionally limited to partial items)."""
        current_now = now if now is not None else _utc_now()
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        now_iso = _format_dt(current_now)
        excluded = exclude_job_ids or set()

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                state_row = conn.execute("SELECT * FROM publisher_state WHERE id = 1").fetchone()
                if respect_pause and state_row is not None and bool(state_row["publish_paused"]):
                    conn.execute("COMMIT")
                    return None

                drip_gate = (
                    _parse_dt(state_row["next_scheduled_at"])
                    if state_row is not None and state_row["next_scheduled_at"]
                    else None
                )

                order_sql = self._priority_order_sql()
                if partial_only:
                    where_sql = (
                        "status = 'partial'"
                        if ignore_schedule
                        else "status = 'partial' AND COALESCE(next_attempt_at, next_retry_at) IS NOT NULL"
                    )
                    rows = conn.execute(
                        f"SELECT * FROM publish_queue WHERE {where_sql} ORDER BY {order_sql}"
                    ).fetchall()
                elif ignore_schedule:
                    rows = conn.execute(
                        f"""
                        SELECT * FROM publish_queue
                        WHERE status IN ('pending', 'retry', 'partial')
                        ORDER BY {order_sql}
                        """
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"""
                        SELECT * FROM publish_queue
                        WHERE status IN ('pending', 'retry')
                           OR (status = 'partial' AND COALESCE(next_attempt_at, next_retry_at) IS NOT NULL)
                        ORDER BY {order_sql}
                        """
                    ).fetchall()
                for row in rows:
                    if row["job_id"] in excluded:
                        continue
                    keys = set(row.keys())
                    raw_attempt = row["next_attempt_at"] if "next_attempt_at" in keys else None
                    due_str = raw_attempt if raw_attempt is not None else row["next_retry_at"]
                    if not ignore_schedule:
                        if due_str is not None and _parse_dt(due_str) > current_now:
                            continue
                        if row["status"] == "pending" and drip_gate is not None and drip_gate > current_now:
                            continue

                    cursor = conn.execute(
                        """
                        UPDATE publish_queue
                        SET status = 'processing', updated_at = ?
                        WHERE job_id = ? AND status IN ('pending', 'retry', 'partial')
                        """,
                        (now_iso, row["job_id"]),
                    )
                    if cursor.rowcount == 1:
                        if ignore_schedule or (drip_gate is not None and drip_gate <= current_now):
                            conn.execute(
                                "UPDATE publisher_state SET next_scheduled_at = NULL, updated_at = ? WHERE id = 1",
                                (now_iso,),
                            )
                        updated = conn.execute(
                            "SELECT * FROM publish_queue WHERE job_id = ?",
                            (row["job_id"],),
                        ).fetchone()
                        conn.execute("COMMIT")
                        assert updated is not None
                        return _row_to_item(updated)

                conn.execute("COMMIT")
                return None
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def schedule_next_at(
        self,
        target_at: datetime,
        now: datetime | None = None,
        *,
        preserve_when_empty: bool = False,
        include_retries: bool = False,
    ) -> PublishItem | None:
        """Set next_attempt_at on the next queued item and update persistent next_scheduled_at."""
        current_now = now if now is not None else _utc_now()
        current_now = _to_utc(current_now)
        now_iso = _format_dt(current_now)
        target_iso = _format_dt(target_at)

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                order_sql = self._priority_order_sql()
                if include_retries:
                    next_row = conn.execute(
                        f"""
                        SELECT * FROM publish_queue
                        WHERE status IN ('pending', 'retry')
                           OR (status = 'partial' AND COALESCE(next_attempt_at, next_retry_at) IS NOT NULL)
                        ORDER BY {order_sql}
                        LIMIT 1
                        """
                    ).fetchone()
                else:
                    next_row = conn.execute(
                        f"""
                        SELECT * FROM publish_queue
                        WHERE status = 'pending'
                        ORDER BY {order_sql}
                        LIMIT 1
                        """
                    ).fetchone()

                if next_row is None:
                    sched_val = target_iso if preserve_when_empty else None
                    conn.execute(
                        "UPDATE publisher_state SET next_scheduled_at = ?, updated_at = ? WHERE id = 1",
                        (sched_val, now_iso),
                    )
                    conn.execute("COMMIT")
                    return None

                if next_row["status"] == "retry" or next_row["status"] == "partial":
                    conn.execute(
                        """
                        UPDATE publish_queue
                        SET next_attempt_at = ?, next_retry_at = ?, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (target_iso, target_iso, now_iso, next_row["job_id"]),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE publish_queue
                        SET next_attempt_at = ?, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (target_iso, now_iso, next_row["job_id"]),
                    )
                conn.execute(
                    "UPDATE publisher_state SET next_scheduled_at = ?, updated_at = ? WHERE id = 1",
                    (target_iso, now_iso),
                )
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (next_row["job_id"],),
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_item(updated) if updated is not None else None
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def schedule_next_pending(
        self,
        delay_seconds: int,
        now: datetime | None = None,
    ) -> PublishItem | None:
        """Set next_attempt_at on the next pending item for randomized drip cadence."""
        current_now = now if now is not None else _utc_now()
        current_now = _to_utc(current_now)
        clamped_delay = max(0, int(delay_seconds))
        return self.schedule_next_at(current_now + timedelta(seconds=clamped_delay), now=current_now)

    def schedule_daily_cap_wait(
        self,
        target_at: datetime,
        now: datetime | None = None,
    ) -> PublishItem | None:
        """Schedule the next wait slot for tomorrow's first optimal hour when daily cap is reached."""
        return self.schedule_next_at(
            target_at,
            now=now,
            preserve_when_empty=True,
            include_retries=True,
        )

    def list_publishing_items(self, limit: int = 100) -> list[PublishItem]:
        """List live items awaiting terminal async delivery confirmation from Zernio."""
        if limit <= 0:
            return []
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM publish_queue
                WHERE status = 'publishing'
                ORDER BY updated_at ASC, rowid ASC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [_row_to_item(row) for row in rows]

    def mark_publishing(
        self,
        job_id: str,
        *,
        external_post_id: str | None,
        platform_results: dict[str, dict[str, Any]],
        response_data: dict[str, Any] | None = None,
        now: datetime | None = None,
        error: str | None = None,
        increment_attempt: bool = True,
    ) -> PublishItem:
        """Persist non-terminal async Zernio 201 delivery state without deleting local media."""
        current_now = now if now is not None else _utc_now()
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        now_iso = _format_dt(current_now)
        response_json = json.dumps(response_data) if response_data is not None else None

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown publish job_id: {job_id}")

                new_attempts = int(row["attempts"]) + (1 if increment_attempt else 0)
                merged_pr = json.loads(row["platform_results_json"]) if row["platform_results_json"] else {}
                merged_pr.update(platform_results)
                conn.execute(
                    """
                    UPDATE publish_queue
                    SET status = 'publishing',
                        attempts = ?,
                        last_error = ?,
                        external_post_id = COALESCE(?, external_post_id),
                        dry_run = 0,
                        platform_results_json = ?,
                        response_json = COALESCE(?, response_json),
                        next_retry_at = NULL,
                        next_attempt_at = NULL,
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        new_attempts,
                        error,
                        external_post_id,
                        json.dumps(merged_pr),
                        response_json,
                        now_iso,
                        job_id,
                    ),
                )
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                conn.execute("COMMIT")
                assert updated is not None
                return _row_to_item(updated)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_succeeded(
        self,
        job_id: str,
        external_post_id: str | None,
        dry_run: bool,
        response_data: dict[str, Any] | None = None,
        platform_results: dict[str, dict[str, Any]] | None = None,
        now: datetime | None = None,
        increment_attempt: bool = True,
    ) -> PublishItem:
        """Mark a job as published or dry_run completed."""
        current_now = now if now is not None else _utc_now()
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        now_iso = _format_dt(current_now)
        final_status = "dry_run" if dry_run else "published"
        published_at = None if dry_run else now_iso
        response_json = json.dumps(response_data) if response_data is not None else None

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown publish job_id: {job_id}")

                new_attempts = int(row["attempts"]) + (1 if increment_attempt else 0)
                merged_pr = json.loads(row["platform_results_json"]) if row["platform_results_json"] else {}
                if platform_results is not None:
                    merged_pr.update(platform_results)
                conn.execute(
                    """
                    UPDATE publish_queue
                    SET status = ?,
                        attempts = ?,
                        last_error = NULL,
                        external_post_id = ?,
                        dry_run = ?,
                        platform_results_json = ?,
                        response_json = ?,
                        next_retry_at = NULL,
                        next_attempt_at = NULL,
                        published_at = COALESCE(?, published_at),
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        final_status,
                        new_attempts,
                        external_post_id,
                        1 if dry_run else 0,
                        json.dumps(merged_pr),
                        response_json,
                        published_at,
                        now_iso,
                        job_id,
                    ),
                )
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                conn.execute("COMMIT")
                assert updated is not None
                return _row_to_item(updated)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_partial(
        self,
        job_id: str,
        *,
        external_post_id: str | None,
        error: str,
        platform_results: dict[str, dict[str, Any]],
        dry_run: bool = False,
        retryable: bool = False,
        base_backoff_seconds: float = 5,
        response_data: dict[str, Any] | None = None,
        now: datetime | None = None,
        increment_attempt: bool = True,
    ) -> PublishItem:
        """Record partial multi-provider publish success alongside failed channel errors."""
        current_now = now if now is not None else _utc_now()
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        now_iso = _format_dt(current_now)
        response_json = json.dumps(response_data) if response_data is not None else None

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown publish job_id: {job_id}")

                new_attempts = int(row["attempts"]) + (1 if increment_attempt else 0)
                max_attempts = int(row["max_attempts"])
                if retryable and new_attempts < max_attempts:
                    delay_seconds = max(0.0, float(base_backoff_seconds)) * (2 ** max(0, new_attempts - 1))
                    next_retry_iso: str | None = _format_dt(current_now + timedelta(seconds=delay_seconds))
                else:
                    next_retry_iso = None

                merged_pr = json.loads(row["platform_results_json"]) if row["platform_results_json"] else {}
                merged_pr.update(platform_results)

                conn.execute(
                    """
                    UPDATE publish_queue
                    SET status = 'partial',
                        attempts = ?,
                        last_error = ?,
                        external_post_id = ?,
                        dry_run = ?,
                        platform_results_json = ?,
                        response_json = COALESCE(?, response_json),
                        next_retry_at = ?,
                        next_attempt_at = ?,
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        new_attempts,
                        str(error),
                        external_post_id,
                        1 if dry_run else 0,
                        json.dumps(merged_pr),
                        response_json,
                        next_retry_iso,
                        next_retry_iso,
                        now_iso,
                        job_id,
                    ),
                )
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                conn.execute("COMMIT")
                assert updated is not None
                return _row_to_item(updated)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_quota_paused(
        self,
        job_id: str,
        *,
        error: str,
        platform: str | None = None,
        pause_kind: str = "quota",
        platform_results: dict[str, dict[str, Any]] | None = None,
        external_post_id: str | None = None,
        dry_run: bool = False,
        response_data: dict[str, Any] | None = None,
        now: datetime | None = None,
        max_per_day: int = 14,
        adaptive_cap_enabled: bool = True,
        min_daily_cap: int = 3,
        local_tz: tzinfo | None = None,
        increment_attempt: bool = True,
    ) -> tuple[PublishItem, PublisherState]:
        """Park item safely as partial/retry, record pause_kind, and adapt daily cap on quota hits."""
        tz = _resolve_local_tz(local_tz)
        current_now = now if now is not None else _utc_now()
        current_now = _to_utc(current_now)
        now_iso = _format_dt(current_now)
        today_local_str = current_now.astimezone(tz).date().isoformat()
        response_json = json.dumps(response_data) if response_data is not None else None
        eff_pause_kind = "account_restricted" if pause_kind == "account_restricted" else "quota"

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown publish job_id: {job_id}")

                merged_pr = json.loads(row["platform_results_json"]) if row["platform_results_json"] else {}
                if platform_results is not None:
                    merged_pr.update(platform_results)

                any_published = any(
                    isinstance(v, dict) and v.get("status") in {"published", "publishing"}
                    for v in merged_pr.values()
                )
                parked_status = "partial" if any_published else "retry"
                new_attempts = int(row["attempts"]) + (1 if increment_attempt else 0)

                conn.execute(
                    """
                    UPDATE publish_queue
                    SET status = ?,
                        attempts = ?,
                        last_error = ?,
                        external_post_id = COALESCE(?, external_post_id),
                        dry_run = ?,
                        platform_results_json = ?,
                        response_json = COALESCE(?, response_json),
                        next_retry_at = ?,
                        next_attempt_at = ?,
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        parked_status,
                        new_attempts,
                        str(error),
                        external_post_id,
                        1 if dry_run else 0,
                        json.dumps(merged_pr),
                        response_json,
                        now_iso,
                        now_iso,
                        now_iso,
                        job_id,
                    ),
                )

                state_row = conn.execute("SELECT * FROM publisher_state WHERE id = 1").fetchone()
                state_keys = set(state_row.keys()) if state_row is not None else set()
                new_eff_cap = (
                    state_row["effective_daily_cap"]
                    if state_row is not None and "effective_daily_cap" in state_keys
                    else None
                )
                throttled_by = (
                    state_row["throttled_by_platform"]
                    if state_row is not None and "throttled_by_platform" in state_keys
                    else None
                )
                throttle_reason = (
                    state_row["throttle_reason"]
                    if state_row is not None and "throttle_reason" in state_keys
                    else None
                )

                configured_max = max(0, int(max_per_day))
                if adaptive_cap_enabled and eff_pause_kind == "quota" and configured_max > 0:
                    failing_plats = [
                        p.strip().lower() for p in str(platform or "").split(",") if p.strip()
                    ]
                    if failing_plats:
                        safe_count = min(
                            self._count_platform_published_today_conn(
                                conn, plat, now=current_now, local_tz=tz
                            )
                            for plat in failing_plats
                        )
                    else:
                        safe_count = self._count_published_today_conn(conn, now=current_now, local_tz=tz)
                    current_cap = (
                        min(configured_max, max(1, int(new_eff_cap)))
                        if new_eff_cap is not None
                        else configured_max
                    )
                    eff_floor = max(1, min(int(min_daily_cap), configured_max))
                    adapted = max(eff_floor, min(current_cap, safe_count))
                    if adapted < configured_max:
                        new_eff_cap = adapted
                        throttled_by = failing_plats[0] if failing_plats else (platform or "unknown")
                        throttle_reason = str(error)

                conn.execute(
                    """
                    UPDATE publisher_state
                    SET publish_paused = 1,
                        pause_reason = ?,
                        paused_platform = ?,
                        paused_at = COALESCE(paused_at, ?),
                        pause_kind = ?,
                        effective_daily_cap = ?,
                        throttled_by_platform = ?,
                        throttle_reason = ?,
                        clean_days_at_cap = 0,
                        last_cap_eval_date = ?,
                        last_error_date = ?,
                        updated_at = ?
                    WHERE id = 1
                    """,
                    (
                        str(error),
                        platform,
                        now_iso,
                        eff_pause_kind,
                        new_eff_cap,
                        throttled_by,
                        throttle_reason,
                        today_local_str,
                        today_local_str,
                        now_iso,
                    ),
                )
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                state = self._build_publisher_state(
                    conn, max_per_day=configured_max, now=current_now, local_tz=tz
                )
                conn.execute("COMMIT")
                assert updated is not None
                return _row_to_item(updated), state
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_failed_or_retry(
        self,
        job_id: str,
        error: str,
        retryable: bool = True,
        base_backoff_seconds: float = 5,
        now: datetime | None = None,
        platform_results: dict[str, dict[str, Any]] | None = None,
        response_data: dict[str, Any] | None = None,
        increment_attempt: bool = True,
    ) -> PublishItem:
        """Record a failure and either schedule an exponential-backoff retry or mark failed."""
        current_now = now if now is not None else _utc_now()
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        now_iso = _format_dt(current_now)
        response_json = json.dumps(response_data) if response_data is not None else None

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown publish job_id: {job_id}")

                new_attempts = int(row["attempts"]) + (1 if increment_attempt else 0)
                max_attempts = int(row["max_attempts"])

                if (not retryable) or (new_attempts >= max_attempts):
                    next_status = "failed"
                    next_retry_iso: str | None = None
                else:
                    next_status = "retry"
                    delay_seconds = max(0.0, float(base_backoff_seconds)) * (2 ** max(0, new_attempts - 1))
                    next_retry_iso = _format_dt(current_now + timedelta(seconds=delay_seconds))

                merged_pr = json.loads(row["platform_results_json"]) if row["platform_results_json"] else {}
                if platform_results is not None:
                    merged_pr.update(platform_results)

                conn.execute(
                    """
                    UPDATE publish_queue
                    SET status = ?,
                        attempts = ?,
                        last_error = ?,
                        platform_results_json = ?,
                        response_json = COALESCE(?, response_json),
                        next_retry_at = ?,
                        next_attempt_at = ?,
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        next_status,
                        new_attempts,
                        str(error),
                        json.dumps(merged_pr),
                        response_json,
                        next_retry_iso,
                        next_retry_iso,
                        now_iso,
                        job_id,
                    ),
                )
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                conn.execute("COMMIT")
                assert updated is not None
                return _row_to_item(updated)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def reset_for_retry(self, job_id: str) -> PublishItem | None:
        """Reset a failed, retry, or partial publish item back to pending state for immediate retry."""
        now_iso = _format_dt(_utc_now())
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None

                cur_status = str(row["status"])
                if cur_status == "processing":
                    raise PublishRetryConflictError(
                        f"Publish item '{job_id}' is currently processing and cannot be retried."
                    )
                if cur_status not in {"failed", "retry", "partial"}:
                    raise PublishRetryConflictError(
                        f"Publish item '{job_id}' has status '{cur_status}' and cannot be retried."
                    )

                existing_pr = json.loads(row["platform_results_json"]) if row["platform_results_json"] else {}
                preserved_pr = {
                    k: v
                    for k, v in existing_pr.items()
                    if isinstance(v, dict) and v.get("status") == "published"
                }
                preserved_post_id = row["external_post_id"] if preserved_pr else None

                cursor = conn.execute(
                    """
                    UPDATE publish_queue
                    SET status = 'pending',
                        attempts = 0,
                        last_error = NULL,
                        external_post_id = ?,
                        platform_results_json = ?,
                        response_json = NULL,
                        next_retry_at = NULL,
                        next_attempt_at = NULL,
                        updated_at = ?
                    WHERE job_id = ? AND status IN ('failed', 'retry', 'partial')
                    """,
                    (preserved_post_id, json.dumps(preserved_pr), now_iso, job_id),
                )
                if cursor.rowcount != 1:
                    raise PublishRetryConflictError(
                        f"Publish item '{job_id}' changed state before retry reset."
                    )
                conn.execute(
                    "UPDATE publisher_state SET next_scheduled_at = NULL, updated_at = ? WHERE id = 1",
                    (now_iso,),
                )
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_item(updated) if updated is not None else None
            except Exception:
                if getattr(conn, "in_transaction", True):
                    conn.execute("ROLLBACK")
                raise

    def mark_needs_review(
        self,
        job_id: str,
        *,
        safety_status: str,
        safety_flags: Sequence[str],
        now: datetime | None = None,
    ) -> PublishItem | None:
        """Move an unstarted pending item into 'needs_review' with recorded safety flags."""
        current_now = _utc_now() if now is None else _to_utc(now)
        now_iso = _format_dt(current_now)
        clean_safety_status = str(safety_status or "needs_review").strip().lower() or "needs_review"
        flags_json = json.dumps([str(f).strip() for f in safety_flags if str(f).strip()])

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(
                    """
                    UPDATE publish_queue
                    SET status = 'needs_review',
                        safety_status = ?,
                        safety_flags_json = ?,
                        next_retry_at = NULL,
                        next_attempt_at = NULL,
                        updated_at = ?
                    WHERE job_id = ? AND status = 'pending'
                    """,
                    (clean_safety_status, flags_json, now_iso, job_id),
                )
                if cursor.rowcount == 0:
                    conn.execute("COMMIT")
                    return None
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_item(updated) if updated is not None else None
            except Exception:
                if getattr(conn, "in_transaction", True):
                    conn.execute("ROLLBACK")
                raise

    def approve_item(self, job_id: str, *, now: datetime | None = None) -> PublishItem | None:
        """Approve a 'needs_review' clip, releasing it into 'pending' for scheduled publishing."""
        current_now = _utc_now() if now is None else _to_utc(now)
        now_iso = _format_dt(current_now)

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None

                cur_status = str(row["status"])
                if cur_status != "needs_review":
                    raise PublishRetryConflictError(
                        f"Publish item '{job_id}' has status '{cur_status}' and is not awaiting review."
                    )

                cursor = conn.execute(
                    """
                    UPDATE publish_queue
                    SET status = 'pending',
                        safety_status = 'approved',
                        next_retry_at = NULL,
                        next_attempt_at = NULL,
                        updated_at = ?
                    WHERE job_id = ? AND status = 'needs_review'
                    """,
                    (now_iso, job_id),
                )
                if cursor.rowcount != 1:
                    raise PublishRetryConflictError(
                        f"Publish item '{job_id}' changed state before approval."
                    )
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_item(updated) if updated is not None else None
            except Exception:
                if getattr(conn, "in_transaction", True):
                    conn.execute("ROLLBACK")
                raise

    def reject_item(
        self,
        job_id: str,
        *,
        reason: str | None = None,
        now: datetime | None = None,
    ) -> PublishItem | None:
        """Reject a 'needs_review' clip cleanly so it can never be auto-published."""
        current_now = _utc_now() if now is None else _to_utc(now)
        now_iso = _format_dt(current_now)
        clean_reason = str(reason).strip() if reason and str(reason).strip() else None

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None

                cur_status = str(row["status"])
                if cur_status != "needs_review":
                    raise PublishRetryConflictError(
                        f"Publish item '{job_id}' has status '{cur_status}' and cannot be rejected."
                    )

                cursor = conn.execute(
                    """
                    UPDATE publish_queue
                    SET status = 'rejected',
                        safety_status = 'blocked',
                        last_error = COALESCE(?, last_error),
                        next_retry_at = NULL,
                        next_attempt_at = NULL,
                        updated_at = ?
                    WHERE job_id = ? AND status = 'needs_review'
                    """,
                    (clean_reason, now_iso, job_id),
                )
                if cursor.rowcount != 1:
                    raise PublishRetryConflictError(
                        f"Publish item '{job_id}' changed state before rejection."
                    )
                updated = conn.execute(
                    "SELECT * FROM publish_queue WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_item(updated) if updated is not None else None
            except Exception:
                if getattr(conn, "in_transaction", True):
                    conn.execute("ROLLBACK")
                raise

    def enqueue_sources(
        self,
        urls: list[str],
        *,
        max_clips: int | None = None,
        dry_run: bool | None = None,
        prefer_qsv: bool | None = None,
        platforms: list[str] | None = None,
    ) -> list[SourceQueueItem]:
        """Append one or multiple source links to the sequential FIFO processing queue."""
        cleaned_urls = [str(u).strip() for u in urls if str(u).strip()]
        if not cleaned_urls:
            return []

        now_iso = _format_dt(_utc_now())
        platforms_json = json.dumps(list(platforms or []))
        created: list[SourceQueueItem] = []

        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                max_pos_row = conn.execute(
                    "SELECT COALESCE(MAX(position), 0) AS max_pos FROM source_queue"
                ).fetchone()
                next_pos = int(max_pos_row["max_pos"] if max_pos_row is not None else 0) + 1

                for offset, url in enumerate(cleaned_urls):
                    item_id = f"src_{uuid4().hex[:12]}"
                    pos = next_pos + offset
                    conn.execute(
                        """
                        INSERT INTO source_queue (
                            id, url, position, status, job_id, max_clips, dry_run, prefer_qsv,
                            platforms_json, error, created_at, updated_at
                        ) VALUES (?, ?, ?, 'queued', NULL, ?, ?, ?, ?, NULL, ?, ?)
                        """,
                        (
                            item_id,
                            url,
                            pos,
                            max_clips,
                            None if dry_run is None else (1 if dry_run else 0),
                            None if prefer_qsv is None else (1 if prefer_qsv else 0),
                            platforms_json,
                            now_iso,
                            now_iso,
                        ),
                    )
                    row = conn.execute("SELECT * FROM source_queue WHERE id = ?", (item_id,)).fetchone()
                    if row is not None:
                        created.append(_row_to_source_item(row))
                conn.execute("COMMIT")
                return created
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_sources(self, limit: int = 200) -> list[SourceQueueItem]:
        """List sequential source links ordered by queue position."""
        if limit <= 0:
            return []
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM source_queue ORDER BY position ASC, rowid ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [_row_to_source_item(row) for row in rows]

    def claim_next_source(self) -> SourceQueueItem | None:
        """Atomically claim the next queued source link only if none is currently processing."""
        now_iso = _format_dt(_utc_now())
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                active = conn.execute(
                    "SELECT 1 FROM source_queue WHERE status = 'processing' LIMIT 1"
                ).fetchone()
                if active is not None:
                    conn.execute("COMMIT")
                    return None

                next_row = conn.execute(
                    """
                    SELECT * FROM source_queue
                    WHERE status = 'queued'
                    ORDER BY position ASC, rowid ASC
                    LIMIT 1
                    """
                ).fetchone()
                if next_row is None:
                    conn.execute("COMMIT")
                    return None

                cursor = conn.execute(
                    """
                    UPDATE source_queue
                    SET status = 'processing', updated_at = ?
                    WHERE id = ? AND status = 'queued'
                    """,
                    (now_iso, next_row["id"]),
                )
                if cursor.rowcount != 1:
                    conn.execute("COMMIT")
                    return None
                updated = conn.execute(
                    "SELECT * FROM source_queue WHERE id = ?",
                    (next_row["id"],),
                ).fetchone()
                conn.execute("COMMIT")
                return _row_to_source_item(updated) if updated is not None else None
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def update_source_status(
        self,
        source_id: str,
        *,
        status: str,
        job_id: str | None = None,
        error: str | None = None,
    ) -> SourceQueueItem | None:
        """Update status, linked pipeline job_id, or error of a sequential link queue entry."""
        now_iso = _format_dt(_utc_now())
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE source_queue
                    SET status = ?,
                        job_id = COALESCE(?, job_id),
                        error = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (status, job_id, error, now_iso, source_id),
                )
                row = conn.execute("SELECT * FROM source_queue WHERE id = ?", (source_id,)).fetchone()
                conn.execute("COMMIT")
                return _row_to_source_item(row) if row is not None else None
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def reconcile_interrupted_publishes(self, now: datetime | None = None) -> int:
        """Move any publish_queue rows stranded in 'processing' back to 'partial' or 'retry' on startup."""
        current_now = now if now is not None else _utc_now()
        current_now = _to_utc(current_now)
        now_iso = _format_dt(current_now)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                rows = conn.execute(
                    "SELECT job_id, platform_results_json FROM publish_queue WHERE status = 'processing'"
                ).fetchall()
                count = 0
                for row in rows:
                    merged_pr = json.loads(row["platform_results_json"]) if row["platform_results_json"] else {}
                    any_published = any(
                        isinstance(v, dict) and v.get("status") == "published"
                        for v in merged_pr.values()
                    )
                    target_status = "partial" if any_published else "retry"
                    cursor = conn.execute(
                        """
                        UPDATE publish_queue
                        SET status = ?,
                            last_error = 'Interrupted by server restart',
                            next_retry_at = ?,
                            next_attempt_at = ?,
                            updated_at = ?
                        WHERE job_id = ? AND status = 'processing'
                        """,
                        (target_status, now_iso, now_iso, now_iso, row["job_id"]),
                    )
                    count += int(cursor.rowcount)
                conn.execute("COMMIT")
                return count
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def reconcile_interrupted_sources(self) -> int:
        """Re-queue any links left in processing state from an unclean shutdown."""
        now_iso = _format_dt(_utc_now())
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(
                    """
                    UPDATE source_queue
                    SET status = 'queued',
                        error = 'Re-queued after server restart',
                        updated_at = ?
                    WHERE status = 'processing'
                    """,
                    (now_iso,),
                )
                count = int(cursor.rowcount)
                conn.execute("COMMIT")
                return count
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def clear_finished_sources(self) -> int:
        """Delete completed and failed rows from source_queue while keeping active/queued items untouched."""
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(
                    "DELETE FROM source_queue WHERE status IN ('completed', 'failed')"
                )
                deleted = int(cursor.rowcount)
                conn.execute("COMMIT")
                return deleted
            except Exception:
                conn.execute("ROLLBACK")
                raise
