"""Safely inspect and reclaim orphaned temp workdirs and unreferenced rendered clip files."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings  # noqa: E402

_FINISHED_JOB_STATUSES = {"completed", "failed"}
_TERMINAL_QUEUE_STATUSES = {"published", "dry_run"}


@dataclass
class CleanupPlan:
    """Computed reclamation candidates without mutating the filesystem."""

    temp_dirs: list[tuple[Path, int, str]] = field(default_factory=list)
    output_files: list[tuple[Path, int, str]] = field(default_factory=list)
    total_bytes: int = 0


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, filenames in os.walk(path):
        root_path = Path(root)
        for name in filenames:
            try:
                total += (root_path / name).stat().st_size
            except OSError:
                continue
    return total


def _format_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def _load_active_jobs(jobs_dir: Path) -> tuple[dict[str, str], set[str]]:
    job_statuses: dict[str, str] = {}
    active_output_names: set[str] = set()
    if not jobs_dir.is_dir():
        return job_statuses, active_output_names

    for json_path in sorted(jobs_dir.glob("*.json")):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        job_id = str(payload.get("job_id") or json_path.stem).strip()
        status = str(payload.get("status") or "").strip().lower()
        if job_id:
            job_statuses[job_id] = status
        if status not in _FINISHED_JOB_STATUSES:
            for clip in payload.get("clips") or []:
                if not isinstance(clip, dict):
                    continue
                for key in ("video_path", "subtitle_path"):
                    raw = str(clip.get(key) or "").strip()
                    if raw:
                        active_output_names.add(Path(raw).name)
                clip_id = str(clip.get("clip_id") or "").strip()
                if clip_id:
                    active_output_names.add(f"{clip_id}.mp4")
                    active_output_names.add(f"{clip_id}.ass")
    return job_statuses, active_output_names


def _load_unfinished_queue_refs(
    db_path: Path,
) -> tuple[set[str], set[Path], set[str], set[str]]:
    unfinished_job_ids: set[str] = set()
    unfinished_paths: set[Path] = set()
    unfinished_names: set[str] = set()
    unfinished_stems: set[str] = set()

    if not db_path.is_file():
        return unfinished_job_ids, unfinished_paths, unfinished_names, unfinished_stems

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'publish_queue'"
        ).fetchone()
        if not table_exists:
            return unfinished_job_ids, unfinished_paths, unfinished_names, unfinished_stems

        rows = conn.execute(
            """
            SELECT clip_id, video_path, status, pipeline_job_id
            FROM publish_queue
            WHERE status NOT IN ('published', 'dry_run')
            """
        ).fetchall()
        for row in rows:
            status = str(row["status"] or "").strip().lower()
            if status in _TERMINAL_QUEUE_STATUSES:
                continue
            p_job_id = str(row["pipeline_job_id"] or "").strip()
            if p_job_id:
                unfinished_job_ids.add(p_job_id)
            clip_id = str(row["clip_id"] or "").strip()
            if clip_id:
                unfinished_stems.add(clip_id)
            raw_video = str(row["video_path"] or "").strip()
            if raw_video:
                vp = Path(raw_video)
                unfinished_paths.add(vp.resolve())
                unfinished_names.add(vp.name)
                unfinished_stems.add(vp.stem)
    finally:
        conn.close()
    return unfinished_job_ids, unfinished_paths, unfinished_names, unfinished_stems


def build_cleanup_plan(
    *,
    temp_dir: Path,
    output_dir: Path,
    data_dir: Path,
    db_path: Path,
) -> CleanupPlan:
    """Identify stale temp job folders and unreferenced output MP4/ASS assets safely."""
    plan = CleanupPlan()
    job_statuses, active_output_names = _load_active_jobs(data_dir / "jobs")
    (
        unfinished_job_ids,
        unfinished_paths,
        unfinished_names,
        unfinished_stems,
    ) = _load_unfinished_queue_refs(db_path)

    if temp_dir.is_dir():
        for entry in sorted(temp_dir.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name == "uploads" or entry.name.startswith("."):
                continue
            job_id = entry.name
            if job_id in unfinished_job_ids:
                continue
            job_status = job_statuses.get(job_id)
            if job_status is not None and job_status not in _FINISHED_JOB_STATUSES:
                continue
            reason = (
                f"job {job_status} with 0 unfinished publish_queue rows"
                if job_status is not None
                else "orphaned temp workdir with no job record or unfinished publish_queue rows"
            )
            size_bytes = _dir_size_bytes(entry)
            plan.temp_dirs.append((entry, size_bytes, reason))
            plan.total_bytes += size_bytes

    if output_dir.is_dir():
        candidates: Iterable[Path] = sorted(output_dir.iterdir())
        for entry in candidates:
            if not entry.is_file():
                continue
            suffix = entry.suffix.lower()
            if suffix not in {".mp4", ".ass"}:
                continue
            resolved = entry.resolve()
            if (
                resolved in unfinished_paths
                or entry.name in unfinished_names
                or entry.name in active_output_names
                or entry.stem in unfinished_stems
            ):
                continue
            try:
                size_bytes = entry.stat().st_size
            except OSError:
                size_bytes = 0
            reason = "no active/pending publish_queue row or running pipeline job references this asset"
            plan.output_files.append((entry, size_bytes, reason))
            plan.total_bytes += size_bytes

    return plan


def execute_cleanup_plan(plan: CleanupPlan, *, apply: bool) -> int:
    """Print cleanup plan and optionally delete targets when *apply* is True."""
    deleted_bytes = 0
    mode_label = "APPLY" if apply else "DRY-RUN"
    print(f"[{mode_label}] Temp directories eligible: {len(plan.temp_dirs)}")
    for path, size_bytes, reason in plan.temp_dirs:
        print(f"  - DIR  {path} ({_format_bytes(size_bytes)}): {reason}")
        if apply:
            shutil.rmtree(path, ignore_errors=False)
            deleted_bytes += size_bytes

    print(f"[{mode_label}] Output assets eligible: {len(plan.output_files)}")
    for path, size_bytes, reason in plan.output_files:
        print(f"  - FILE {path} ({_format_bytes(size_bytes)}): {reason}")
        if apply:
            path.unlink(missing_ok=True)
            deleted_bytes += size_bytes

    total_label = _format_bytes(deleted_bytes if apply else plan.total_bytes)
    action_word = "Reclaimed" if apply else "Reclaimable (dry-run)"
    print(f"[{mode_label}] {action_word}: {total_label}")
    return deleted_bytes if apply else plan.total_bytes


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run safe orphan disk inspection or cleanup."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Safely inspect or delete stale temp/<job_id>/ workdirs and unreferenced output/*.mp4|*.ass files."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview eligible directories and files without deleting anything (default).",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        help="Delete eligible orphaned directories and files.",
    )
    parser.add_argument("--temp-dir", type=Path, default=settings.TEMP_DIR)
    parser.add_argument("--output-dir", type=Path, default=settings.OUTPUT_DIR)
    parser.add_argument("--data-dir", type=Path, default=settings.DATA_DIR)
    parser.add_argument("--db-path", type=Path, default=settings.SQLITE_DB_PATH)
    args = parser.parse_args(argv)

    plan = build_cleanup_plan(
        temp_dir=args.temp_dir,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        db_path=args.db_path,
    )
    execute_cleanup_plan(plan, apply=bool(args.apply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
