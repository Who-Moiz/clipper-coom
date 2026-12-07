"""FFmpeg 9:16 vertical clip rendering, QSV hardware probing/fallback, and preview extraction."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.models import FramingBox, FramingDecision, RenderResult
from app.publisher.zernio import sanitize_publish_text
from app.render.captions import escape_ffmpeg_filter_path, format_ffmpeg_ass_filter, make_windows_safe_name

logger = logging.getLogger(__name__)

_QSV_PROBE_CACHE: dict[tuple[str, int], bool] = {}
_FILTER_SCRIPT_FLAG_CACHE: dict[tuple[str, int], str | None] = {}
_MAX_DIRECT_ASS_PATH_CHARS = 180
_MAX_INLINE_FILTER_CHARS = 8000
_DEFAULT_WATERMARK_TEXT = "@ClipperCoom"
_FONT_CANDIDATE_PATHS = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)


def _resolve_drawtext_fontfile() -> Path | None:
    for raw_path in _FONT_CANDIDATE_PATHS:
        candidate = Path(raw_path)
        if candidate.is_file():
            return candidate
    if os.name == "nt":
        win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        if win_fonts.is_dir():
            for name in ("segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "arial.ttf", "tahoma.ttf"):
                candidate = win_fonts / name
                if candidate.is_file():
                    return candidate
    return None


def _clean_overlay_label(raw_text: str | None, *, max_chars: int, fallback: str) -> str:
    sanitized = sanitize_publish_text(str(raw_text or "").strip())
    ascii_safe = "".join(ch if ord(ch) <= 0xFFFF else " " for ch in sanitized)
    collapsed = re.sub(r"\s+", " ", ascii_safe).strip()
    if not collapsed:
        return fallback
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = max(4, max_chars - 3)
    trimmed = collapsed[:cutoff].rstrip()
    if " " in trimmed:
        trimmed = trimmed.rsplit(" ", 1)[0].rstrip()
    return f"{trimmed or collapsed[:cutoff]}..."


def _escape_drawtext_text(value: str) -> str:
    safe = value.replace("'", "\u2019")
    safe = safe.replace("\\", r"\\")
    safe = safe.replace(":", r"\:")
    safe = safe.replace("%", r"\%")
    safe = safe.replace(",", r"\,")
    return safe


def _build_transformative_post_filters(
    *,
    target_w: int,
    target_h: int,
    hook_title: str | None,
    watermark_text: str,
) -> tuple[list[str], list[str]]:
    """Build subtle 1.03x zoom/crop + Studio Dark hook card & watermark filters."""
    zoom_w = max(target_w, ((int(round(target_w * 1.03))) // 2) * 2)
    zoom_h = max(target_h, ((int(round(target_h * 1.03))) // 2) * 2)
    crop_x = max(0, (zoom_w - target_w) // 2)
    crop_y = max(0, (zoom_h - target_h) // 2)
    pre_ass_filters = [
        f"scale={zoom_w}:{zoom_h}:flags=lanczos",
        f"crop={target_w}:{target_h}:{crop_x}:{crop_y}",
        "setsar=1",
    ]

    banner_label = _escape_drawtext_text(
        _clean_overlay_label(hook_title, max_chars=42, fallback="VIRAL HIGHLIGHT")
    )
    wm_label = _escape_drawtext_text(
        _clean_overlay_label(watermark_text, max_chars=28, fallback=_DEFAULT_WATERMARK_TEXT)
    )

    box_w = max(160, int(round(target_w * 0.86)))
    box_h = max(44, int(round(target_h * 0.044)))
    box_x = max(0, (target_w - box_w) // 2)
    box_y = max(14, int(round(target_h * 0.024)))
    title_fs = max(18, int(round(target_w * 0.031)))
    wm_fs = max(14, int(round(target_w * 0.022)))
    wm_pad = max(16, int(round(target_w * 0.028)))

    overlay_filters = [
        f"drawbox=x={box_x}:y={box_y}:w={box_w}:h={box_h}:color=0x09090b@0.84:t=fill",
        f"drawbox=x={box_x}:y={box_y}:w={box_w}:h={box_h}:color=0x3f3f46@0.90:t=2",
    ]

    font_path = _resolve_drawtext_fontfile()
    if font_path is not None:
        font_esc = escape_ffmpeg_filter_path(font_path).replace("'", r"'\\\''")
        font_opt = f"fontfile='{font_esc}':"
        overlay_filters.append(
            f"drawtext={font_opt}text='{banner_label}':expansion=none:"
            f"x=(w-text_w)/2:y={box_y}+({box_h}-text_h)/2:"
            f"fontsize={title_fs}:fontcolor=0xfafafa"
        )
        overlay_filters.append(
            f"drawtext={font_opt}text='{wm_label}':expansion=none:"
            f"x=w-text_w-{wm_pad}:y=h-text_h-{wm_pad}:"
            f"fontsize={wm_fs}:fontcolor=0xf4f4f5@0.70:"
            f"box=1:boxcolor=0x09090b@0.48:boxborderw=8"
        )

    return pre_ass_filters, overlay_filters


def _run_subprocess_safe(
    cmd: list[str],
    *,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    """Run FFmpeg/FFprobe safely, catching OSError (including WinError 206) and timeouts."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        cmd_len = sum(len(part) + 1 for part in cmd)
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr=f"Subprocess timed out after {timeout}s (cmd_len={cmd_len}): {exc}",
        )
    except OSError as exc:
        cmd_len = sum(len(part) + 1 for part in cmd)
        winerr = getattr(exc, "winerror", None)
        extra = f" [winerror={winerr}, cmd_len={cmd_len}]" if winerr else f" [cmd_len={cmd_len}]"
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"{exc}{extra}")


def _stage_short_ass_copy(ass_path: Path, stage_dir: Path) -> Path:
    """Stage a concise temporary copy of ASS subtitles if the resolved path is long on Windows."""
    resolved = ass_path.resolve()
    if len(str(resolved)) <= _MAX_DIRECT_ASS_PATH_CHARS:
        return ass_path
    stage_dir.mkdir(parents=True, exist_ok=True)
    short_copy = stage_dir / f"sub_{uuid4().hex[:8]}.ass"
    shutil.copy2(resolved, short_copy)
    return short_copy


def _probe_filter_script_flag(ffmpeg_bin: str) -> str | None:
    """Detect whether FFmpeg supports `-/filter_complex` (FFmpeg 7+) or `-filter_complex_script`."""
    cache_key = (ffmpeg_bin, id(subprocess.run))
    if cache_key in _FILTER_SCRIPT_FLAG_CACHE:
        return _FILTER_SCRIPT_FLAG_CACHE[cache_key]

    detected: str | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="cc_probe_") as tmp_dir:
            probe_script = Path(tmp_dir) / "probe.ffscript"
            probe_script.write_text("[0:v]null[vout]", encoding="utf-8")
            for flag in ("-/filter_complex", "-filter_complex_script"):
                proc = _run_subprocess_safe(
                    [
                        ffmpeg_bin,
                        "-hide_banner",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=black:s=16x16:d=0.05",
                        flag,
                        str(probe_script),
                        "-map",
                        "[vout]",
                        "-f",
                        "null",
                        "-",
                    ],
                    timeout=10,
                )
                if proc.returncode == 0:
                    detected = flag
                    break
    except OSError as exc:
        logger.debug("Filter script probe failed (%s): %s", ffmpeg_bin, exc)
        detected = None

    _FILTER_SCRIPT_FLAG_CACHE[cache_key] = detected
    logger.debug("FFmpeg filter script flag (%s): %s", ffmpeg_bin, detected)
    return detected


def _derive_ffprobe_bin(ffmpeg_bin: str) -> str:
    """Resolve matching `ffprobe` binary name/path from `ffmpeg_bin`."""
    if ffmpeg_bin == "ffmpeg":
        return "ffprobe"
    path = Path(ffmpeg_bin)
    name = path.name
    if "ffmpeg" in name.lower():
        replaced = name.lower().replace("ffmpeg", "ffprobe")
        return str(path.with_name(replaced))
    return "ffprobe"


def probe_media_info(video_path: Path | str, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    """Inspect video/audio streams and durations using `ffprobe`."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {path}")

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=index,codec_type,codec_name,width,height,start_time,duration,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    proc = _run_subprocess_safe(cmd, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video_stream is None:
        raise RuntimeError(f"No video stream found in {path}")

    fmt_duration = float(fmt.get("duration") or 0.0)
    video_duration = float(video_stream.get("duration") or fmt_duration or 0.0)
    audio_duration = float(audio_stream.get("duration") or fmt_duration or 0.0) if audio_stream else 0.0

    return {
        "width": int(video_stream.get("width") or 0),
        "height": int(video_stream.get("height") or 0),
        "video_codec": video_stream.get("codec_name") or "",
        "audio_codec": (audio_stream.get("codec_name") or "") if audio_stream else None,
        "has_audio": audio_stream is not None,
        "video_duration": video_duration,
        "audio_duration": audio_duration,
        "video_start_time": float(video_stream.get("start_time") or 0.0),
        "audio_start_time": float(audio_stream.get("start_time") or 0.0) if audio_stream else 0.0,
        "duration": fmt_duration or video_duration,
    }


def probe_qsv_support(ffmpeg_bin: str = "ffmpeg") -> bool:
    """Verify `h264_qsv` appears in encoders AND successfully initializes a test encode."""
    cache_key = (ffmpeg_bin, id(subprocess.run))
    if cache_key in _QSV_PROBE_CACHE:
        return _QSV_PROBE_CACHE[cache_key]

    supported = False
    try:
        enc_proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        has_qsv_encoder = enc_proc.returncode == 0 and any(
            "h264_qsv" in line for line in (enc_proc.stdout or "").splitlines()
        )
        if has_qsv_encoder:
            test_proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=320x240:d=0.1",
                    "-frames:v",
                    "1",
                    "-pix_fmt",
                    "nv12",
                    "-c:v",
                    "h264_qsv",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            supported = test_proc.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        logger.info("QSV probe failed (%s); falling back to software encoding.", exc)
        supported = False

    _QSV_PROBE_CACHE[cache_key] = supported
    logger.info("Intel QSV h264_qsv support (%s): %s", ffmpeg_bin, supported)
    return supported


def _clamp_even_box(box: FramingBox, in_w: int, in_h: int) -> FramingBox:
    max_w = max(2, (in_w // 2) * 2)
    max_h = max(2, (in_h // 2) * 2)
    w = max(2, min(max_w, (box.width // 2) * 2))
    h = max(2, min(max_h, (box.height // 2) * 2))
    x = max(0, min(max_w - w, (box.x // 2) * 2))
    y = max(0, min(max_h - h, (box.y // 2) * 2))
    return FramingBox(x=x, y=y, width=w, height=h)


def _split_screen_segment_filter(
    in_label: str,
    out_label: str,
    idx: int,
    face_box: FramingBox,
    in_w: int,
    in_h: int,
    target_w: int,
    target_h: int,
) -> str:
    top_h = max(2, (int(round(target_h * 680.0 / 1920.0)) // 2) * 2)
    bot_h = max(2, target_h - top_h)
    box = _clamp_even_box(face_box, in_w, in_h)

    vtop = f"vtop_{idx}"
    vbot = f"vbot_{idx}"
    top = f"top_{idx}"
    bot = f"bot_{idx}"

    return (
        f"{in_label}split=2[{vtop}][{vbot}];"
        f"[{vtop}]crop={box.width}:{box.height}:{box.x}:{box.y},"
        f"scale={target_w}:{top_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={target_w}:{top_h},setsar=1[{top}];"
        f"[{vbot}]scale={target_w}:{bot_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={target_w}:{bot_h},setsar=1[{bot}];"
        f"[{top}][{bot}]vstack=inputs=2,setsar=1{out_label}"
    )


def _full_screen_segment_filter(
    in_label: str,
    out_label: str,
    face_box: FramingBox | None,
    in_w: int,
    in_h: int,
    target_w: int,
    target_h: int,
) -> str:
    target_ar = target_w / float(target_h)
    src_ar = in_w / float(in_h)

    if src_ar > target_ar:
        crop_h = max(2, (in_h // 2) * 2)
        crop_w = max(2, min((in_w // 2) * 2, int(round((crop_h * target_ar) / 2.0)) * 2))
        center_x = (face_box.x + face_box.width / 2.0) if face_box is not None else (in_w / 2.0)
        crop_x = max(0, min((in_w // 2) * 2 - crop_w, int(round((center_x - crop_w / 2.0) / 2.0)) * 2))
        crop_y = max(0, ((in_h - crop_h) // 4) * 2)
    else:
        crop_w = max(2, (in_w // 2) * 2)
        crop_h = max(2, min((in_h // 2) * 2, int(round((crop_w / target_ar) / 2.0)) * 2))
        center_y = (face_box.y + face_box.height / 2.0) if face_box is not None else (in_h / 2.0)
        crop_x = max(0, ((in_w - crop_w) // 4) * 2)
        crop_y = max(0, min((in_h // 2) * 2 - crop_h, int(round((center_y - crop_h / 2.0) / 2.0)) * 2))

    return (
        f"{in_label}crop={crop_w}:{crop_h}:{crop_x}:{crop_y},"
        f"scale={target_w}:{target_h}:flags=lanczos,setsar=1{out_label}"
    )


def _coalesce_decisions(
    framing_decisions: list[FramingDecision],
    duration: float,
) -> list[FramingDecision]:
    if not framing_decisions:
        return [
            FramingDecision(
                start=0.0,
                end=max(duration, 0.1),
                mode="full_screen",
                face_box=None,
                confidence=0.0,
            )
        ]

    merged: list[FramingDecision] = []
    for dec in framing_decisions:
        mode = dec.mode
        face_box = dec.face_box
        if mode == "split_screen" and face_box is None:
            mode = "full_screen"

        if merged:
            prev = merged[-1]
            same_mode = prev.mode == mode
            similar_box = (
                (prev.face_box is None and face_box is None)
                or (
                    prev.face_box is not None
                    and face_box is not None
                    and abs(prev.face_box.x - face_box.x) <= 32
                    and abs(prev.face_box.y - face_box.y) <= 32
                    and abs(prev.face_box.width - face_box.width) <= 32
                    and abs(prev.face_box.height - face_box.height) <= 32
                )
            )
            if same_mode and similar_box:
                merged[-1] = FramingDecision(
                    start=prev.start,
                    end=max(prev.end, dec.end),
                    mode=prev.mode,
                    face_box=prev.face_box,
                    confidence=max(prev.confidence, dec.confidence),
                )
                continue

        merged.append(
            FramingDecision(
                start=dec.start,
                end=dec.end,
                mode=mode,
                face_box=face_box,
                confidence=dec.confidence,
            )
        )

    return merged


def _build_filter_complex(
    decisions: list[FramingDecision],
    in_w: int,
    in_h: int,
    target_w: int,
    target_h: int,
    ass_path: Path | None,
    has_audio: bool,
    total_duration: float,
    *,
    transformative_branding: bool = True,
    hook_title: str | None = None,
    watermark_text: str = _DEFAULT_WATERMARK_TEXT,
) -> str:
    parts: list[str] = []

    if len(decisions) == 1:
        dec = decisions[0]
        if dec.mode == "split_screen" and dec.face_box is not None:
            parts.append(
                _split_screen_segment_filter(
                    "[0:v]", "[vframed]", 0, dec.face_box, in_w, in_h, target_w, target_h
                )
            )
        else:
            parts.append(
                _full_screen_segment_filter(
                    "[0:v]", "[vframed]", dec.face_box, in_w, in_h, target_w, target_h
                )
            )
    else:
        n = len(decisions)
        split_labels = "".join(f"[vseg_raw_{i}]" for i in range(n))
        parts.append(f"[0:v]split={n}{split_labels}")
        seg_out_labels: list[str] = []

        for i, dec in enumerate(decisions):
            seg_start = 0.0 if i == 0 else max(0.0, dec.start)
            seg_end = total_duration if i + 1 == n else max(seg_start + 0.04, dec.end)
            trimmed_label = f"[vseg_trim_{i}]"
            framed_label = f"[vseg_out_{i}]"
            parts.append(
                f"[vseg_raw_{i}]trim=start={seg_start:.3f}:end={seg_end:.3f},setpts=PTS-STARTPTS{trimmed_label}"
            )
            if dec.mode == "split_screen" and dec.face_box is not None:
                parts.append(
                    _split_screen_segment_filter(
                        trimmed_label, framed_label, i, dec.face_box, in_w, in_h, target_w, target_h
                    )
                )
            else:
                parts.append(
                    _full_screen_segment_filter(
                        trimmed_label, framed_label, dec.face_box, in_w, in_h, target_w, target_h
                    )
                )
            seg_out_labels.append(framed_label)

        parts.append(f"{''.join(seg_out_labels)}concat=n={n}:v=1:a=0[vframed]")

    post_filters: list[str] = ["setpts=PTS-STARTPTS", "fps=30"]
    branding_overlays: list[str] = []
    if transformative_branding:
        zoom_filters, branding_overlays = _build_transformative_post_filters(
            target_w=target_w,
            target_h=target_h,
            hook_title=hook_title,
            watermark_text=watermark_text,
        )
        post_filters.extend(zoom_filters)
    if ass_path is not None:
        post_filters.append(format_ffmpeg_ass_filter(ass_path))
    post_filters.extend(branding_overlays)
    post_filters.append("format=yuv420p")
    parts.append(f"[vframed]{','.join(post_filters)}[vout]")

    if has_audio:
        parts.append("[0:a]aresample=async=1:first_pts=0,asetpts=PTS-STARTPTS,apad[aout]")
    else:
        parts.append("[1:a]aresample=async=1:first_pts=0,asetpts=PTS-STARTPTS[aout]")

    return ";".join(parts)


def render_vertical_clip(
    input_path: Path | str,
    output_path: Path | str,
    framing_decisions: list[FramingDecision],
    ass_path: Path | str | None = None,
    prefer_qsv: bool = True,
    ffmpeg_bin: str = "ffmpeg",
    *,
    clip_id: str | None = None,
    target_width: int = 1080,
    target_height: int = 1920,
    preview_dir: Path | str | None = None,
    extract_previews: bool = True,
    transformative_branding: bool = True,
    hook_title: str | None = None,
    watermark_text: str = _DEFAULT_WATERMARK_TEXT,
) -> RenderResult:
    """Render a 1080x1920 vertical MP4 with split/full framing, ASS burn-in, and CFR A/V sync."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input video not found: {in_path}")

    resolved_ass: Path | None = None
    if ass_path is not None:
        resolved_ass = Path(ass_path)
        if not resolved_ass.is_file():
            raise FileNotFoundError(f"ASS subtitle file not found: {resolved_ass}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffprobe_bin = _derive_ffprobe_bin(ffmpeg_bin)
    info = probe_media_info(in_path, ffprobe_bin=ffprobe_bin)
    in_w = info["width"]
    in_h = info["height"]
    total_duration = float(info["duration"] or info["video_duration"] or 0.0)
    has_audio = bool(info["has_audio"])

    decisions = _coalesce_decisions(framing_decisions, total_duration)
    split_dur = sum(max(0.0, d.end - d.start) for d in decisions if d.mode == "split_screen")
    full_dur = sum(max(0.0, d.end - d.start) for d in decisions if d.mode == "full_screen")
    dominant_mode = "split_screen" if split_dur >= full_dur and split_dur > 0 else "full_screen"

    encoder_candidates: list[tuple[str, list[str]]] = []
    if prefer_qsv and probe_qsv_support(ffmpeg_bin):
        encoder_candidates.append(
            ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "22"])
        )
    encoder_candidates.append(
        ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21"])
    )

    encoder_used = ""
    last_error = ""
    with tempfile.TemporaryDirectory(prefix="cc_ff_") as ff_tmp_dir:
        tmp_stage = Path(ff_tmp_dir)
        eff_ass_path: Path | None = None
        if resolved_ass is not None:
            eff_ass_path = _stage_short_ass_copy(resolved_ass, tmp_stage)

        filter_complex = _build_filter_complex(
            decisions=decisions,
            in_w=in_w,
            in_h=in_h,
            target_w=target_width,
            target_h=target_height,
            ass_path=eff_ass_path,
            has_audio=has_audio,
            total_duration=total_duration,
            transformative_branding=transformative_branding,
            hook_title=hook_title,
            watermark_text=watermark_text,
        )
        # Use FFmpeg's script-file option (`-/filter_complex` on FFmpeg 7+ or legacy
        # `-filter_complex_script`) so large filtergraphs never exceed Windows' 32k CLI limit.
        script_flag = _probe_filter_script_flag(ffmpeg_bin)
        filter_args: list[str]
        if script_flag is not None:
            filter_script_path = tmp_stage / f"fg_{uuid4().hex[:8]}.ffscript"
            filter_script_path.write_text(filter_complex, encoding="utf-8")
            filter_args = [script_flag, str(filter_script_path)]
        else:
            if len(filter_complex) > _MAX_INLINE_FILTER_CHARS:
                logger.warning(
                    "FFmpeg (%s) supports neither -/filter_complex nor -filter_complex_script; "
                    "falling back to inline filtergraph (%d chars).",
                    ffmpeg_bin,
                    len(filter_complex),
                )
            filter_args = ["-filter_complex", filter_complex]

        for enc_name, enc_flags in encoder_candidates:
            part_path = out_path.with_name(
                f".{out_path.stem}.{uuid4().hex[:8]}.part{out_path.suffix or '.mp4'}"
            )
            cmd = [ffmpeg_bin, "-y", "-hide_banner", "-i", str(in_path)]
            if not has_audio:
                cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
            cmd.extend(
                [
                    *filter_args,
                    "-map",
                    "[vout]",
                    "-map",
                    "[aout]",
                    *enc_flags,
                    "-fps_mode",
                    "cfr",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "192k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(part_path),
                ]
            )

            try:
                proc = _run_subprocess_safe(cmd, timeout=300)
                if proc.returncode == 0 and part_path.is_file() and part_path.stat().st_size > 0:
                    part_path.replace(out_path)
                    encoder_used = enc_name
                    break

                last_error = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
                logger.warning("Render attempt with %s failed; %s", enc_name, last_error[-400:])
            finally:
                if encoder_used != enc_name:
                    part_path.unlink(missing_ok=True)

    if not encoder_used:
        raise RuntimeError(f"FFmpeg render failed for {in_path}: {last_error[-800:]}")

    out_info = probe_media_info(out_path, ffprobe_bin=ffprobe_bin)
    resolved_clip_id = make_windows_safe_name(clip_id or out_path.stem, max_len=48)

    preview_paths: list[Path] = []
    if extract_previews:
        target_preview_dir = (
            Path(preview_dir)
            if preview_dir is not None
            else out_path.parent / "previews" / resolved_clip_id
        )
        preview_paths = extract_preview_frames(
            out_path,
            target_preview_dir,
            count=3,
            ffmpeg_bin=ffmpeg_bin,
        )

    return RenderResult(
        clip_id=clip_id or out_path.stem,
        output_path=str(out_path),
        ass_path=str(resolved_ass) if resolved_ass is not None else None,
        width=int(out_info["width"] or target_width),
        height=int(out_info["height"] or target_height),
        duration=round(float(out_info["duration"] or out_info["video_duration"] or 0.0), 3),
        encoder_used=encoder_used,
        framing_mode=dominant_mode,
        preview_frames=[str(p) for p in preview_paths],
    )


def extract_preview_frames(
    video_path: Path | str,
    out_dir: Path | str,
    count: int = 3,
    ffmpeg_bin: str = "ffmpeg",
) -> list[Path]:
    """Extract evenly spaced PNG preview frames from a video clip."""
    in_path = Path(video_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Video file not found for preview extraction: {in_path}")
    if count <= 0:
        return []

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    info = probe_media_info(in_path, ffprobe_bin=_derive_ffprobe_bin(ffmpeg_bin))
    duration = max(0.0, float(info["duration"] or info["video_duration"] or 0.0))

    if count == 1:
        timestamps = [duration * 0.5]
    else:
        low = duration * 0.15
        high = max(low, duration * 0.85)
        step = (high - low) / float(count - 1)
        timestamps = [low + i * step for i in range(count)]

    preview_stem = make_windows_safe_name(in_path.stem, max_len=36)
    extracted: list[Path] = []
    for idx, ts in enumerate(timestamps, start=1):
        frame_path = target_dir / f"{preview_stem}_preview_{idx}.png"
        for seek_ts in (ts, 0.0):
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-ss",
                f"{max(0.0, seek_ts):.3f}",
                "-i",
                str(in_path),
                "-frames:v",
                "1",
                str(frame_path),
            ]
            proc = _run_subprocess_safe(cmd, timeout=30)
            if proc.returncode == 0 and frame_path.is_file() and frame_path.stat().st_size > 0:
                extracted.append(frame_path)
                break

    return extracted
