"""Core video/audio ingestion, transcription, viral selection, and section download pipeline."""

from app.pipeline.downloader import (
    ClipDownloadError,
    build_ffmpeg_section_command,
    build_ytdlp_section_command,
    download_clip_section,
)
from app.pipeline.ingest import (
    AudioIngestError,
    AudioIngestResult,
    build_ytdlp_audio_ingest_command,
    build_ytdlp_subtitle_command,
    canonical_source_key,
    extract_media_metadata,
    extract_youtube_video_id,
    ingest_audio,
    is_remote_url,
    is_youtube_url,
    probe_audio_duration,
    probe_media_info,
)
from app.pipeline.selector import (
    ClipSelectionError,
    compute_auto_max_clips,
    select_viral_clips,
    validate_and_normalize_candidates,
)
from app.pipeline.subtitles import (
    parse_json3_subtitles,
    parse_transcript_snippets,
    parse_vtt_subtitles,
    parse_youtube_subtitles,
)
from app.pipeline.transcribe import (
    AudioTranscriptionError,
    align_clip_with_groq,
    stitch_chunk_transcripts,
    transcribe_audio,
)

__all__ = [
    "AudioIngestError",
    "AudioIngestResult",
    "AudioTranscriptionError",
    "ClipDownloadError",
    "ClipSelectionError",
    "align_clip_with_groq",
    "build_ffmpeg_section_command",
    "build_ytdlp_audio_ingest_command",
    "build_ytdlp_section_command",
    "build_ytdlp_subtitle_command",
    "canonical_source_key",
    "compute_auto_max_clips",
    "download_clip_section",
    "extract_media_metadata",
    "extract_youtube_video_id",
    "ingest_audio",
    "is_remote_url",
    "is_youtube_url",
    "parse_json3_subtitles",
    "parse_transcript_snippets",
    "parse_vtt_subtitles",
    "parse_youtube_subtitles",
    "probe_audio_duration",
    "probe_media_info",
    "select_viral_clips",
    "stitch_chunk_transcripts",
    "transcribe_audio",
    "validate_and_normalize_candidates",
]
