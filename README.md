# Clipper Coom

**Autonomous long-form VOD to 9:16 viral shorts studio with dual-Zernio 4-platform drip publishing & unified analytics.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-Intel%20QSV%20h264__qsv-007808?logo=ffmpeg&logoColor=white)
![AI](https://img.shields.io/badge/AI-Gemini%20%2B%20Groq%20Whisper%20%26%20LLM-7C3AED)
![Publishing](https://img.shields.io/badge/Publish-Dual%20Zernio%204--Platform-2563EB)
![PWA](https://img.shields.io/badge/Mobile-PWA%20%2B%20Tailscale-0EA5E9)

---

## Overview & Key Features

**Clipper Coom** turns multi-hour gaming livestreams and local VODs (up to 6–24 hours) into ready-to-post 1080×1920 vertical shorts, automatically manages drip publishing across all 4 major short-form platforms, and lets you monitor everything from desktop or phone.

- **Two-Pass Hybrid Transcription (`6–24h` VODs):** Fetches YouTube subtitles first (`yt-dlp` JSON3/VTT with `youtube-transcript-api` backup) to skip full-VOD audio extraction, then runs per-clip Groq Whisper word-level alignment strictly on winning 35–120s segments.
- **Resilient Viral Moment AI Detection:** Analyzes overlapping transcript windows via Google Gemini with 4-step exponential backoff + jitter (`2s, 5s, 12s, 25s`), inter-window pacing (`1.5s`), multi-model fallback (`gemini-2.5-flash-lite`, `gemini-2.0-flash`), and automatic Groq LLM rescue (`llama-3.3-70b-versatile`) when Gemini is overloaded so no stream window is dropped.
- **Facecam + Gameplay 9:16 Split-Screen Rendering:** Detects face/webcam regions via MediaPipe / OpenCV, burns stylized word-by-word ASS captions, and renders hardware-accelerated H.264/AAC MP4s using Intel Quick Sync (`h264_qsv` with automatic `libx264` fallback).
- **Dual-Zernio 4-Platform Drip Publishing:** Routes **YouTube** & **Facebook** through `ZERNIO_API_KEY_2` and **TikTok** & **Instagram** through `ZERNIO_API_KEY`, publishing strictly **1 clip per cycle** across randomized **90–140 minute** gaps with a configurable daily cap (default `14` clips/day) and cross-platform peak-hour learning.
- **Daily Quota Auto-Pause & Persistent Resume:** Detects HTTP `429` or platform daily quota/rate-limit errors on any channel, halts the scheduler cleanly in SQLite without losing progress or double-posting, and surfaces a one-click **Resume Publishing** banner.
- **Automatic Storage Cleanup:** Deletes each local clip `.mp4` immediately once all 4 platforms succeed, then automatically deletes the full-length temporary/source media once every clip from a job finishes publishing.
- **Sequential Multi-Link FIFO Queue:** Drop a batch of stream URLs (one per line) and let the worker ingest, clip, and render links strictly in FIFO order while previously rendered clips continue drip publishing.
- **3-Page Mobile-Responsive PWA:** Installable dark-mode web app featuring **Dashboard** (`/`), **Published History** (`/published`), and **4-Platform Analytics** (`/analytics`) controllable over Tailscale from any phone.

---

## Pipeline Architecture

```text
+-----------------------+     +----------------------------+     +----------------------------+
|  Multi-Link Queue     | --> | Pass 1: Ingest & Captions  | --> | Viral AI Selector          |
|  (SQLite FIFO Links)  |     | yt-dlp subs / API / audio  |     | Gemini -> Fallback Models  |
+-----------------------+     +----------------------------+     | -> Groq LLM Rescue         |
                                                                 +----------------------------+
                                                                               |
                                                                               v
+-----------------------+     +----------------------------+     +----------------------------+
|  Post-Publish Cleanup | <-- | Dual-Zernio Drip Publisher | <-- | Clip Align & 9:16 Render   |
|  Delete clip .mp4 +   |     | 1 clip / 30-120m gap       |     | Per-clip Groq Whisper +    |
|  job source on finish |     | YT+FB (Key2) / TT+IG (Key1)|     | MediaPipe + FFmpeg QSV     |
+-----------------------+     +----------------------------+     +----------------------------+
          |
          +--> SQLite History & Unified Analytics (/published, /analytics)
```

---

## Prerequisites & Quick Start (Windows 11 / Python 3.11+)

1. **System Dependencies:**
   - **Python 3.11+** (tested on Python 3.12)
   - **FFmpeg & FFprobe** on `PATH` (with Intel QSV drivers if using `h264_qsv`)
   - **yt-dlp** (`pip install yt-dlp` or binary on `PATH`)

2. **Install Python Dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```
   *(Or `pip install -r requirements.txt`.)*

3. **Configure Environment:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in your API keys in `.env` (leave `DRY_RUN=true` until ready for live social publishing).

4. **Launch Server:**
   ```powershell
   uvicorn app.main:app --host 0.0.0.0 --port 5050
   ```
   Open [http://localhost:5050](http://localhost:5050) in your browser.

---

## Configuration (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DRY_RUN` | `true` | Safe mode: simulates Zernio uploads without external posts or file deletion |
| `PREFER_QSV` | `true` | Prefer Intel `h264_qsv` hardware encoding; falls back to `libx264` automatically |
| `DELETE_AFTER_PUBLISH` | `true` | Delete local clip `.mp4` (and job source media once all clips finish) in live mode |
| `PUBLISH_MAX_PER_DAY` | `14` | Daily live publish cap across the outbox (`0` disables the cap; rendering still queues normally) |
| `PUBLISH_MIN_DELAY_MINUTES` | `90` | Minimum randomized wait between live published clips |
| `PUBLISH_MAX_DELAY_MINUTES` | `140` | Maximum randomized wait between live published clips |
| `SMART_SCHEDULER_ENABLED` | `true` | Nudge off-peak drip slots forward to the next optimal local posting hour (+0–25m jitter) |
| `SMART_SCHEDULER_MIN_SAMPLES` | `12` | Minimum clips with Zernio view metrics before switching from Learning defaults to Active peaks |
| `GROQ_API_KEY` | — | Groq key for Whisper audio alignment and primary viral clip LLM |
| `LLM_PRIMARY_PROVIDER` | `groq` | Primary viral selection provider (`groq` or `gemini`) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Primary Groq viral clip selection LLM |
| `GROQ_FALLBACK_MODELS` | `openai/gpt-oss-20b,qwen/qwen3.8-27b` | Ordered Groq fallback LLMs on transient errors/rate limits |
| `GEMINI_API_KEY` | — | Google Gemini API key (backup or primary when configured) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary Gemini model |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.8-flash` | Ordered Gemini fallback models on `503`/`429` |
| `ZERNIO_API_KEY` | — | Primary Zernio account key (**TikTok** & **Instagram**) |
| `ZERNIO_API_KEY_2` | — | Secondary Zernio account key (**YouTube** & **Facebook**) |
| `ZERNIO_TIKTOK_ID` / `ZERNIO_INSTAGRAM_ID` | auto-discovered | Optional explicit account IDs for Primary Zernio |
| `ZERNIO_YOUTUBE_ID` / `ZERNIO_FACEBOOK_ID` | auto-discovered | Optional explicit account IDs for Secondary Zernio |
| `SQLITE_DB_PATH` | `data/opus.db` | Persistent SQLite queue, link queue, and scheduler pause-state DB |
| `MIN_CLIP_SECONDS` / `MAX_CLIP_SECONDS` | `35.0` / `120.0` | Valid output vertical clip duration range |
| `TARGET_WIDTH` / `TARGET_HEIGHT` | `1080` / `1920` | Output 9:16 render resolution |

---

## Mobile Remote Access (PWA + Tailscale)

Because Clipper Coom binds to `0.0.0.0:5050`, you can manage jobs, resume quota pauses, and monitor analytics securely from anywhere:

1. Install **Tailscale** on your Windows PC and your phone, signed into the same tailnet.
2. Start Clipper Coom (`uvicorn app.main:app --host 0.0.0.0 --port 5050`).
3. On your phone, visit `http://<your-pc-tailscale-name-or-ip>:5050`.
4. Tap **Share -> Add to Home Screen** (iOS Safari) or **Install app** (Android Chrome) to launch Clipper Coom as a standalone PWA.

---

## API Overview

| Method & Path | Purpose |
| :--- | :--- |
| `GET /`, `/published`, `/analytics` | Standalone responsive UI views (Dashboard, Published History, Analytics) |
| `GET /api/health`, `/api/config` | FFmpeg/QSV/yt-dlp probes and sanitized config flags |
| `POST /api/upload`, `POST /api/jobs`, `GET /api/jobs` | Upload local media or submit/monitor immediate pipeline jobs |
| `GET /api/source-queue`, `POST /api/source-queue` | Submit and inspect sequential FIFO multi-link input queue |
| `GET /api/clips`, `/clips/{asset}` | Pending/active rendered clip cards and local MP4/PNG serving |
| `GET /api/queue`, `POST /api/queue/process` | View active publish queue or trigger one 1-by-1 publish cycle |
| `GET /api/queue/state`, `POST /api/queue/resume` | Check quota pause / next schedule status and resume publishing |
| `POST /api/queue/{job_id}/retry` | Reset a failed/partial publish item for retry |
| `GET /api/published` | View completed releases across platforms (with `include_dry_run` toggle) |
| `GET /api/analytics` | Unified Dual-Zernio 4-platform totals, per-platform stats, and per-video table (`60s` cache) |
| `GET /api/analytics/best-times` | Cross-platform normalized peak-hour breakdown (`learning` vs `active`) |

---

## Development & Verification

```powershell
python -m ruff check app tests scripts
python -m compileall -q app tests scripts
python -m pytest -v
```
