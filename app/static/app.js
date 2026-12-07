const STAGE_ORDER = ["ingest", "transcribe", "select", "render", "queue"];

function getRouteFromPath(pathname) {
  if (pathname === "/shorts") return "shorts";
  if (pathname === "/published") return "published";
  if (pathname === "/analytics") return "analytics";
  return "dashboard";
}

const state = {
  route: getRouteFromPath(window.location.pathname),
  config: null,
  jobs: [],
  sourceQueue: [],
  queueItems: [],
  publisherState: null,
  platformHealthData: null,
  analyticsData: null,
  bestTimesData: null,
  activeJobId: null,
  shortsCount: 0,
  shortsLoaded: false,
  clipsRenderSignature: "",
  pollTimer: null,
  countdownTimer: null,
  idleTimer: null,
  analyticsAutoTimer: null,
};

const el = {
  navDashboard: document.getElementById("nav-dashboard"),
  navShorts: document.getElementById("nav-shorts"),
  navPublished: document.getElementById("nav-published"),
  navAnalytics: document.getElementById("nav-analytics"),
  shortsNavBadge: document.getElementById("shorts-nav-badge"),
  publishedNavBadge: document.getElementById("published-nav-badge"),
  viewDashboard: document.getElementById("view-dashboard"),
  viewShorts: document.getElementById("view-shorts"),
  viewPublished: document.getElementById("view-published"),
  viewAnalytics: document.getElementById("view-analytics"),
  dryRunBadge: document.getElementById("dry-run-badge"),
  dryRunLabel: document.getElementById("dry-run-label"),
  dripStatusBadge: document.getElementById("drip-status-badge"),
  dripStatusLabel: document.getElementById("drip-status-label"),
  encoderBadge: document.getElementById("encoder-badge"),
  encoderLabel: document.getElementById("encoder-label"),
  healthBadge: document.getElementById("health-badge"),
  healthLabel: document.getElementById("health-label"),
  platformHealthSummary: document.getElementById("platform-health-summary"),
  platformHealthGrid: document.getElementById("platform-health-grid"),
  refreshPlatformHealthBtn: document.getElementById("refresh-platform-health-btn"),
  quotaPauseBanner: document.getElementById("quota-pause-banner"),
  quotaBannerTitle: document.getElementById("quota-banner-title"),
  quotaBannerDetail: document.getElementById("quota-banner-detail"),
  resumePublishingBtn: document.getElementById("resume-publishing-btn"),
  queueModeNote: document.getElementById("queue-mode-note"),
  queueDripRange: document.getElementById("queue-drip-range"),
  dailyCapBadge: document.getElementById("daily-cap-badge"),
  adaptiveCapBadge: document.getElementById("adaptive-cap-badge"),
  resetAdaptiveCapBtn: document.getElementById("reset-adaptive-cap-btn"),
  queueNextSchedule: document.getElementById("queue-next-schedule"),
  jobForm: document.getElementById("job-form"),
  sourceInput: document.getElementById("source-input"),
  clipModeSelect: document.getElementById("clip-mode-select"),
  maxClipsInput: document.getElementById("max-clips-input"),
  configWarningBanner: document.getElementById("config-warning-banner"),
  dryRunToggle: document.getElementById("dry-run-toggle"),
  preferQsvToggle: document.getElementById("prefer-qsv-toggle"),
  fileUploadInput: document.getElementById("file-upload-input"),
  submitJobBtn: document.getElementById("submit-job-btn"),
  formFeedback: document.getElementById("form-feedback"),
  sourceQueueSection: document.getElementById("source-queue-section"),
  sourceQueueCount: document.getElementById("source-queue-count"),
  clearFinishedSourcesBtn: document.getElementById("clear-finished-sources-btn"),
  sourceQueueList: document.getElementById("source-queue-list"),
  jobMonitor: document.getElementById("job-monitor"),
  activeJobId: document.getElementById("active-job-id"),
  activeJobStatus: document.getElementById("active-job-status"),
  jobSelect: document.getElementById("job-select"),
  stepper: document.getElementById("pipeline-stepper"),
  activeJobWarnings: document.getElementById("active-job-warnings"),
  activeJobError: document.getElementById("active-job-error"),
  activeJobLogs: document.getElementById("active-job-logs"),
  clipsFeedback: document.getElementById("clips-feedback"),
  clipsGrid: document.getElementById("clips-grid"),
  clipsCount: document.getElementById("clips-count"),
  refreshClipsBtn: document.getElementById("refresh-clips-btn"),
  queueTbody: document.getElementById("queue-tbody"),
  queueCount: document.getElementById("queue-count"),
  queueFeedback: document.getElementById("queue-feedback"),
  processQueueBtn: document.getElementById("process-queue-btn"),
  forcePublishBtn: document.getElementById("force-publish-btn"),
  refreshQueueBtn: document.getElementById("refresh-queue-btn"),
  includeDryRunToggle: document.getElementById("include-dry-run-toggle"),
  publishedCount: document.getElementById("published-count"),
  refreshPublishedBtn: document.getElementById("refresh-published-btn"),
  publishedTbody: document.getElementById("published-tbody"),
  analyticsDaysSelect: document.getElementById("analytics-days-select"),
  analyticsSortSelect: document.getElementById("analytics-sort-select"),
  analyticsAutoRefreshToggle: document.getElementById("analytics-auto-refresh-toggle"),
  refreshAnalyticsBtn: document.getElementById("refresh-analytics-btn"),
  analyticsMetaNote: document.getElementById("analytics-meta-note"),
  analyticsNotices: document.getElementById("analytics-notices"),
  analyticsKpiGrid: document.getElementById("analytics-kpi-grid"),
  analyticsPlatformGrid: document.getElementById("analytics-platform-grid"),
  bestTimesModeNote: document.getElementById("best-times-mode-note"),
  bestTimesModeBadge: document.getElementById("best-times-mode-badge"),
  bestTimesSamplesBadge: document.getElementById("best-times-samples-badge"),
  bestTimesSummary: document.getElementById("best-times-summary"),
  bestTimesChart: document.getElementById("best-times-chart"),
  analyticsVideoCount: document.getElementById("analytics-video-count"),
  analyticsTbody: document.getElementById("analytics-tbody"),
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeHttpUrl(rawUrl) {
  const candidate = String(rawUrl ?? "").trim();
  return /^https?:\/\//i.test(candidate) ? candidate : "";
}

function formatTimestamp(isoStr) {
  if (!isoStr) return "-";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return String(isoStr);
  return dt.toLocaleString();
}

function formatCountdown(isoStr) {
  if (!isoStr) return "";
  const targetMs = Date.parse(isoStr);
  if (Number.isNaN(targetMs)) return "";
  const diffSec = Math.round((targetMs - Date.now()) / 1000);
  if (diffSec <= 0) return "due now (next tick)";
  const hrs = Math.floor(diffSec / 3600);
  const mins = Math.floor((diffSec % 3600) / 60);
  const secs = diffSec % 60;
  if (hrs > 0) return `in ${hrs}h ${mins}m ${secs}s`;
  if (mins > 0) return `in ${mins}m ${secs}s`;
  return `in ${secs}s`;
}

async function _fetchJsonResponse(url, options = {}) {
  const response = await fetch(url, options);
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!response.ok) {
    const message = data && data.detail ? data.detail : `HTTP ${response.status}`;
    throw new Error(message);
  }
  return { data, response };
}

async function apiJson(url, options = {}) {
  const { data } = await _fetchJsonResponse(url, options);
  return data;
}

function setFeedback(target, message, isError = false) {
  if (!target) return;
  target.textContent = message;
  target.classList.toggle("error", isError);
}

function setRoute(route, push = false, { load = true } = {}) {
  const nextRoute =
    route === "shorts" || route === "published" || route === "analytics" ? route : "dashboard";
  state.route = nextRoute;

  const isShorts = nextRoute === "shorts";
  const isPublished = nextRoute === "published";
  const isAnalytics = nextRoute === "analytics";
  el.navDashboard.classList.toggle("active", nextRoute === "dashboard");
  if (el.navShorts) el.navShorts.classList.toggle("active", isShorts);
  el.navPublished.classList.toggle("active", isPublished);
  el.navAnalytics.classList.toggle("active", isAnalytics);
  el.viewDashboard.classList.toggle("hidden", nextRoute !== "dashboard");
  if (el.viewShorts) el.viewShorts.classList.toggle("hidden", !isShorts);
  el.viewPublished.classList.toggle("hidden", !isPublished);
  el.viewAnalytics.classList.toggle("hidden", !isAnalytics);

  if (push) {
    const targetPath = isShorts
      ? "/shorts"
      : isPublished
        ? "/published"
        : isAnalytics
          ? "/analytics"
          : "/";
    if (window.location.pathname !== targetPath) {
      window.history.pushState({ route: nextRoute }, "", targetPath);
    }
  }

  if (!load) return;
  if (isShorts) {
    loadClips().catch((err) => setFeedback(el.clipsFeedback, `Failed to load clips: ${err.message}`, true));
  } else if (isPublished) {
    loadPublished().catch(() => {});
  } else if (isAnalytics) {
    loadAnalytics(false).catch(() => {});
  }
}

function updateDryRunIndicators(dryRun) {
  if (dryRun) {
    el.dryRunBadge.className = "pill pill-safe";
    el.dryRunLabel.textContent = "DRY_RUN: ACTIVE (Safe Mode)";
    el.queueModeNote.textContent = "DRY_RUN mode active — simulated responses only.";
  } else {
    el.dryRunBadge.className = "pill pill-live";
    el.dryRunLabel.textContent = "LIVE ZERNIO MODE";
    el.queueModeNote.textContent = "LIVE publishing enabled — Dual-Zernio API calls active.";
  }
}

function formatScheduledTimeLabel(isoStr) {
  if (!isoStr) return "";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return String(isoStr);
  const now = new Date();
  const timeStr = dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const isToday =
    dt.getFullYear() === now.getFullYear() &&
    dt.getMonth() === now.getMonth() &&
    dt.getDate() === now.getDate();
  if (isToday) return timeStr;
  const tomorrow = new Date(now);
  tomorrow.setDate(now.getDate() + 1);
  const isTomorrow =
    dt.getFullYear() === tomorrow.getFullYear() &&
    dt.getMonth() === tomorrow.getMonth() &&
    dt.getDate() === tomorrow.getDate();
  if (isTomorrow) return `Tomorrow ${timeStr}`;
  return `${dt.toLocaleDateString([], { month: "short", day: "numeric" })} ${timeStr}`;
}

function formatPlatformName(raw) {
  const map = { tiktok: "TikTok", youtube: "YouTube", instagram: "Instagram", facebook: "Facebook" };
  const cleaned = String(raw || "").split(",")[0].trim().toLowerCase();
  return map[cleaned] || (cleaned ? `${cleaned.charAt(0).toUpperCase()}${cleaned.slice(1)}` : "Platform");
}

function updateForcePublishButton() {
  if (!el.forcePublishBtn) return;
  const paused = Boolean(state.publisherState && state.publisherState.publish_paused);
  const hasActionable = (state.queueItems || []).some(
    (item) => item.status === "pending" || item.status === "retry" || item.status === "partial",
  );
  el.forcePublishBtn.disabled = paused || !hasActionable;
}

function renderPublisherState() {
  const pState = state.publisherState;
  const cfgMaxPerDay =
    state.config && Number.isFinite(state.config.publish_max_per_day)
      ? Number(state.config.publish_max_per_day)
      : 14;
  const maxPerDay =
    pState && Number.isFinite(pState.publish_max_per_day)
      ? Number(pState.publish_max_per_day)
      : cfgMaxPerDay;
  const effCap =
    pState && Number.isFinite(pState.effective_daily_cap)
      ? Number(pState.effective_daily_cap)
      : maxPerDay;
  const pubToday = pState && Number.isFinite(pState.published_today) ? Number(pState.published_today) : 0;
  const capReached = Boolean(pState && pState.daily_cap_reached);
  const isThrottled = maxPerDay > 0 && effCap > 0 && effCap < maxPerDay;
  const bonusToday =
    !isThrottled && pState && Number.isFinite(pState.daily_cap_bonus_today)
      ? Math.max(0, Number(pState.daily_cap_bonus_today))
      : 0;
  const effectiveLimit = effCap > 0 ? effCap + bonusToday : 0;
  const capDenominator = effectiveLimit === 0 ? "Unlimited" : String(effectiveLimit);
  const bonusTag = bonusToday > 0 && effectiveLimit > 0 ? ` (+${bonusToday} bonus)` : "";

  if (el.dailyCapBadge) {
    if (capReached) {
      el.dailyCapBadge.textContent = `Published Today: ${pubToday} / ${capDenominator}${bonusTag} (Cap Reached)`;
    } else {
      el.dailyCapBadge.textContent = `Published Today: ${pubToday} / ${capDenominator}${bonusTag}`;
    }
    el.dailyCapBadge.classList.toggle("cap-reached", capReached);
  }
  if (el.adaptiveCapBadge && el.resetAdaptiveCapBtn) {
    if (isThrottled) {
      const platLabel = formatPlatformName(pState && pState.throttled_by_platform);
      el.adaptiveCapBadge.textContent = `Adaptive Cap: ${effCap}/${maxPerDay} (${platLabel} limit — auto-recovering)`;
      el.adaptiveCapBadge.title = (pState && pState.throttle_reason) || "Throttled automatically for platform safety";
      el.adaptiveCapBadge.classList.remove("hidden");
      el.resetAdaptiveCapBtn.classList.remove("hidden");
    } else {
      el.adaptiveCapBadge.classList.add("hidden");
      el.resetAdaptiveCapBtn.classList.add("hidden");
    }
  }
  updateForcePublishButton();

  if (!pState) {
    el.quotaPauseBanner.classList.add("hidden");
    el.dripStatusBadge.className = "pill pill-muted";
    el.dripStatusLabel.textContent = "Scheduler: Ready";
    el.queueNextSchedule.textContent = "";
    return;
  }

  if (pState.publish_paused) {
    const platLabel = pState.paused_platform ? pState.paused_platform.toUpperCase() : "Zernio";
    const pausedTime = pState.paused_at ? ` at ${formatTimestamp(pState.paused_at)}` : "";
    const isRestricted = pState.pause_kind === "account_restricted";
    if (isRestricted) {
      el.quotaBannerTitle.textContent = `Account Restriction Detected — Manual Resume Required (${platLabel})`;
      el.quotaBannerDetail.textContent = `${pState.pause_reason || "Account-level publishing restriction"}${pausedTime}. Resolve the restriction on ${formatPlatformName(platLabel)} and click Resume Publishing (will NOT auto-unpause at midnight).`;
      el.dripStatusLabel.textContent = "Scheduler: Paused (Restricted)";
      el.queueNextSchedule.textContent = " · Paused for account restriction (manual resume required).";
    } else {
      el.quotaBannerTitle.textContent = `Publishing Paused (Quota Reached — ${platLabel})`;
      el.quotaBannerDetail.textContent = `${pState.pause_reason || "Daily platform publish quota reached"}${pausedTime}. Click Resume Publishing once quota resets (or auto-resumes tomorrow at morning peak).`;
      el.dripStatusLabel.textContent = "Scheduler: Paused (Quota)";
      el.queueNextSchedule.textContent = " · Publishing paused due to platform quota limit.";
    }
    el.quotaPauseBanner.classList.remove("hidden");
    el.dripStatusBadge.className = "pill pill-live";
    return;
  }

  el.quotaPauseBanner.classList.add("hidden");
  if (capReached) {
    el.dripStatusBadge.className = "pill pill-warn";
    if (pState.next_scheduled_at) {
      const countdown = formatCountdown(pState.next_scheduled_at);
      const localLabel = formatScheduledTimeLabel(pState.next_scheduled_at);
      el.dripStatusLabel.textContent = `Daily Cap: Waiting (${localLabel})`;
      el.queueNextSchedule.textContent = ` · Daily cap reached (${pubToday}/${capDenominator}) — waiting for tomorrow's window ${countdown} (${localLabel}).`;
    } else {
      el.dripStatusLabel.textContent = "Daily Cap: Waiting for Tomorrow";
      el.queueNextSchedule.textContent = ` · Daily cap reached (${pubToday}/${capDenominator}) — waiting for tomorrow's first optimal window.`;
    }
    return;
  }

  if (pState.next_scheduled_at) {
    const countdown = formatCountdown(pState.next_scheduled_at);
    const localLabel = formatScheduledTimeLabel(pState.next_scheduled_at);
    el.dripStatusBadge.className = "pill pill-ok";
    el.dripStatusLabel.textContent = `Next Publish: ${countdown} (${localLabel})`;
    el.queueNextSchedule.textContent = ` · Next scheduled publish: ${countdown} (${localLabel})`;
  } else {
    el.dripStatusBadge.className = "pill pill-muted";
    const minM = state.config ? state.config.publish_min_delay_minutes : 90;
    const maxM = state.config ? state.config.publish_max_delay_minutes : 140;
    el.dripStatusLabel.textContent = `Scheduler: Ready (${minM}–${maxM}m drip)`;
    el.queueNextSchedule.textContent = "";
  }
}

async function loadPublisherState() {
  try {
    state.publisherState = await apiJson("/api/queue/state");
    renderPublisherState();
  } catch {
    // Keep last known scheduler banner state on transient errors
  }
}

async function loadStatus() {
  try {
    const [health, config] = await Promise.all([
      apiJson("/api/health"),
      apiJson("/api/config"),
    ]);
    state.config = config;

    el.healthBadge.className = "pill pill-ok";
    el.healthLabel.textContent = `API: ${health.status === "ok" ? "Online" : health.status}`;

    const qsvReady = Boolean(health.qsv_available);
    el.encoderBadge.className = qsvReady ? "pill pill-ok" : "pill pill-muted";
    el.encoderLabel.textContent = qsvReady
      ? "Encoder: Intel QSV Ready"
      : "Encoder: libx264 Fallback";

    updateDryRunIndicators(Boolean(config.dry_run));
    el.dryRunToggle.checked = Boolean(config.dry_run);
    el.preferQsvToggle.checked = Boolean(config.prefer_qsv);
    if (el.queueDripRange) {
      const minM = Number.isFinite(config.publish_min_delay_minutes) ? config.publish_min_delay_minutes : 90;
      const maxM = Number.isFinite(config.publish_max_delay_minutes) ? config.publish_max_delay_minutes : 140;
      el.queueDripRange.textContent = `${minM}–${maxM} min gaps`;
    }
    renderPublisherState();

    const missingKeys = [];
    if (!config.has_groq_key) missingKeys.push("GROQ_API_KEY (using simulated DRY_RUN transcript fallback)");
    if (!config.has_gemini_key) missingKeys.push("GEMINI_API_KEY (using heuristic 35-120s clip fallback)");
    if (missingKeys.length) {
      el.configWarningBanner.textContent = `Fallback Notice: ${missingKeys.join(" · ")}. Add keys to .env for live AI speech & viral selection.`;
      el.configWarningBanner.classList.remove("hidden");
    } else {
      el.configWarningBanner.textContent = "";
      el.configWarningBanner.classList.add("hidden");
    }
  } catch (err) {
    el.healthBadge.className = "pill pill-live";
    el.healthLabel.textContent = `API Error: ${err.message}`;
  }
}

function renderStepper(job) {
  const stageIdx = STAGE_ORDER.indexOf(job.stage);
  const isCompleted = job.status === "completed";
  const isFailed = job.status === "failed";

  el.stepper.querySelectorAll(".step").forEach((stepEl, idx) => {
    stepEl.classList.remove("active", "done", "failed");
    if (isCompleted) {
      stepEl.classList.add("done");
    } else if (isFailed && idx === Math.max(0, stageIdx)) {
      stepEl.classList.add("failed");
    } else if (stageIdx > idx) {
      stepEl.classList.add("done");
    } else if (stageIdx === idx) {
      stepEl.classList.add("active");
    }
  });
}

function renderActiveJob(job) {
  if (!job) {
    el.jobMonitor.classList.add("hidden");
    return;
  }

  el.jobMonitor.classList.remove("hidden");
  el.activeJobId.textContent = job.job_id;
  const targetSuffix = job.resolved_max_clips ? ` · target ${job.resolved_max_clips}` : "";
  el.activeJobStatus.textContent = `${job.stage} · ${job.status}${targetSuffix}`;
  el.activeJobStatus.className = `status-pill status-${escapeHtml(job.status)}`;
  renderStepper(job);

  if (job.warnings && job.warnings.length) {
    el.activeJobWarnings.textContent = job.warnings.map((w) => `Warning: ${w}`).join("\n");
    el.activeJobWarnings.classList.remove("hidden");
  } else {
    el.activeJobWarnings.textContent = "";
    el.activeJobWarnings.classList.add("hidden");
  }

  if (job.error) {
    el.activeJobError.textContent = job.error;
    el.activeJobError.classList.remove("hidden");
  } else {
    el.activeJobError.textContent = "";
    el.activeJobError.classList.add("hidden");
  }

  el.activeJobLogs.textContent = (job.logs || []).join("\n") || "Waiting for pipeline logs...";
  el.activeJobLogs.scrollTop = el.activeJobLogs.scrollHeight;
}

function updateFastPolling() {
  const hasRunningJob = state.jobs.some((j) => j.status === "queued" || j.status === "running");
  const hasActiveSource = state.sourceQueue.some(
    (s) => s.status === "queued" || s.status === "processing",
  );
  const shouldPoll = hasRunningJob || hasActiveSource;

  if (shouldPoll && !state.pollTimer) {
    state.pollTimer = setInterval(async () => {
      try {
        await Promise.all([
          loadSourceQueue(),
          loadJobs(),
          state.route === "shorts" ? loadClips() : loadShortsCount(),
          loadQueue(),
          loadPublisherState(),
          loadPublishedCount(),
        ]);
      } catch {
        // Keep polling gracefully on transient hiccups
      }
    }, 1500);
  } else if (!shouldPoll && state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function renderSourceQueue() {
  const items = state.sourceQueue || [];
  if (!items.length) {
    el.sourceQueueSection.classList.add("hidden");
    if (el.clearFinishedSourcesBtn) {
      el.clearFinishedSourcesBtn.disabled = true;
    }
    return;
  }

  el.sourceQueueSection.classList.remove("hidden");
  el.sourceQueueCount.textContent = `${items.length} ${items.length === 1 ? "link" : "links"}`;
  if (el.clearFinishedSourcesBtn) {
    const hasFinished = items.some((entry) => entry.status === "completed" || entry.status === "failed");
    el.clearFinishedSourcesBtn.disabled = !hasFinished;
  }

  el.sourceQueueList.innerHTML = items
    .map((entry) => {
      const hasJob = Boolean(entry.job_id);
      const isSelected = hasJob && entry.job_id === state.activeJobId;
      const rowClasses = ["source-queue-row"];
      if (hasJob) rowClasses.push("is-clickable");
      if (isSelected) rowClasses.push("is-selected");
      const rowAttrs = hasJob
        ? `data-job-id="${escapeHtml(entry.job_id)}" role="button" tabindex="0"`
        : "";
      const jobBadge = hasJob
        ? `<span class="source-job-pill">${escapeHtml(entry.job_id)}</span>`
        : "";
      return `
        <div class="${rowClasses.join(" ")}" ${rowAttrs}>
          <span class="mono">#${escapeHtml(entry.position)}</span>
          <span class="source-queue-url" title="${escapeHtml(entry.url)}">${escapeHtml(entry.url)}</span>
          <div class="source-queue-meta">
            ${jobBadge}
            <span class="status-pill status-${escapeHtml(entry.status)}">${escapeHtml(entry.status)}</span>
          </div>
        </div>
      `;
    })
    .join("");
}

async function loadSourceQueue() {
  try {
    const items = await apiJson("/api/source-queue");
    state.sourceQueue = items;
    renderSourceQueue();
    updateFastPolling();
  } catch (err) {
    setFeedback(el.formFeedback, `Failed to load link queue: ${err.message}`, true);
  }
}

async function loadJobs() {
  try {
    const jobs = await apiJson("/api/jobs");
    state.jobs = jobs;

    if (!jobs.length) {
      el.jobMonitor.classList.add("hidden");
      renderSourceQueue();
      updateFastPolling();
      return;
    }

    if (!state.activeJobId || !jobs.some((j) => j.job_id === state.activeJobId)) {
      state.activeJobId = jobs[0].job_id;
    }

    el.jobSelect.innerHTML = jobs
      .map((j) => {
        const selected = j.job_id === state.activeJobId ? "selected" : "";
        const shortSource = j.source.length > 42 ? `...${j.source.slice(-39)}` : j.source;
        return `<option value="${escapeHtml(j.job_id)}" ${selected}>${escapeHtml(j.job_id)} (${escapeHtml(j.status)}) — ${escapeHtml(shortSource)}</option>`;
      })
      .join("");

    const active = jobs.find((j) => j.job_id === state.activeJobId) || jobs[0];
    renderActiveJob(active);
    renderSourceQueue();
    updateFastPolling();
  } catch (err) {
    if (el.activeJobError) {
      el.activeJobError.textContent = `Unable to refresh pipeline jobs: ${err.message}`;
      el.activeJobError.classList.remove("hidden");
    }
  }
}

function updateShortsCountUI(count) {
  const safeCount = Math.max(0, Number(count) || 0);
  state.shortsCount = safeCount;
  if (el.shortsNavBadge) {
    el.shortsNavBadge.textContent = String(safeCount);
    el.shortsNavBadge.classList.toggle("hidden", safeCount === 0);
  }
  if (el.clipsCount) {
    el.clipsCount.textContent = `${safeCount} ${safeCount === 1 ? "pending clip" : "pending clips"}`;
  }
}

async function loadShortsCount() {
  try {
    const data = await apiJson("/api/clips/count");
    if (state.route !== "shorts") {
      updateShortsCountUI(data && typeof data.count === "number" ? data.count : 0);
    }
  } catch {
    // Ignore nav badge fetch hiccups
  }
}

function renderClipCard(clip) {
  const posterUrl = clip.preview_urls && clip.preview_urls.length ? clip.preview_urls[0] : "";
  const poster = posterUrl ? `poster="${escapeHtml(posterUrl)}"` : "";
  const hasVideo = Boolean(clip.video_url) && clip.video_available !== false;
  const rawStatus = String(clip.publish_status || "not_queued");
  const statusLabel = rawStatus.replace(/_/g, " ");
  const mediaElement = hasVideo
    ? `<video controls preload="metadata" playsinline ${poster} src="${escapeHtml(clip.video_url)}"></video>`
    : posterUrl
      ? `<div class="clip-media-cleaned"><img src="${escapeHtml(posterUrl)}" alt="Preview for ${escapeHtml(clip.title || clip.clip_id)}"><div class="cleaned-banner">${escapeHtml(statusLabel)}</div></div>`
      : `<div class="clip-media-cleaned"><div class="cleaned-banner">${escapeHtml(statusLabel)}</div></div>`;
  const score = Number.isFinite(clip.viral_score) ? Math.round(clip.viral_score) : "-";
  const thumbs = (clip.preview_urls || [])
    .slice(0, 3)
    .map(
      (url, idx) =>
        `<img src="${escapeHtml(url)}" alt="Preview frame ${idx + 1} for ${escapeHtml(clip.title)}" loading="lazy">`,
    )
    .join("");
  const tags = (clip.tags || [])
    .slice(0, 4)
    .map((t) => `<span class="tag-chip">#${escapeHtml(t.replace(/^#/, ""))}</span>`)
    .join("");

  return `
    <article class="clip-card">
      <div class="clip-media">
        ${mediaElement}
        <div class="clip-badges">
          <span class="score-pill">${escapeHtml(score)}/100 Viral</span>
          <span class="meta-pill">${escapeHtml(clip.framing_mode)} &middot; ${escapeHtml(clip.encoder_used)}</span>
        </div>
      </div>
      <div class="clip-body">
        <h3 class="clip-title">${escapeHtml(clip.title || clip.clip_id)}</h3>
        ${clip.hook ? `<p class="clip-hook">&ldquo;${escapeHtml(clip.hook)}&rdquo;</p>` : ""}
        <p class="clip-reason">${escapeHtml(clip.reason || "")}</p>
        <div class="chip-row">
          <span class="status-pill status-${escapeHtml(rawStatus)}">${escapeHtml(statusLabel)}</span>
          ${clip.creator ? `<span class="tag-chip neutral">@${escapeHtml(clip.creator)}</span>` : ""}
          ${clip.game ? `<span class="tag-chip neutral">${escapeHtml(clip.game)}</span>` : ""}
          <span class="tag-chip neutral">${Number(clip.duration || 0).toFixed(1)}s &middot; ${escapeHtml(clip.width)}&times;${escapeHtml(clip.height)}</span>
          ${tags}
        </div>
        ${thumbs ? `<div class="thumb-strip">${thumbs}</div>` : ""}
      </div>
    </article>
  `;
}

async function loadClips({ forceRender = false } = {}) {
  if (!state.shortsLoaded && el.clipsGrid) {
    el.clipsGrid.innerHTML = '<div class="empty-state">Loading pending 9:16 shorts...</div>';
  }
  if (el.refreshClipsBtn) {
    el.refreshClipsBtn.disabled = true;
  }
  try {
    const rawClips = await apiJson("/api/clips");
    const clips = (rawClips || []).filter((c) => c.publish_status !== "published");
    updateShortsCountUI(clips.length);
    setFeedback(el.clipsFeedback, "");

    const renderSig = JSON.stringify(
      clips.map((c) => [
        c.clip_id,
        c.publish_status,
        c.video_available,
        c.video_url,
        c.title,
        (c.preview_urls || []).length,
      ]),
    );
    if (!forceRender && state.shortsLoaded && renderSig === state.clipsRenderSignature) {
      return;
    }
    state.clipsRenderSignature = renderSig;
    state.shortsLoaded = true;

    if (!clips.length) {
      el.clipsGrid.innerHTML =
        '<div class="empty-state">No pending 9:16 shorts awaiting publication. Already-published clips move automatically to Published History.</div>';
      return;
    }

    el.clipsGrid.innerHTML = clips.map((clip) => renderClipCard(clip)).join("");
  } catch (err) {
    setFeedback(el.clipsFeedback, `Failed to load pending shorts: ${err.message}`, true);
    if (!state.shortsLoaded && el.clipsGrid) {
      el.clipsGrid.innerHTML = `<div class="error-banner">Unable to load pending 9:16 shorts: ${escapeHtml(err.message)}</div>`;
    }
  } finally {
    if (el.refreshClipsBtn) {
      el.refreshClipsBtn.disabled = false;
    }
  }
}

function renderPlatformChips(platformResults) {
  const prEntries = Object.entries(platformResults || {});
  if (!prEntries.length) return "";
  return `<div class="chip-row" style="margin-top:4px">${prEntries
    .map(([plat, info]) => {
      const st = (info && info.status) || "pending";
      return `<span class="status-pill status-${escapeHtml(st)}">${escapeHtml(plat)}: ${escapeHtml(st)}</span>`;
    })
    .join("")}</div>`;
}

function renderPlatformHealth(data) {
  if (!el.platformHealthGrid) return;
  state.platformHealthData = data;
  const platOrder = ["youtube", "facebook", "tiktok", "instagram"];
  const platforms = (data && data.platforms) || {};
  const summary = (data && data.summary) || {};

  if (el.platformHealthSummary) {
    const healthyCount = Number(summary.healthy ?? 0);
    const totalCount = Number(summary.total ?? platOrder.length);
    const errCount = Number(summary.error ?? 0);
    const warnCount = Number(summary.warning ?? 0);
    if (errCount > 0) {
      el.platformHealthSummary.textContent = `${errCount} Error · ${healthyCount}/${totalCount} Healthy`;
    } else if (warnCount > 0) {
      el.platformHealthSummary.textContent = `${warnCount} Alert · ${healthyCount}/${totalCount} Healthy`;
    } else {
      el.platformHealthSummary.textContent = `${healthyCount}/${totalCount} Healthy${data && data.cached ? " · Cached" : ""}`;
    }
    el.platformHealthSummary.classList.toggle("cap-reached", errCount > 0 || warnCount > 0);
  }

  el.platformHealthGrid.innerHTML = platOrder
    .map((plat) => {
      const card = platforms[plat] || { platform: plat, status: "warning", issues: [], recommendations: [] };
      const status = String(card.status || "warning").toLowerCase();
      const statusClass =
        status === "error"
          ? "health-card-error"
          : status === "healthy"
            ? "health-card-healthy"
            : "health-card-warning";
      const badgeClass =
        status === "error"
          ? "status-failed"
          : status === "healthy"
            ? "status-published"
            : "status-partial";
      const statusLabel = status === "error" ? "Error" : status === "healthy" ? "Healthy" : "Warning";
      const acctTag = card.account === "secondary" ? "Zernio #2" : "Zernio #1";
      const handle = card.username ? `@${String(card.username).replace(/^@/, "")}` : acctTag;
      const rawToken = String(card.tokenStatus || "unknown").toLowerCase();
      const tokenLabel =
        rawToken === "valid"
          ? "Token OK"
          : rawToken === "invalid"
            ? "Token Invalid"
            : rawToken === "expiring"
              ? "Token Expiring"
              : "Token Unknown";
      const tokenClass =
        rawToken === "valid" ? "is-valid" : rawToken === "invalid" ? "is-invalid" : "";

      const issues = Array.isArray(card.issues) ? card.issues : [];
      const recs = Array.isArray(card.recommendations) ? card.recommendations : [];
      const alertsHtml = issues.length
        ? `<ul class="health-alerts-list">${issues
            .slice(0, 3)
            .map((msg) => `<li class="health-alert-item">${escapeHtml(msg)}</li>`)
            .join("")}</ul>`
        : '<div class="health-rec-note">All posting &amp; analytics checks healthy.</div>';
      const recHtml = recs.length
        ? `<div class="health-rec-note">Action: ${escapeHtml(recs[0])}</div>`
        : "";

      return `
        <article class="health-card ${statusClass}" data-platform="${escapeHtml(plat)}">
          <div class="health-card-top">
            <span class="health-platform-name">${escapeHtml(formatPlatformName(plat))}</span>
            <span class="status-pill ${badgeClass}">${escapeHtml(statusLabel)}</span>
          </div>
          <div class="health-card-meta">
            <span>${escapeHtml(handle)} &middot; ${escapeHtml(acctTag)}</span>
            <span class="health-token-tag ${tokenClass}">${escapeHtml(tokenLabel)}</span>
          </div>
          ${alertsHtml}
          ${recHtml}
        </article>
      `;
    })
    .join("");
}

async function loadPlatformHealth(forceRefresh = false) {
  if (!el.platformHealthGrid) return;
  if (el.refreshPlatformHealthBtn) {
    el.refreshPlatformHealthBtn.disabled = true;
  }
  try {
    const data = await apiJson(`/api/platform-health?refresh=${forceRefresh ? "true" : "false"}`);
    renderPlatformHealth(data);
  } catch (err) {
    if (el.platformHealthSummary) {
      el.platformHealthSummary.textContent = "Health Check Error";
    }
    el.platformHealthGrid.innerHTML = `<div class="error-banner" style="grid-column: 1 / -1">Unable to load platform health: ${escapeHtml(err.message)}</div>`;
  } finally {
    if (el.refreshPlatformHealthBtn) {
      el.refreshPlatformHealthBtn.disabled = false;
    }
  }
}

async function loadQueue() {
  try {
    const { data: rawItems, response } = await _fetchJsonResponse("/api/queue?active_only=true&limit=500");
    const items = (rawItems || []).filter(
      (item) => item.status !== "published" && item.status !== "dry_run" && item.status !== "rejected",
    );
    const headerTotalRaw = Number(response.headers.get("X-Total-Count"));
    const totalCount =
      Number.isFinite(headerTotalRaw) && headerTotalRaw >= items.length ? headerTotalRaw : items.length;
    state.queueItems = items;
    el.queueCount.textContent =
      totalCount > items.length
        ? `${totalCount} items (showing top ${items.length})`
        : `${totalCount} ${totalCount === 1 ? "item" : "items"}`;
    updateForcePublishButton();

    if (!items.length) {
      el.queueTbody.innerHTML = '<tr><td colspan="8" class="empty-cell">No pending or active publish items.</td></tr>';
      return;
    }

    el.queueTbody.innerHTML = items
      .map((item, idx) => {
        const modeBadge = item.dry_run
          ? '<span class="pill pill-safe">DRY_RUN</span>'
          : '<span class="pill pill-live">LIVE</span>';
        const viralScore = Number.isFinite(Number(item.viral_score))
          ? Math.round(Number(item.viral_score))
          : 0;
        const scoreBadgeClass = viralScore >= 85 ? "score-pill score-high" : "score-pill";
        const durSeconds = Number(item.duration);
        const durChip =
          Number.isFinite(durSeconds) && durSeconds > 0
            ? `<span class="tag-chip neutral">${Math.round(durSeconds)}s</span>`
            : "";
        const priorityRow = `
          <div class="queue-priority-row">
            <span class="rank-chip">#${idx + 1}</span>
            <span class="${scoreBadgeClass}">${escapeHtml(viralScore)}/100 Viral</span>
            ${durChip}
          </div>
        `;
        const metaBits = [
          item.creator ? `@${escapeHtml(item.creator)}` : null,
          item.game ? escapeHtml(item.game) : null,
          item.platforms && item.platforms.length ? escapeHtml(item.platforms.join(", ")) : "default",
        ]
          .filter(Boolean)
          .join(" &middot; ");
        const tagsText = (item.tags || []).map((t) => `#${t.replace(/^#/, "")}`).join(" ");
        const safetyFlags = Array.isArray(item.safety_flags) ? item.safety_flags : [];
        const safetyFlagsHtml =
          safetyFlags.length > 0
            ? `<div class="safety-flags-row">${safetyFlags
                .map((flag) => `<span class="safety-flag-chip">${escapeHtml(flag)}</span>`)
                .join("")}</div>`
            : "";
        const platformChips = renderPlatformChips(item.platform_results);
        const detailBits = [];
        if (item.status === "needs_review" && !safetyFlags.length) {
          detailBits.push('<div class="mono text-warn">Awaiting manual safety review before publishing</div>');
        }
        if (item.external_post_id) {
          detailBits.push(`<div class="mono text-success">${escapeHtml(item.external_post_id)}</div>`);
        }
        if (item.last_error) {
          detailBits.push(`<div class="mono text-danger">${escapeHtml(item.last_error)}</div>`);
        }
        const schedIso = item.next_attempt_at || item.next_retry_at;
        if (schedIso) {
          detailBits.push(
            `<div class="mono text-info">Scheduled: ${escapeHtml(formatTimestamp(schedIso))} (${escapeHtml(formatCountdown(schedIso))})</div>`,
          );
        } else if (!detailBits.length && !safetyFlags.length) {
          detailBits.push('<span class="mono text-muted">ready</span>');
        }
        const detail = `${safetyFlagsHtml}${detailBits.join("")}${platformChips}`;

        const statusLabel = item.status === "needs_review" ? "NEEDS REVIEW" : item.status;
        const canRetry = item.status === "failed" || item.status === "retry" || item.status === "partial";
        const actionHtml =
          item.status === "needs_review"
            ? `<div class="review-actions">
                <button type="button" class="btn btn-approve btn-sm approve-btn" data-job-id="${escapeHtml(item.job_id)}">Approve</button>
                <button type="button" class="btn btn-reject btn-sm reject-btn" data-job-id="${escapeHtml(item.job_id)}">Reject</button>
              </div>`
            : canRetry
              ? `<button type="button" class="btn btn-ghost btn-sm retry-btn" data-job-id="${escapeHtml(item.job_id)}">Retry</button>`
              : '<span class="mono text-muted">-</span>';

        return `
          <tr>
            <td>
              ${priorityRow}
              <strong>${escapeHtml(item.clip_id)}</strong>
              <div class="mono text-muted">${escapeHtml(item.job_id)}</div>
            </td>
            <td>${metaBits || "-"}</td>
            <td>
              ${item.title ? `<div><strong>${escapeHtml(item.title)}</strong></div>` : ""}
              <div>${escapeHtml(item.description || item.caption)}</div>
              ${tagsText ? `<div class="mono text-accent">${escapeHtml(tagsText)}</div>` : ""}
            </td>
            <td>${modeBadge}</td>
            <td><span class="status-pill status-${escapeHtml(item.status)}">${escapeHtml(statusLabel)}</span></td>
            <td class="mono">${escapeHtml(item.attempts)} / ${escapeHtml(item.max_attempts)}</td>
            <td>${detail}</td>
            <td>${actionHtml}</td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    setFeedback(el.queueFeedback, `Failed to load queue: ${err.message}`, true);
    if (el.queueTbody && !(state.queueItems || []).length) {
      el.queueTbody.innerHTML = `<tr><td colspan="8" class="empty-cell">Unable to load publish queue: ${escapeHtml(err.message)}</td></tr>`;
    }
  }
}

function renderPublishedPlatformCell(info) {
  if (!info) {
    return '<span class="mono text-muted">-</span>';
  }
  const st = info.status || "published";
  const postId = info.platform_post_id || info.post_id || "";
  const postUrl = safeHttpUrl(info.platform_post_url);
  const idHtml = postUrl
    ? `<div><a class="platform-link" href="${escapeHtml(postUrl)}" target="_blank" rel="noopener noreferrer">${escapeHtml(postId || "View Post")}</a></div>`
    : postId
      ? `<div class="mono text-muted">${escapeHtml(postId)}</div>`
      : "";
  return `<span class="status-pill status-${escapeHtml(st)}">${escapeHtml(st)}</span>${idHtml}`;
}

async function loadPublishedCount() {
  try {
    const items = await apiJson("/api/published?include_dry_run=false");
    el.publishedNavBadge.textContent = String(items.length);
    el.publishedNavBadge.classList.toggle("hidden", items.length === 0);
  } catch {
    // Ignore nav badge fetch hiccups
  }
}

async function loadPublished() {
  const includeDryRun = Boolean(el.includeDryRunToggle && el.includeDryRunToggle.checked);
  try {
    const items = await apiJson(`/api/published?include_dry_run=${includeDryRun ? "true" : "false"}`);
    el.publishedCount.textContent = `${items.length} ${items.length === 1 ? "published" : "published"}`;

    if (!includeDryRun) {
      el.publishedNavBadge.textContent = String(items.length);
      el.publishedNavBadge.classList.toggle("hidden", items.length === 0);
    }

    if (!items.length) {
      el.publishedTbody.innerHTML =
        '<tr><td colspan="8" class="empty-cell">No published clips found for the current filter.</td></tr>';
      return;
    }

    el.publishedTbody.innerHTML = items
      .map((item) => {
        const pr = item.platform_results || {};
        const publishedWhen = formatTimestamp(item.published_at || item.updated_at);
        const modeBadge = item.dry_run
          ? '<span class="pill pill-safe">DRY_RUN</span>'
          : '<span class="pill pill-live">LIVE</span>';
        return `
          <tr>
            <td>
              <strong>${escapeHtml(item.title || item.clip_id)}</strong>
              <div class="mono">${escapeHtml(item.clip_id)}</div>
            </td>
            <td>
              ${item.creator ? `<div>@${escapeHtml(item.creator)}</div>` : ""}
              ${item.game ? `<div class="mono text-muted">${escapeHtml(item.game)}</div>` : ""}
              ${!item.creator && !item.game ? "-" : ""}
            </td>
            <td class="mono">${escapeHtml(publishedWhen)}</td>
            <td>${renderPublishedPlatformCell(pr.youtube)}</td>
            <td>${renderPublishedPlatformCell(pr.facebook)}</td>
            <td>${renderPublishedPlatformCell(pr.tiktok)}</td>
            <td>${renderPublishedPlatformCell(pr.instagram)}</td>
            <td>
              ${modeBadge}
              ${item.external_post_id ? `<div class="mono text-success" style="margin-top:4px">${escapeHtml(item.external_post_id)}</div>` : ""}
            </td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    if (el.publishedTbody) {
      el.publishedTbody.innerHTML = `<tr><td colspan="8" class="empty-cell">Unable to load published history: ${escapeHtml(err.message)}</td></tr>`;
    }
  }
}

function syncClipModeInput() {
  const isManual = el.clipModeSelect && el.clipModeSelect.value === "manual";
  el.maxClipsInput.disabled = !isManual;
}

if (el.clipModeSelect) {
  el.clipModeSelect.addEventListener("change", syncClipModeInput);
  syncClipModeInput();
}

function formatCompactNumber(value) {
  const num = Number(value || 0);
  if (!Number.isFinite(num)) return "0";
  if (Math.abs(num) >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`;
  if (Math.abs(num) >= 10_000) return `${(num / 1_000).toFixed(1)}K`;
  return num.toLocaleString();
}

function renderAnalyticsPlatformCell(info) {
  if (!info) {
    return '<span class="mono text-muted">-</span>';
  }
  const safePostUrl = safeHttpUrl(info.post_url);
  const viewsHtml = safePostUrl
    ? `<a class="platform-link stat-views" href="${escapeHtml(safePostUrl)}" target="_blank" rel="noopener noreferrer">${escapeHtml(formatCompactNumber(info.views))} views</a>`
    : `<span class="stat-views">${escapeHtml(formatCompactNumber(info.views))} views</span>`;
  return `
    <div class="stat-cell" title="Views: ${escapeHtml(info.views)} | Likes: ${escapeHtml(info.likes)} | Comments: ${escapeHtml(info.comments)} | Shares: ${escapeHtml(info.shares)}">
      ${viewsHtml}
      <span class="stat-sub">${escapeHtml(formatCompactNumber(info.likes))}L &middot; ${escapeHtml(formatCompactNumber(info.comments))}C &middot; ${escapeHtml(formatCompactNumber(info.shares))}S</span>
    </div>
  `;
}

function renderAnalytics(data) {
  if (!data) return;
  state.analyticsData = data;
  const tot = data.totals || {};

  el.analyticsMetaNote.textContent = `${data.from_date || ""} to ${data.to_date || ""} · ${data.cached ? "Cached (60s)" : "Live"}`;

  // Inline notices for 402 plan gaps, 429 rate limits, or 202 syncing
  const notices = [];
  for (const acct of Object.values(data.accounts || {})) {
    if (acct && (acct.analytics_unavailable || acct.rate_limited || acct.syncing) && acct.reason) {
      notices.push(
        `<div class="warning-banner"><strong>${escapeHtml(acct.label)}:</strong> ${escapeHtml(acct.reason)}</div>`,
      );
    }
  }
  el.analyticsNotices.innerHTML = notices.join("");
  el.analyticsNotices.classList.toggle("hidden", notices.length === 0);

  const topTitle = tot.top_clip ? tot.top_clip.title : "No data yet";
  const topViews = tot.top_clip ? `${formatCompactNumber(tot.top_clip.views)} views` : "-";
  el.analyticsKpiGrid.innerHTML = `
    <div class="kpi-card">
      <span class="kpi-label">Total Views</span>
      <span class="kpi-value">${escapeHtml(formatCompactNumber(tot.views))}</span>
      <span class="kpi-sub">${escapeHtml(tot.published_count || 0)} published post(s)</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Total Likes</span>
      <span class="kpi-value">${escapeHtml(formatCompactNumber(tot.likes))}</span>
      <span class="kpi-sub">${escapeHtml(Number(tot.likes || 0).toLocaleString())} reactions</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Total Comments</span>
      <span class="kpi-value">${escapeHtml(formatCompactNumber(tot.comments))}</span>
      <span class="kpi-sub">${escapeHtml(Number(tot.comments || 0).toLocaleString())} replies</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Total Shares</span>
      <span class="kpi-value">${escapeHtml(formatCompactNumber(tot.shares))}</span>
      <span class="kpi-sub">${escapeHtml(Number(tot.shares || 0).toLocaleString())} reposts</span>
    </div>
    <div class="kpi-card">
      <span class="kpi-label">Engagement Rate</span>
      <span class="kpi-value">${escapeHtml(Number(tot.engagement_rate || 0).toFixed(2))}%</span>
      <span class="kpi-sub">(Likes + Comments + Shares) / Views</span>
    </div>
    <div class="kpi-card kpi-highlight">
      <span class="kpi-label">Top Performing Clip</span>
      <span class="kpi-value" style="font-size:1.05rem">${escapeHtml(topTitle)}</span>
      <span class="kpi-sub">${escapeHtml(topViews)}</span>
    </div>
  `;

  const platOrder = ["youtube", "facebook", "tiktok", "instagram"];
  el.analyticsPlatformGrid.innerHTML = platOrder
    .map((plat) => {
      const p = (data.platforms && data.platforms[plat]) || {};
      const acctLabel = p.account === "secondary" ? "Zernio #2" : "Zernio #1";
      const statusBadge = p.analytics_unavailable
        ? '<span class="status-pill status-retry">Unavailable</span>'
        : `<span class="status-pill status-published">${escapeHtml(p.posts_count || 0)} posts</span>`;
      const body = p.analytics_unavailable
        ? `<div class="mono text-warn">${escapeHtml(p.unavailable_reason || "Analytics unavailable on this plan.")}</div>`
        : `
          <div class="plat-stats-grid">
            <div class="plat-stat"><span>Views</span><strong>${escapeHtml(formatCompactNumber(p.views))}</strong></div>
            <div class="plat-stat"><span>Likes</span><strong>${escapeHtml(formatCompactNumber(p.likes))}</strong></div>
            <div class="plat-stat"><span>Comments</span><strong>${escapeHtml(formatCompactNumber(p.comments))}</strong></div>
            <div class="plat-stat"><span>Shares</span><strong>${escapeHtml(formatCompactNumber(p.shares))}</strong></div>
          </div>
          <div class="mono text-accent">Engagement: ${escapeHtml(Number(p.engagement_rate || 0).toFixed(2))}%</div>
        `;
      return `
        <article class="platform-card">
          <div class="platform-card-head">
            <div>
              <div class="platform-title">${escapeHtml(plat)}</div>
              <div class="mono text-muted">${escapeHtml(acctLabel)}</div>
            </div>
            ${statusBadge}
          </div>
          ${body}
        </article>
      `;
    })
    .join("");

  renderAnalyticsTable();
}

function renderAnalyticsTable() {
  const data = state.analyticsData;
  const videos = [...((data && data.videos) || [])];
  const sortBy = el.analyticsSortSelect ? el.analyticsSortSelect.value : "views";

  videos.sort((a, b) => {
    const ta = a.totals || {};
    const tb = b.totals || {};
    if (sortBy === "likes") return (tb.likes || 0) - (ta.likes || 0);
    if (sortBy === "engagement") return (tb.engagement_rate || 0) - (ta.engagement_rate || 0);
    if (sortBy === "date") return String(b.published_at || "").localeCompare(String(a.published_at || ""));
    return (tb.views || 0) - (ta.views || 0);
  });

  el.analyticsVideoCount.textContent = `${videos.length} ${videos.length === 1 ? "video" : "videos"}`;
  if (!videos.length) {
    el.analyticsTbody.innerHTML =
      '<tr><td colspan="6" class="empty-cell">No analytics posts returned for this date range yet.</td></tr>';
    return;
  }

  el.analyticsTbody.innerHTML = videos
    .map((v) => {
      const plats = v.platforms || {};
      const tot = v.totals || {};
      const metaLine = [
        v.creator ? `@${v.creator}` : null,
        v.game || null,
        v.published_at ? formatTimestamp(v.published_at) : null,
      ]
        .filter(Boolean)
        .join(" · ");
      return `
        <tr>
          <td>
            <strong>${escapeHtml(v.title || v.clip_id || v.key)}</strong>
            ${v.clip_id ? `<div class="mono">${escapeHtml(v.clip_id)}</div>` : ""}
            ${metaLine ? `<div class="mono text-muted">${escapeHtml(metaLine)}</div>` : ""}
          </td>
          <td>${renderAnalyticsPlatformCell(plats.youtube)}</td>
          <td>${renderAnalyticsPlatformCell(plats.facebook)}</td>
          <td>${renderAnalyticsPlatformCell(plats.tiktok)}</td>
          <td>${renderAnalyticsPlatformCell(plats.instagram)}</td>
          <td>
            <div class="stat-cell">
              <span class="stat-views text-success">${escapeHtml(formatCompactNumber(tot.views))} views</span>
              <span class="stat-sub">${escapeHtml(formatCompactNumber(tot.likes))}L &middot; ${escapeHtml(formatCompactNumber(tot.comments))}C &middot; ${escapeHtml(formatCompactNumber(tot.shares))}S</span>
              <span class="stat-sub text-accent">${escapeHtml(Number(tot.engagement_rate || 0).toFixed(2))}% ER</span>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");
}

function renderBestTimes(data) {
  if (!data || !el.bestTimesChart) return;
  state.bestTimesData = data;
  const isActive = data.mode === "active";

  if (el.bestTimesModeBadge) {
    el.bestTimesModeBadge.textContent = isActive ? "Active" : "Learning";
    el.bestTimesModeBadge.className = `status-pill ${isActive ? "status-published" : "status-queued"}`;
  }
  if (el.bestTimesSamplesBadge) {
    el.bestTimesSamplesBadge.textContent = `${data.sample_count || 0} / ${data.min_samples ?? 12} samples`;
  }
  if (el.bestTimesModeNote) {
    if (!data.smart_scheduler_enabled) {
      el.bestTimesModeNote.textContent = " · Smart scheduler nudging paused by config";
    } else if (isActive) {
      el.bestTimesModeNote.textContent = " · Data-driven cross-platform peaks active";
    } else {
      el.bestTimesModeNote.textContent = " · Using cold-start peak windows (11–15 & 18–23) while collecting samples";
    }
  }

  const rows = Array.isArray(data.hourly_breakdown) ? data.hourly_breakdown : [];
  const byHour = new Map(rows.map((r) => [Number(r.hour), r]));
  const topHours = Array.isArray(data.top_hours) ? data.top_hours : [];

  if (el.bestTimesSummary) {
    const chips = topHours
      .map((h) => {
        const entry = byHour.get(Number(h));
        const hourLabel = `${String(h).padStart(2, "0")}:00`;
        const metricLabel =
          entry && entry.posts_count > 0
            ? `${Number(entry.normalized_score || 0).toFixed(2)}x (${formatCompactNumber(entry.avg_views)} avg)`
            : "Peak Window";
        return `<span class="peak-chip"><strong>${escapeHtml(hourLabel)}</strong> <span>${escapeHtml(metricLabel)}</span></span>`;
      })
      .join("");
    el.bestTimesSummary.innerHTML = `<span class="peak-summary-label">${isActive ? "Top Peak Hours:" : "Target Windows:"}</span>${chips}`;
  }

  if (!rows.length) {
    el.bestTimesChart.innerHTML = '<div class="empty-state">No hourly breakdown available yet.</div>';
    return;
  }

  const maxScore = Math.max(0.01, ...rows.map((r) => Number(r.normalized_score || 0)));
  const maxViews = Math.max(1, ...rows.map((r) => Number(r.avg_views || 0)));
  const useScoreScale = rows.some((r) => Number(r.normalized_score || 0) > 0);

  el.bestTimesChart.innerHTML = rows
    .map((row) => {
      const val = useScoreScale ? Number(row.normalized_score || 0) : Number(row.avg_views || 0);
      const scaleMax = useScoreScale ? maxScore : maxViews;
      const hasPosts = Number(row.posts_count || 0) > 0;
      const pct = hasPosts ? Math.max(8, Math.round((val / scaleMax) * 100)) : row.is_optimal ? 12 : 4;
      const platBits = Object.entries(row.platform_breakdown || {})
        .map(([p, info]) => `${p.toUpperCase()}: ${formatCompactNumber(info.avg_views)} (${Number(info.normalized_score || 0).toFixed(2)}x)`)
        .join(" | ");
      const tip = `${row.label} — Score: ${Number(row.normalized_score || 0).toFixed(2)}x · Avg Views: ${formatCompactNumber(row.avg_views)} · Clips: ${row.posts_count}${platBits ? ` · ${platBits}` : ""}`;
      const barClasses = ["bt-bar-fill"];
      if (row.is_optimal) barClasses.push("is-optimal");
      if (hasPosts) barClasses.push("has-data");
      const scoreBadge = hasPosts ? `${Number(row.normalized_score || 0).toFixed(1)}x` : "";
      const tickLabel = String(row.hour).padStart(2, "0");
      return `
        <div class="bt-bar-col" title="${escapeHtml(tip)}">
          <div class="bt-bar-val">${escapeHtml(scoreBadge)}</div>
          <div class="bt-bar-track">
            <div class="${barClasses.join(" ")}" style="height:${pct}%"></div>
          </div>
          <div class="bt-hour-label${row.is_optimal ? " is-optimal" : ""}">${escapeHtml(tickLabel)}</div>
        </div>
      `;
    })
    .join("");
}

async function loadBestTimes(forceRefresh = false) {
  const days = el.analyticsDaysSelect ? Number(el.analyticsDaysSelect.value) || 30 : 30;
  try {
    const data = await apiJson(
      `/api/analytics/best-times?days=${encodeURIComponent(days)}&refresh=${forceRefresh ? "true" : "false"}`,
    );
    renderBestTimes(data);
  } catch {
    if (el.bestTimesChart) {
      el.bestTimesChart.innerHTML = '<div class="empty-state">Unable to load optimal posting hours right now.</div>';
    }
  }
}

async function loadAnalytics(forceRefresh = false) {
  const days = el.analyticsDaysSelect ? Number(el.analyticsDaysSelect.value) || 30 : 30;
  el.refreshAnalyticsBtn.disabled = true;
  try {
    const data = await apiJson(
      `/api/analytics?days=${encodeURIComponent(days)}&refresh=${forceRefresh ? "true" : "false"}`,
    );
    renderAnalytics(data);
    await loadBestTimes(false);
  } catch (err) {
    el.analyticsNotices.innerHTML = `<div class="error-banner">Failed to load analytics: ${escapeHtml(err.message)}</div>`;
    el.analyticsNotices.classList.remove("hidden");
    await loadBestTimes(false);
  } finally {
    el.refreshAnalyticsBtn.disabled = false;
  }
}

el.navDashboard.addEventListener("click", (event) => {
  event.preventDefault();
  setRoute("dashboard", true);
});

if (el.navShorts) {
  el.navShorts.addEventListener("click", (event) => {
    event.preventDefault();
    setRoute("shorts", true);
  });
}

el.navPublished.addEventListener("click", (event) => {
  event.preventDefault();
  setRoute("published", true);
});

el.navAnalytics.addEventListener("click", (event) => {
  event.preventDefault();
  setRoute("analytics", true);
});

window.addEventListener("popstate", () => {
  setRoute(getRouteFromPath(window.location.pathname), false);
});

el.analyticsDaysSelect.addEventListener("change", () => {
  loadAnalytics(false).catch(() => {});
});

el.analyticsSortSelect.addEventListener("change", () => {
  renderAnalyticsTable();
});

el.refreshAnalyticsBtn.addEventListener("click", () => {
  loadAnalytics(true).catch(() => {});
});

el.analyticsAutoRefreshToggle.addEventListener("change", () => {
  if (el.analyticsAutoRefreshToggle.checked) {
    if (!state.analyticsAutoTimer) {
      state.analyticsAutoTimer = setInterval(() => {
        if (state.route === "analytics") {
          loadAnalytics(false).catch(() => {});
        }
      }, 60000);
    }
  } else if (state.analyticsAutoTimer) {
    clearInterval(state.analyticsAutoTimer);
    state.analyticsAutoTimer = null;
  }
});

el.jobForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const urls = el.sourceInput.value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (!urls.length) {
    setFeedback(el.formFeedback, "Please provide at least one video URL or local path.", true);
    return;
  }

  const isManual = el.clipModeSelect && el.clipModeSelect.value === "manual";
  const maxClipsValue = isManual ? Math.max(1, Math.min(100, Number(el.maxClipsInput.value) || 5)) : null;

  el.submitJobBtn.disabled = true;
  setFeedback(el.formFeedback, `Queuing ${urls.length} sequential link(s)...`);

  try {
    const queued = await apiJson("/api/source-queue", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        urls,
        max_clips: maxClipsValue,
        dry_run: el.dryRunToggle.checked,
        prefer_qsv: el.preferQsvToggle.checked,
      }),
    });
    el.sourceInput.value = "";
    setFeedback(
      el.formFeedback,
      `Added ${queued.length} link(s) to FIFO Link Queue (${el.dryRunToggle.checked ? "DRY_RUN" : "LIVE"}).`,
    );
    await Promise.all([
      loadSourceQueue(),
      loadJobs(),
      state.route === "shorts" ? loadClips() : loadShortsCount(),
      loadQueue(),
    ]);
  } catch (err) {
    setFeedback(el.formFeedback, `Submission failed: ${err.message}`, true);
  } finally {
    el.submitJobBtn.disabled = false;
  }
});

el.fileUploadInput.addEventListener("change", async (event) => {
  const file = event.target.files && event.target.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);
  setFeedback(el.formFeedback, `Uploading ${file.name}...`);

  try {
    const uploaded = await apiJson("/api/upload", {
      method: "POST",
      body: formData,
    });
    const current = el.sourceInput.value.trim();
    el.sourceInput.value = current ? `${current}\n${uploaded.source}` : uploaded.source;
    setFeedback(el.formFeedback, `Uploaded ${file.name}. Ready to queue & generate clips.`);
  } catch (err) {
    setFeedback(el.formFeedback, `Upload failed: ${err.message}`, true);
  } finally {
    el.fileUploadInput.value = "";
  }
});

function selectJobById(jobId, { scrollToMonitor = false } = {}) {
  if (!jobId) return;
  state.activeJobId = jobId;
  if (el.jobSelect) {
    el.jobSelect.value = jobId;
  }
  renderSourceQueue();
  const active = state.jobs.find((j) => j.job_id === jobId);
  if (active) {
    renderActiveJob(active);
  } else {
    loadJobs().catch(() => {});
  }
  if (scrollToMonitor && el.jobMonitor) {
    el.jobMonitor.classList.remove("hidden");
    el.jobMonitor.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

el.sourceQueueList.addEventListener("click", (event) => {
  const row = event.target.closest(".source-queue-row[data-job-id]");
  if (!row) return;
  selectJobById(row.getAttribute("data-job-id"), { scrollToMonitor: true });
});

el.sourceQueueList.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" && event.key !== " ") return;
  const row = event.target.closest(".source-queue-row[data-job-id]");
  if (!row) return;
  event.preventDefault();
  selectJobById(row.getAttribute("data-job-id"), { scrollToMonitor: true });
});

if (el.clearFinishedSourcesBtn) {
  el.clearFinishedSourcesBtn.addEventListener("click", async () => {
    el.clearFinishedSourcesBtn.disabled = true;
    try {
      const result = await apiJson("/api/source-queue/clear-finished", { method: "POST" });
      await loadSourceQueue();
      const cleared = Number(result && result.cleared ? result.cleared : 0);
      setFeedback(
        el.formFeedback,
        cleared > 0
          ? `Cleared ${cleared} finished ${cleared === 1 ? "entry" : "entries"} from Input Link Queue.`
          : "No finished entries to clear.",
      );
    } catch (err) {
      setFeedback(el.formFeedback, `Failed to clear finished queue entries: ${err.message}`, true);
    } finally {
      renderSourceQueue();
    }
  });
}

el.jobSelect.addEventListener("change", () => {
  selectJobById(el.jobSelect.value, { scrollToMonitor: false });
});

if (el.refreshClipsBtn) {
  el.refreshClipsBtn.addEventListener("click", () => {
    loadClips({ forceRender: true }).catch((err) =>
      setFeedback(el.clipsFeedback, `Failed to load clips: ${err.message}`, true),
    );
  });
}

el.refreshQueueBtn.addEventListener("click", () => {
  Promise.all([loadQueue(), loadPublisherState()]).catch((err) =>
    setFeedback(el.queueFeedback, err.message, true),
  );
});

el.processQueueBtn.addEventListener("click", async () => {
  el.processQueueBtn.disabled = true;
  setFeedback(el.queueFeedback, "Publishing next due clip (1-by-1)...");
  try {
    const result = await apiJson("/api/queue/process", { method: "POST" });
    setFeedback(
      el.queueFeedback,
      `Processed ${result.count} clip(s) (${result.dry_run ? "DRY_RUN" : "LIVE"}).`,
    );
    await Promise.all([
      loadQueue(),
      state.route === "shorts" ? loadClips() : loadShortsCount(),
      loadPublisherState(),
      loadPublishedCount(),
      loadPlatformHealth(false),
    ]);
  } catch (err) {
    setFeedback(el.queueFeedback, `Queue processing failed: ${err.message}`, true);
  } finally {
    el.processQueueBtn.disabled = false;
  }
});

if (el.forcePublishBtn) {
  el.forcePublishBtn.addEventListener("click", async () => {
    el.forcePublishBtn.disabled = true;
    el.forcePublishBtn.textContent = "Force Publishing...";
    setFeedback(el.queueFeedback, "Forcing next queued clip publish (1-by-1 across platforms)...");
    let refreshedAfter = false;
    try {
      const result = await apiJson("/api/queue/force-publish-next", { method: "POST" });
      if (result && result.state) {
        state.publisherState = result.state;
        renderPublisherState();
      }
      await Promise.all([
        loadQueue(),
        state.route === "shorts" ? loadClips() : loadShortsCount(),
        loadPublisherState(),
        loadPublishedCount(),
        loadPlatformHealth(false),
      ]);
      refreshedAfter = true;
      const paused = Boolean(result && result.state && result.state.publish_paused);
      const firstItem = result && result.processed && result.processed[0];
      if (paused) {
        const reason = result.state.pause_reason || "Platform quota limit reached";
        setFeedback(
          el.queueFeedback,
          `Platform stopped upload (${reason}) — clip kept safely in queue and publishing paused.`,
          true,
        );
      } else if (
        firstItem &&
        (firstItem.status === "retry" || firstItem.status === "partial" || firstItem.status === "failed")
      ) {
        setFeedback(
          el.queueFeedback,
          `Clip ${firstItem.clip_id} status is '${firstItem.status}' (${firstItem.last_error || "see details"}) and remains in queue.`,
          true,
        );
      } else {
        let nextMsg = "";
        if (result && result.state && result.state.next_scheduled_at) {
          nextMsg = result.state.daily_cap_reached
            ? ` Daily cap reached — next clip scheduled ${formatCountdown(result.state.next_scheduled_at)}.`
            : ` Next clip scheduled ${formatCountdown(result.state.next_scheduled_at)} (30–120m window).`;
        }
        setFeedback(
          el.queueFeedback,
          `Force published ${result.count} clip(s) (${result.dry_run ? "DRY_RUN" : "LIVE"}).${nextMsg}`,
        );
      }
    } catch (err) {
      setFeedback(el.queueFeedback, `Force publish failed: ${err.message}`, true);
    } finally {
      el.forcePublishBtn.textContent = "Force Publish Next";
      if (!refreshedAfter) {
        await Promise.all([loadQueue(), loadPublisherState()]).catch(() => {});
      }
      updateForcePublishButton();
    }
  });
}

if (el.resetAdaptiveCapBtn) {
  el.resetAdaptiveCapBtn.addEventListener("click", async () => {
    el.resetAdaptiveCapBtn.disabled = true;
    try {
      state.publisherState = await apiJson("/api/queue/reset-adaptive-cap", { method: "POST" });
      renderPublisherState();
      await Promise.all([loadQueue(), loadPublisherState()]);
      const capVal = state.publisherState ? state.publisherState.effective_daily_cap : 14;
      setFeedback(el.queueFeedback, `Adaptive daily cap restored to ${capVal}/day.`);
    } catch (err) {
      setFeedback(el.queueFeedback, `Failed to reset adaptive cap: ${err.message}`, true);
    } finally {
      el.resetAdaptiveCapBtn.disabled = false;
    }
  });
}

el.resumePublishingBtn.addEventListener("click", async () => {
  el.resumePublishingBtn.disabled = true;
  try {
    state.publisherState = await apiJson("/api/queue/resume", { method: "POST" });
    renderPublisherState();
    setFeedback(el.queueFeedback, "Publishing resumed — halted clip ready for next publish cycle.");
    await Promise.all([loadQueue(), loadPlatformHealth(false)]);
  } catch (err) {
    setFeedback(el.queueFeedback, `Failed to resume publishing: ${err.message}`, true);
  } finally {
    el.resumePublishingBtn.disabled = false;
  }
});

el.queueTbody.addEventListener("click", async (event) => {
  const approveBtn = event.target.closest(".approve-btn");
  if (approveBtn) {
    const jobId = approveBtn.getAttribute("data-job-id");
    approveBtn.disabled = true;
    try {
      await apiJson(`/api/queue/${encodeURIComponent(jobId)}/approve`, { method: "POST" });
      setFeedback(el.queueFeedback, `Approved ${jobId} for publishing.`);
      await Promise.all([
        loadQueue(),
        state.route === "shorts" ? loadClips() : loadShortsCount(),
        loadPublisherState(),
        loadPlatformHealth(false),
      ]);
    } catch (err) {
      setFeedback(el.queueFeedback, `Approve failed: ${err.message}`, true);
      approveBtn.disabled = false;
    }
    return;
  }

  const rejectBtn = event.target.closest(".reject-btn");
  if (rejectBtn) {
    const jobId = rejectBtn.getAttribute("data-job-id");
    rejectBtn.disabled = true;
    try {
      await apiJson(`/api/queue/${encodeURIComponent(jobId)}/reject`, { method: "POST" });
      setFeedback(el.queueFeedback, `Rejected ${jobId} and removed local clip media.`);
      await Promise.all([
        loadQueue(),
        state.route === "shorts" ? loadClips() : loadShortsCount(),
        loadPublisherState(),
        loadPlatformHealth(false),
      ]);
    } catch (err) {
      setFeedback(el.queueFeedback, `Reject failed: ${err.message}`, true);
      rejectBtn.disabled = false;
    }
    return;
  }

  const btn = event.target.closest(".retry-btn");
  if (!btn) return;
  const jobId = btn.getAttribute("data-job-id");
  btn.disabled = true;
  try {
    await apiJson(`/api/queue/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
    setFeedback(el.queueFeedback, `Re-queued ${jobId} for retry.`);
    await Promise.all([loadQueue(), loadPublisherState(), loadPlatformHealth(false)]);
  } catch (err) {
    setFeedback(el.queueFeedback, `Retry failed: ${err.message}`, true);
    btn.disabled = false;
  }
});

if (el.refreshPlatformHealthBtn) {
  el.refreshPlatformHealthBtn.addEventListener("click", () => {
    loadPlatformHealth(true).catch(() => {});
  });
}

el.includeDryRunToggle.addEventListener("change", () => {
  loadPublished().catch(() => {});
});

el.refreshPublishedBtn.addEventListener("click", () => {
  loadPublished().catch(() => {});
});

async function init() {
  setRoute(state.route, false, { load: false });
  const initialLoads = [
    loadStatus(),
    loadPlatformHealth(false),
    loadSourceQueue(),
    loadJobs(),
    loadQueue(),
    loadPublisherState(),
    loadPublishedCount(),
    state.route === "shorts" ? loadClips() : loadShortsCount(),
  ];
  if (state.route === "published") {
    initialLoads.push(loadPublished());
  } else if (state.route === "analytics") {
    initialLoads.push(loadAnalytics(false));
  }
  await Promise.allSettled(initialLoads);

  state.countdownTimer = setInterval(renderPublisherState, 1000);
  state.idleTimer = setInterval(() => {
    loadPublisherState().catch(() => {});
    loadQueue().catch(() => {});
    loadPublishedCount().catch(() => {});
    loadPlatformHealth(false).catch(() => {});
    if (state.route === "shorts") {
      loadClips().catch(() => {});
    } else {
      loadShortsCount().catch(() => {});
    }
    if (state.route === "published") {
      loadPublished().catch(() => {});
    }
  }, 15000);
}

init();
