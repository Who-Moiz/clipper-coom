"""Face detection and layout framing analysis for split-screen vs full-screen 9:16 crops."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from app.models import FramingBox, FramingDecision

logger = logging.getLogger(__name__)

TOP_PANEL_ASPECT = 1080.0 / 680.0


@dataclass
class _RawDetection:
    x: float
    y: float
    width: float
    height: float
    confidence: float


@dataclass
class _SampleFrameResult:
    timestamp: float
    mode: str
    box: FramingBox | None
    confidence: float
    center_x: float | None = None
    center_y: float | None = None


class _FaceDetectorBackend:
    """Wrapper selecting MediaPipe when available, falling back cleanly to OpenCV Haar Cascade."""

    def __init__(self, prefer_mediapipe: bool = True, mediapipe_model_path: Path | None = None) -> None:
        self.backend_name = "opencv_haar"
        self._mp_detector: Any = None
        self._mp_mode: str | None = None
        self._haar_primary: cv2.CascadeClassifier | None = None
        self._haar_secondary: cv2.CascadeClassifier | None = None

        if prefer_mediapipe and self._try_init_mediapipe(mediapipe_model_path):
            return

        self._init_opencv_haar()

    def _try_init_mediapipe(self, mediapipe_model_path: Path | None) -> bool:
        try:
            import mediapipe as mp  # type: ignore[import-not-found]
        except Exception as exc:
            logger.info("MediaPipe unavailable (%s); falling back to OpenCV Haar Cascade.", exc)
            return False

        solutions = getattr(mp, "solutions", None)
        face_detection_mod = getattr(solutions, "face_detection", None) if solutions is not None else None
        if face_detection_mod is not None:
            try:
                self._mp_detector = face_detection_mod.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=0.45,
                )
                self._mp_mode = "solutions"
                self.backend_name = "mediapipe_solutions"
                logger.info("Face detector initialized using backend: %s", self.backend_name)
                return True
            except Exception as exc:
                logger.warning("MediaPipe solutions FaceDetection init failed (%s); falling back to OpenCV.", exc)

        if mediapipe_model_path is not None and Path(mediapipe_model_path).is_file():
            try:
                from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
                from mediapipe.tasks.python import vision as mp_vision  # type: ignore[import-not-found]

                options = mp_vision.FaceDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(mediapipe_model_path)),
                    min_detection_confidence=0.45,
                )
                self._mp_detector = mp_vision.FaceDetector.create_from_options(options)
                self._mp_mode = "tasks"
                self.backend_name = "mediapipe_tasks"
                logger.info("Face detector initialized using backend: %s", self.backend_name)
                return True
            except Exception as exc:
                logger.warning("MediaPipe tasks FaceDetector init failed (%s); falling back to OpenCV.", exc)

        logger.info(
            "MediaPipe %s has no active solutions API or bundled FaceDetector model; falling back to OpenCV Haar.",
            getattr(mp, "__version__", "unknown"),
        )
        return False

    def _init_opencv_haar(self) -> None:
        haar_dir = Path(cv2.data.haarcascades)
        primary_xml = haar_dir / "haarcascade_frontalface_default.xml"
        secondary_xml = haar_dir / "haarcascade_frontalface_alt2.xml"

        self._haar_primary = cv2.CascadeClassifier(str(primary_xml))
        if self._haar_primary.empty():
            raise RuntimeError(f"Failed to load OpenCV Haar cascade from {primary_xml}")

        if secondary_xml.is_file():
            alt = cv2.CascadeClassifier(str(secondary_xml))
            if not alt.empty():
                self._haar_secondary = alt

        self.backend_name = "opencv_haar"
        logger.info("Face detector initialized using backend: %s (%s)", self.backend_name, primary_xml.name)

    def detect(self, bgr_frame: Any) -> list[_RawDetection]:
        """Detect faces in a BGR frame and return pixel-space detections."""
        height, width = bgr_frame.shape[:2]
        if self._mp_detector is not None:
            try:
                detections = self._detect_mediapipe(bgr_frame, width, height)
                return detections
            except Exception as exc:
                logger.warning("MediaPipe inference failed (%s); switching to OpenCV Haar fallback.", exc)
                self._mp_detector = None
                self._init_opencv_haar()

        return self._detect_haar(bgr_frame, width, height)

    def _detect_mediapipe(self, bgr_frame: Any, width: int, height: int) -> list[_RawDetection]:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        results: list[_RawDetection] = []

        if self._mp_mode == "solutions":
            output = self._mp_detector.process(rgb)
            for det in output.detections or []:
                rel = det.location_data.relative_bounding_box
                score = float(det.score[0]) if det.score else 0.75
                results.append(
                    _RawDetection(
                        x=max(0.0, rel.xmin * width),
                        y=max(0.0, rel.ymin * height),
                        width=max(2.0, rel.width * width),
                        height=max(2.0, rel.height * height),
                        confidence=score,
                    )
                )
        elif self._mp_mode == "tasks":
            import mediapipe as mp  # type: ignore[import-not-found]

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            output = self._mp_detector.detect(mp_image)
            for det in output.detections or []:
                bbox = det.bounding_box
                score = float(det.categories[0].score) if det.categories else 0.75
                results.append(
                    _RawDetection(
                        x=max(0.0, float(bbox.origin_x)),
                        y=max(0.0, float(bbox.origin_y)),
                        width=max(2.0, float(bbox.width)),
                        height=max(2.0, float(bbox.height)),
                        confidence=score,
                    )
                )
        return results

    def _detect_haar(self, bgr_frame: Any, width: int, height: int) -> list[_RawDetection]:
        assert self._haar_primary is not None
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        min_dim = max(32, int(min(width, height) * 0.05))
        faces = self._haar_primary.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(min_dim, min_dim),
        )
        if len(faces) == 0 and self._haar_secondary is not None:
            faces = self._haar_secondary.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(min_dim, min_dim),
            )

        results: list[_RawDetection] = []
        for x, y, w, h in faces:
            results.append(
                _RawDetection(
                    x=float(x),
                    y=float(y),
                    width=float(w),
                    height=float(h),
                    confidence=0.85,
                )
            )
        return results

    def close(self) -> None:
        if self._mp_detector is not None and hasattr(self._mp_detector, "close"):
            try:
                self._mp_detector.close()
            except Exception:
                pass


def _make_even_box(x: float, y: float, w: float, h: float, max_w: int, max_h: int) -> FramingBox:
    """Clamp bounding box to frame bounds and snap all coordinates to even integers >= 2."""
    max_even_w = max(2, (max_w // 2) * 2)
    max_even_h = max(2, (max_h // 2) * 2)

    ew = max(2, min(max_even_w, int(round(w / 2.0)) * 2))
    eh = max(2, min(max_even_h, int(round(h / 2.0)) * 2))

    ex = int(round(x / 2.0)) * 2
    ey = int(round(y / 2.0)) * 2

    ex = max(0, min(ex, max_even_w - ew))
    ey = max(0, min(ey, max_even_h - eh))
    return FramingBox(x=ex, y=ey, width=ew, height=eh)


def _select_primary_face(
    detections: list[_RawDetection],
    prev_center: tuple[float, float] | None,
) -> _RawDetection | None:
    if not detections:
        return None
    if len(detections) == 1 or prev_center is None:
        return max(detections, key=lambda d: (d.width * d.height) * max(d.confidence, 0.1))

    px, py = prev_center

    def score(det: _RawDetection) -> float:
        cx = det.x + det.width / 2.0
        cy = det.y + det.height / 2.0
        dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        area = det.width * det.height
        return (area * max(det.confidence, 0.1)) / (1.0 + dist * 0.01)

    return max(detections, key=score)


def _classify_detection(
    det: _RawDetection,
    frame_w: int,
    frame_h: int,
) -> tuple[str, tuple[float, float, float, float]]:
    """Classify a detected face into split_screen (webcam box) vs full_screen (speaker)."""
    cx = det.x + det.width / 2.0
    cy = det.y + det.height / 2.0
    frame_area = float(frame_w * frame_h)
    face_area_ratio = (det.width * det.height) / frame_area

    # Expand face into a natural webcam panel crop matching top-panel 1080x680 proportions.
    box_h = max(det.height * 2.2, det.width * 1.65)
    box_w = box_h * TOP_PANEL_ASPECT
    if box_w > frame_w:
        box_w = float(frame_w)
        box_h = min(float(frame_h), box_w / TOP_PANEL_ASPECT)
    if box_h > frame_h:
        box_h = float(frame_h)
        box_w = min(float(frame_w), box_h * TOP_PANEL_ASPECT)

    expanded_area_ratio = (box_w * box_h) / frame_area
    near_side = (cx < 0.34 * frame_w) or (cx > 0.66 * frame_w)
    near_vertical_edge = (cy < 0.22 * frame_h) or (cy > 0.78 * frame_h)
    is_corner_or_edge = near_side or near_vertical_edge

    centered_speaker = (
        (0.34 * frame_w <= cx <= 0.66 * frame_w)
        and (0.22 * frame_h <= cy <= 0.76 * frame_h)
        and (det.height >= 0.16 * frame_h or face_area_ratio >= 0.025)
    )

    if (is_corner_or_edge and face_area_ratio < 0.14 and expanded_area_ratio < 0.28) or (
        expanded_area_ratio < 0.18 and not centered_speaker
    ):
        mode = "split_screen"
        # Shift vertical center slightly lower so head + shoulders sit comfortably in top panel.
        box_x = cx - box_w / 2.0
        box_y = (cy + 0.08 * det.height) - box_h / 2.0
        return mode, (box_x, box_y, box_w, box_h)

    mode = "full_screen"
    pad_w = max(det.width * 1.6, det.height * 1.3)
    pad_h = max(det.height * 1.8, det.width * 1.5)
    return mode, (cx - pad_w / 2.0, cy - pad_h / 2.0, pad_w, pad_h)


def _fill_short_gaps(samples: list[_SampleFrameResult], max_gap: int = 2) -> list[_SampleFrameResult]:
    """Interpolate brief missed-face frames between matching neighboring detections."""
    filled = list(samples)
    n = len(filled)
    i = 0
    while i < n:
        if filled[i].box is not None:
            i += 1
            continue
        gap_start = i
        while i < n and filled[i].box is None:
            i += 1
        gap_end = i
        gap_len = gap_end - gap_start
        if gap_len <= max_gap:
            prev_sample = filled[gap_start - 1] if gap_start > 0 else None
            next_sample = filled[gap_end] if gap_end < n else None
            donor = None
            if (
                prev_sample is not None
                and prev_sample.box is not None
                and next_sample is not None
                and next_sample.box is not None
                and prev_sample.mode == next_sample.mode
            ):
                donor = prev_sample
            elif prev_sample is not None and prev_sample.box is not None and gap_end == n:
                donor = prev_sample
            elif next_sample is not None and next_sample.box is not None and gap_start == 0:
                donor = next_sample

            if donor is not None:
                for k in range(gap_start, gap_end):
                    filled[k] = _SampleFrameResult(
                        timestamp=filled[k].timestamp,
                        mode=donor.mode,
                        box=donor.box,
                        confidence=donor.confidence * 0.9,
                        center_x=donor.center_x,
                        center_y=donor.center_y,
                    )
    return filled


def _smooth_samples(
    samples: list[_SampleFrameResult],
    frame_w: int,
    frame_h: int,
    alpha: float = 0.35,
    deadzone_ratio: float = 0.025,
) -> list[_SampleFrameResult]:
    """Apply EMA + deadzone smoothing across consecutive same-mode face boxes."""
    if not samples:
        return []

    smoothed: list[_SampleFrameResult] = []
    prev_state: tuple[str, float, float, float, float] | None = None
    deadzone_x = frame_w * deadzone_ratio
    deadzone_y = frame_h * deadzone_ratio

    for sample in samples:
        if sample.box is None:
            smoothed.append(sample)
            prev_state = None
            continue

        cur_x = float(sample.box.x)
        cur_y = float(sample.box.y)
        cur_w = float(sample.box.width)
        cur_h = float(sample.box.height)

        if prev_state is not None and prev_state[0] == sample.mode:
            _, px, py, pw, ph = prev_state
            if (
                abs(cur_x - px) < deadzone_x
                and abs(cur_y - py) < deadzone_y
                and abs(cur_w - pw) < deadzone_x
                and abs(cur_h - ph) < deadzone_y
            ):
                sx, sy, sw, sh = px, py, pw, ph
            else:
                sx = alpha * cur_x + (1.0 - alpha) * px
                sy = alpha * cur_y + (1.0 - alpha) * py
                sw = alpha * cur_w + (1.0 - alpha) * pw
                sh = alpha * cur_h + (1.0 - alpha) * ph
        else:
            sx, sy, sw, sh = cur_x, cur_y, cur_w, cur_h

        prev_state = (sample.mode, sx, sy, sw, sh)
        even_box = _make_even_box(sx, sy, sw, sh, frame_w, frame_h)
        smoothed.append(
            _SampleFrameResult(
                timestamp=sample.timestamp,
                mode=sample.mode,
                box=even_box,
                confidence=sample.confidence,
                center_x=even_box.x + even_box.width / 2.0,
                center_y=even_box.y + even_box.height / 2.0,
            )
        )
    return smoothed


def _boxes_close(a: FramingBox | None, b: FramingBox | None, tolerance: int = 12) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return (
        abs(a.x - b.x) <= tolerance
        and abs(a.y - b.y) <= tolerance
        and abs(a.width - b.width) <= tolerance
        and abs(a.height - b.height) <= tolerance
    )


def _merge_decisions(
    samples: list[_SampleFrameResult],
    total_duration: float,
) -> list[FramingDecision]:
    """Merge consecutive compatible sample frames into contiguous FramingDecision spans."""
    if not samples:
        return [
            FramingDecision(
                start=0.0,
                end=round(max(total_duration, 0.1), 3),
                mode="full_screen",
                face_box=None,
                confidence=0.0,
            )
        ]

    # Stabilize clip-wide mode if an isolated single sample disagrees with overwhelming majority.
    split_count = sum(1 for s in samples if s.mode == "split_screen")
    if len(samples) >= 3 and split_count >= len(samples) * 0.6:
        donor_box = next((s.box for s in samples if s.mode == "split_screen" and s.box is not None), None)
        donor_conf = next((s.confidence for s in samples if s.mode == "split_screen"), 0.8)
        for idx, s in enumerate(samples):
            if s.mode != "split_screen" and donor_box is not None:
                samples[idx] = _SampleFrameResult(
                    timestamp=s.timestamp,
                    mode="split_screen",
                    box=donor_box,
                    confidence=donor_conf * 0.85,
                    center_x=donor_box.x + donor_box.width / 2.0,
                    center_y=donor_box.y + donor_box.height / 2.0,
                )

    groups: list[list[_SampleFrameResult]] = [[samples[0]]]
    for sample in samples[1:]:
        current_group = groups[-1]
        anchor = current_group[0]
        if sample.mode == anchor.mode and _boxes_close(sample.box, anchor.box, tolerance=16):
            current_group.append(sample)
        else:
            groups.append([sample])

    decisions: list[FramingDecision] = []
    for idx, group in enumerate(groups):
        span_start = 0.0 if idx == 0 else round(group[0].timestamp, 3)
        if idx + 1 < len(groups):
            span_end = round(groups[idx + 1][0].timestamp, 3)
        else:
            span_end = round(max(total_duration, span_start + 0.1), 3)

        if span_end <= span_start:
            span_end = round(span_start + 0.1, 3)

        avg_conf = sum(item.confidence for item in group) / len(group)
        mid_box = group[len(group) // 2].box
        decisions.append(
            FramingDecision(
                start=span_start,
                end=span_end,
                mode=group[0].mode,  # type: ignore[arg-type]
                face_box=mid_box,
                confidence=round(min(1.0, max(0.0, avg_conf)), 4),
            )
        )
    return decisions


def analyze_framing(
    video_path: Path | str,
    sample_fps: float = 1.0,
    *,
    prefer_mediapipe: bool = True,
    mediapipe_model_path: Path | None = None,
) -> list[FramingDecision]:
    """Sample a video at `sample_fps` and emit smoothed split_screen/full_screen FramingDecisions."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if sample_fps <= 0:
        raise ValueError("sample_fps must be > 0")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video with OpenCV: {path}")

    detector = _FaceDetectorBackend(
        prefer_mediapipe=prefer_mediapipe,
        mediapipe_model_path=mediapipe_model_path,
    )

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0.0 or native_fps > 240.0:
            native_fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        sample_interval = max(1, int(round(native_fps / sample_fps)))
        samples: list[_SampleFrameResult] = []
        prev_center: tuple[float, float] | None = None
        frame_idx = 0

        while True:
            grabbed = cap.grab()
            if not grabbed:
                break

            if frame_idx % sample_interval == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                if frame_w <= 0 or frame_h <= 0:
                    frame_h, frame_w = frame.shape[:2]

                timestamp = frame_idx / native_fps
                detections = detector.detect(frame)
                primary = _select_primary_face(detections, prev_center)

                if primary is None:
                    samples.append(
                        _SampleFrameResult(
                            timestamp=timestamp,
                            mode="full_screen",
                            box=None,
                            confidence=0.0,
                        )
                    )
                else:
                    mode, (bx, by, bw, bh) = _classify_detection(primary, frame_w, frame_h)
                    even_box = _make_even_box(bx, by, bw, bh, frame_w, frame_h)
                    cx = even_box.x + even_box.width / 2.0
                    cy = even_box.y + even_box.height / 2.0
                    prev_center = (cx, cy)
                    samples.append(
                        _SampleFrameResult(
                            timestamp=timestamp,
                            mode=mode,
                            box=even_box,
                            confidence=primary.confidence,
                            center_x=cx,
                            center_y=cy,
                        )
                    )
            frame_idx += 1

        total_duration = (frame_count / native_fps) if frame_count > 0 else (frame_idx / native_fps)
        if frame_w <= 0 or frame_h <= 0:
            return [
                FramingDecision(
                    start=0.0,
                    end=round(max(total_duration, 0.1), 3),
                    mode="full_screen",
                    face_box=None,
                    confidence=0.0,
                )
            ]

        filled = _fill_short_gaps(samples, max_gap=2)
        smoothed = _smooth_samples(filled, frame_w, frame_h)
        decisions = _merge_decisions(smoothed, total_duration)
        logger.info(
            "Framing analysis complete for %s using %s: %d decision(s), mode=%s",
            path.name,
            detector.backend_name,
            len(decisions),
            decisions[0].mode if decisions else "full_screen",
        )
        return decisions
    finally:
        detector.close()
        cap.release()
