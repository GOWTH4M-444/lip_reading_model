"""Silent video frame reader and MediaPipe lip-landmark mouth ROI extractor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Sequence
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from lipread.config import PreprocessConfig, get_project_root

_FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
_LEFT_MOUTH_CORNER_IDX = 61
_RIGHT_MOUTH_CORNER_IDX = 291

LIPS_LANDMARK_INDICES: tuple[int, ...] = tuple(
    sorted(
        {c.start for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS}
        | {c.end for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS}
    )
)


@dataclass
class MouthExtractionMetadata:
    total_frames: int
    detected_frames: int
    detection_rate: float
    used_fallback: bool
    source_fps: float
    source_width: int
    source_height: int
    mouth_height: int
    mouth_width: int
    channels: int
    audio_ignored: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MouthExtractionResult:
    mouth_frames: np.ndarray  # uint8 (T, H, W, C)
    metadata: MouthExtractionMetadata
    overlay_frames: list[np.ndarray] | None = None  # RGB uint8 frames for UI display
    mouth_rgb_frames: list[np.ndarray] | None = None  # RGB uint8 mouth crops for UI display


def ensure_landmarker_model(model_path: Path) -> Path:
    """Download MediaPipe FaceLandmarker .task bundle if not already cached."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".download")
    urllib.request.urlretrieve(_FACE_LANDMARKER_URL, tmp_path)
    tmp_path.replace(model_path)
    return model_path


def _interpolate_missing_series(
    values: Sequence[tuple[float, float, float, float, float] | None],
) -> list[tuple[float, float, float, float, float]]:
    """Linearly interpolate missing (cx, cy, w, h, angle) boxes across frames."""
    n = len(values)
    valid_indices = [i for i, v in enumerate(values) if v is not None]
    if not valid_indices:
        raise ValueError("No valid detections to interpolate.")

    arr = np.zeros((n, 5), dtype=np.float32)
    valid_arr = np.array([values[i] for i in valid_indices], dtype=np.float32)
    all_idx = np.arange(n, dtype=np.float32)
    valid_idx_arr = np.array(valid_indices, dtype=np.float32)
    for col in range(5):
        arr[:, col] = np.interp(all_idx, valid_idx_arr, valid_arr[:, col])
    return [tuple(map(float, row)) for row in arr]


def _smooth_series_ema(
    series: list[tuple[float, float, float, float, float]],
    alpha: float,
) -> list[tuple[float, float, float, float, float]]:
    """Zero-lag bidirectional EMA smoothing on mouth bounding boxes."""
    if len(series) <= 1 or alpha >= 1.0:
        return series
    arr = np.array(series, dtype=np.float32)
    fwd = np.empty_like(arr)
    fwd[0] = arr[0]
    for i in range(1, len(arr)):
        fwd[i] = alpha * arr[i] + (1.0 - alpha) * fwd[i - 1]

    bwd = np.empty_like(arr)
    bwd[-1] = fwd[-1]
    for i in range(len(arr) - 2, -1, -1):
        bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]
    return [tuple(map(float, row)) for row in bwd]


class MouthExtractor:
    """Detect lips and extract stabilized mouth ROI frames from silent video."""

    def __init__(
        self,
        config: PreprocessConfig | None = None,
        project_root: str | Path | None = None,
    ) -> None:
        self.config = config or PreprocessConfig()
        root = Path(project_root) if project_root else get_project_root()
        model_path = Path(self.config.landmarker_model_path)
        if not model_path.is_absolute():
            model_path = root / model_path
        self.model_path = model_path
        self._landmarker: vision.FaceLandmarker | None = None

    def _get_landmarker(self) -> vision.FaceLandmarker:
        if self._landmarker is None:
            resolved = ensure_landmarker_model(self.model_path)
            base_opts = mp_python.BaseOptions(model_asset_path=str(resolved))
            opts = vision.FaceLandmarkerOptions(
                base_options=base_opts,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        return self._landmarker

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except RuntimeError:
                pass
            finally:
                self._landmarker = None

    def __enter__(self) -> MouthExtractor:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _detect_frame_box(
        self, rgb_frame: np.ndarray
    ) -> tuple[tuple[float, float, float, float, float] | None, np.ndarray | None]:
        h, w, _ = rgb_frame.shape
        landmarker = self._get_landmarker()
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        res = landmarker.detect(mp_img)
        if not res.face_landmarks:
            return None, None

        landmarks = res.face_landmarks[0]
        lip_pts = np.array(
            [[landmarks[i].x * w, landmarks[i].y * h] for i in LIPS_LANDMARK_INDICES],
            dtype=np.float32,
        )
        min_x, min_y = lip_pts.min(axis=0)
        max_x, max_y = lip_pts.max(axis=0)
        lip_w = max(8.0, float(max_x - min_x))
        lip_h = max(6.0, float(max_y - min_y))
        cx = float((min_x + max_x) * 0.5)
        cy = float((min_y + max_y) * 0.5)

        target_aspect = self.config.mouth_width / max(1, self.config.mouth_height)
        box_w = lip_w * (1.0 + 2.0 * self.config.margin_x)
        box_h = lip_h * (1.0 + 2.0 * self.config.margin_y)
        if box_w / max(1.0, box_h) < target_aspect:
            box_w = box_h * target_aspect
        else:
            box_h = box_w / target_aspect

        # Ensure minimum sensible crop window on small videos.
        box_w = max(box_w, w * 0.16)
        box_h = box_w / target_aspect

        angle_deg = 0.0
        if self.config.align_rotation:
            left_pt = landmarks[_LEFT_MOUTH_CORNER_IDX]
            right_pt = landmarks[_RIGHT_MOUTH_CORNER_IDX]
            dx = (right_pt.x - left_pt.x) * w
            dy = (right_pt.y - left_pt.y) * h
            angle_deg = float(math.degrees(math.atan2(dy, dx)))
            angle_deg = max(-25.0, min(25.0, angle_deg))

        return (cx, cy, box_w, box_h, angle_deg), lip_pts

    def extract_from_frames(
        self,
        bgr_frames: Sequence[np.ndarray],
        source_fps: float = 25.0,
        render_overlays: bool = False,
    ) -> MouthExtractionResult:
        """Extract stabilized mouth ROI frames from a sequence of BGR frames."""
        if not bgr_frames:
            raise ValueError("Video contains 0 frames.")

        cfg = self.config
        frames = list(bgr_frames[: cfg.max_frames]) if cfg.max_frames > 0 else list(bgr_frames)
        src_h, src_w = frames[0].shape[:2]

        raw_boxes: list[tuple[float, float, float, float, float] | None] = []
        raw_lip_pts: list[np.ndarray | None] = []
        rgb_frames: list[np.ndarray] = []

        stride = max(1, int(cfg.landmark_stride))
        for idx, frame in enumerate(frames):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frames.append(rgb)
            if (idx % stride == 0) or (idx == len(frames) - 1) or render_overlays:
                box, pts = self._detect_frame_box(rgb)
            else:
                box, pts = None, None
            raw_boxes.append(box)
            raw_lip_pts.append(pts)

        detected_count = sum(1 for b in raw_boxes if b is not None)
        used_fallback = False

        if detected_count == 0:
            if not cfg.allow_center_fallback:
                raise RuntimeError("No face/lip landmarks detected in any frame.")
            used_fallback = True
            target_aspect = cfg.mouth_width / max(1, cfg.mouth_height)
            fb_w = max(float(cfg.mouth_width), src_w * 0.28)
            fb_h = fb_w / target_aspect
            smoothed = [(src_w * 0.5, src_h * 0.72, fb_w, fb_h, 0.0)] * len(frames)
        else:
            interpolated = _interpolate_missing_series(raw_boxes)
            smoothed = _smooth_series_ema(interpolated, alpha=cfg.smoothing_alpha)

        mouth_crops: list[np.ndarray] = []
        overlay_frames: list[np.ndarray] | None = [] if render_overlays else None
        mouth_rgb_frames: list[np.ndarray] | None = [] if render_overlays else None

        out_w = cfg.mouth_width
        out_h = cfg.mouth_height
        for idx, (rgb, box, pts) in enumerate(zip(rgb_frames, smoothed, raw_lip_pts)):
            cx, cy, box_w, box_h, angle_deg = box

            if cfg.align_rotation and abs(angle_deg) > 0.5:
                rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
                warped = cv2.warpAffine(
                    rgb,
                    rot_mat,
                    (src_w, src_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            else:
                warped = rgb

            patch = cv2.getRectSubPix(
                warped,
                patchSize=(max(4, int(round(box_w))), max(4, int(round(box_h)))),
                center=(float(cx), float(cy)),
            )
            resized_rgb = cv2.resize(
                patch, (out_w, out_h), interpolation=cv2.INTER_AREA
            )

            if cfg.channels == 1:
                gray = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)
                mouth_crops.append(gray[..., np.newaxis])
            else:
                mouth_crops.append(resized_rgb)

            if render_overlays and overlay_frames is not None and mouth_rgb_frames is not None:
                vis = rgb.copy()
                x1 = int(round(cx - box_w * 0.5))
                y1 = int(round(cy - box_h * 0.5))
                x2 = int(round(cx + box_w * 0.5))
                y2 = int(round(cy + box_h * 0.5))
                color = (255, 165, 0) if used_fallback else (0, 230, 140)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                if pts is not None:
                    for px, py in pts:
                        cv2.circle(vis, (int(round(px)), int(round(py))), 1, (56, 189, 248), -1)
                overlay_frames.append(vis)
                mouth_rgb_frames.append(resized_rgb)

        mouth_arr = np.stack(mouth_crops, axis=0).astype(np.uint8)
        meta = MouthExtractionMetadata(
            total_frames=len(frames),
            detected_frames=detected_count,
            detection_rate=float(detected_count / max(1, len(frames))),
            used_fallback=used_fallback,
            source_fps=float(source_fps),
            source_width=int(src_w),
            source_height=int(src_h),
            mouth_height=int(out_h),
            mouth_width=int(out_w),
            channels=int(cfg.channels),
            audio_ignored=True,
        )
        return MouthExtractionResult(
            mouth_frames=mouth_arr,
            metadata=meta,
            overlay_frames=overlay_frames,
            mouth_rgb_frames=mouth_rgb_frames,
        )

    def extract_from_video(
        self,
        video_path: str | Path,
        render_overlays: bool = False,
    ) -> MouthExtractionResult:
        """Read video frames with OpenCV (zero audio) and extract mouth ROIs."""
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or self.config.fps or 25.0)
        frames: list[np.ndarray] = []
        max_f = self.config.max_frames
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
                if max_f > 0 and len(frames) >= max_f:
                    break
        finally:
            cap.release()

        return self.extract_from_frames(
            frames, source_fps=fps, render_overlays=render_overlays
        )
