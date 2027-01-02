"""Main BusinessSaver detector pipeline (Phase 2 / US-09 monitor-facing update).

Combines:
- CameraSource (background latest-frame grabber for live streams; frame-by-frame for .mp4)
- Frame resizing to max 640px width before AI inference
- YOLOv8n (yolov8n.pt, imgsz=640, every 3rd frame) for person (0), tv (62),
  laptop (63), and cell phone (67)
- MediaPipe Pose (13 upper-body keypoints via installed MediaPipe API)
- PrivacyManager (daily-rotating SHA-256 ID, RAM-only buffer purged <= 5s)
- Privacy-safe preview (skeleton drawn only on shoulders, elbows, and wrists)
- ActivityClassifier (monitor-facing GREEN vs distracted YELLOW / away RED,
  with automatic fallback to front-facing check when no monitor is visible)
- Non-blocking background JSON status reporting to server_url
"""

from __future__ import annotations

import inspect
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np
import requests
from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from camera.activity_classifier import (
    ActivityClassifier,
    ActivityResult,
    ActivityState,
    UPPER_BODY_KEYPOINT_INDICES,
    extract_pose_keypoints,
)
from camera.lstm_model import (
    DEFAULT_LSTM_CONFIDENCE_THRESHOLD,
    LSTMPosturePredictor,
)
from camera.camera_source import (
    CameraSource,
    PROJECT_ROOT,
    load_config,
    parse_monitor_roi,
    save_monitor_roi,
)
from camera.privacy import PrivacyManager, anonymize_and_purge_frame

YOLO_MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"
POSE_MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# Performance & inference tuning constants
MAX_INFERENCE_WIDTH = 640
YOLO_IMGSZ = 640
YOLO_DETECT_INTERVAL = 3
STATUS_POST_INTERVAL_SECONDS = 0.5
DETECTOR_WINDOW_NAME = "BusinessSaver - Live Monitor"

# Interior screen-brightness & stability tuning for select_primary_monitor
BRIGHT_PIXEL_LUMINANCE_THRESHOLD = 75
MIN_SCREEN_MEAN_BRIGHTNESS = 45.0
MIN_SCREEN_BRIGHT_RATIO = 0.20
MONITOR_INNER_KEEP_RATIO = 0.70
MONITOR_SMOOTHING_ALPHA = 0.35
MONITOR_SWITCH_CONFIRMATIONS = 3
MONITOR_DROPOUT_HOLD_UPDATES = 2

# Enforced YOLOv8n minimum confidence thresholds
MIN_PERSON_CONFIDENCE = 0.50
SCENE_PERSON_CONFIDENCE = 0.40
MIN_MONITOR_CONFIDENCE = 0.30
MIN_OBJECT_CONFIDENCE = MIN_MONITOR_CONFIDENCE
MIN_PHONE_CONFIDENCE = 0.22
PERSON_CROP_PHONE_CONFIDENCE = 0.15
PHONE_HOLD_SECONDS = 3.0

# Built-in YOLOv8n COCO class IDs
PERSON_CLASS_ID = 0
TV_CLASS_ID = 62
LAPTOP_CLASS_ID = 63
CELL_PHONE_CLASS_ID = 67
MONITOR_CLASS_LABELS = {
    TV_CLASS_ID: "tv",
    LAPTOP_CLASS_ID: "laptop",
}
DISTRACTED_OBJECT_CLASS_LABELS = {
    CELL_PHONE_CLASS_ID: "cell phone",
}
DETECTED_COCO_CLASSES = [
    PERSON_CLASS_ID,
    TV_CLASS_ID,
    LAPTOP_CLASS_ID,
    CELL_PHONE_CLASS_ID,
]

# Privacy-preserving preview skeleton: ONLY shoulders, elbows, and wrists (no face).
# Indices in the 13-keypoint upper-body array:
# 3:L_shoulder, 4:R_shoulder, 5:L_elbow, 6:R_elbow, 7:L_wrist, 8:R_wrist
PRIVACY_SKELETON_JOINT_INDICES = (3, 4, 5, 6, 7, 8)
PRIVACY_SKELETON_EDGES = (
    (3, 4),
    (3, 5),
    (5, 7),
    (4, 6),
    (6, 8),
)

SKELETON_BGR_COLOR = (60, 200, 60)

STATUS_BGR_COLORS = {
    ActivityState.GREEN: (60, 200, 60),
    ActivityState.YELLOW: (0, 215, 255),
    ActivityState.RED: (50, 50, 235),
}


@dataclass(frozen=True)
class DetectedObject:
    """Single YOLO COCO object detection."""

    class_id: int
    label: str
    box: Tuple[int, int, int, int]
    conf: float


@dataclass(frozen=True)
class SceneDetections:
    """All relevant detections extracted from a single YOLOv8n pass."""

    person_box: Optional[Tuple[int, int, int, int, float]]
    objects: Tuple[DetectedObject, ...]
    monitors: Tuple[DetectedObject, ...] = ()


def ensure_pose_model(model_path: Path = POSE_MODEL_PATH) -> Path:
    """Ensure the MediaPipe PoseLandmarker task file exists locally."""
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Detector] Downloading MediaPipe Pose model to {model_path}...")
    resp = requests.get(POSE_MODEL_URL, timeout=60)
    resp.raise_for_status()
    model_path.write_bytes(resp.content)
    return model_path


class PoseEstimator:
    """Wrapper supporting the installed MediaPipe Pose API (Tasks or Solutions)."""

    def __init__(self, model_path: Path = POSE_MODEL_PATH) -> None:
        self._use_tasks = not hasattr(mp, "solutions")
        self._landmarker: Any = None
        self._legacy_pose: Any = None

        if self._use_tasks:
            resolved_model = ensure_pose_model(model_path)
            base_options = mp.tasks.BaseOptions(
                model_asset_path=str(resolved_model)
            )
            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(
                options
            )
        else:
            self._legacy_pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=0,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def detect(self, bgr_frame: np.ndarray) -> Optional[Any]:
        """Run pose estimation on a BGR frame and return landmarks for one person."""
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        if self._use_tasks:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._landmarker.detect(mp_image)
            if result.pose_landmarks:
                return result.pose_landmarks[0]
            return None

        result = self._legacy_pose.process(rgb_frame)
        if result.pose_landmarks:
            return result.pose_landmarks.landmark
        return None

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._legacy_pose is not None:
            self._legacy_pose.close()
            self._legacy_pose = None


def resize_frame_max_width(
    frame: np.ndarray,
    max_width: int = MAX_INFERENCE_WIDTH,
) -> np.ndarray:
    """Resize a BGR frame keeping aspect ratio so its width is at most max_width."""
    if frame is None or frame.ndim < 2 or max_width <= 0:
        return frame
    height, width = frame.shape[:2]
    if width <= max_width or width <= 0:
        return frame
    scale = max_width / float(width)
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_LINEAR)


def _run_yolo_predict(
    yolo_model: Any,
    frame: np.ndarray,
    min_conf: float,
    imgsz: int = YOLO_IMGSZ,
    classes: Sequence[int] = DETECTED_COCO_CLASSES,
) -> Any:
    """Invoke yolo_model.predict passing imgsz=640 when supported by the model."""
    kwargs: dict[str, Any] = {
        "classes": list(classes),
        "conf": min_conf,
        "verbose": False,
    }
    try:
        sig = inspect.signature(yolo_model.predict)
        params = sig.parameters.values()
        if "imgsz" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params
        ):
            kwargs["imgsz"] = int(imgsz)
    except (TypeError, ValueError):
        kwargs["imgsz"] = int(imgsz)

    return yolo_model.predict(frame, **kwargs)


def detect_phone_in_person_crop(
    yolo_model: Any,
    frame: np.ndarray,
    person_box: Optional[Tuple[int, int, int, int, float]],
    conf_threshold: float = PERSON_CROP_PHONE_CONFIDENCE,
    imgsz: int = YOLO_IMGSZ,
) -> Tuple[DetectedObject, ...]:
    """Run a RAM-only YOLOv8n class-67 pass on a padded person/desk/lap crop."""
    if person_box is None or frame is None or frame.ndim < 2 or frame.size == 0:
        return ()

    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 16 or fw < 16:
        return ()

    px1, py1, px2, py2, _ = person_box
    px1_c = max(0, min(fw - 1, int(px1)))
    py1_c = max(0, min(fh - 1, int(py1)))
    px2_c = max(px1_c + 1, min(fw, int(px2)))
    py2_c = max(py1_c + 1, min(fh, int(py2)))
    pw = max(1, px2_c - px1_c)
    ph = max(1, py2_c - py1_c)

    # Pad slightly horizontally and downward toward desk/lap while staying in RAM
    pad_x = int(round(0.25 * pw))
    pad_y_top = int(round(0.10 * ph))
    pad_y_bottom = int(round(0.45 * ph))

    cx1 = max(0, px1_c - pad_x)
    cy1 = max(0, py1_c - pad_y_top)
    cx2 = min(fw, px2_c + pad_x)
    cy2 = min(fh, py2_c + pad_y_bottom)
    if (cx2 - cx1) < 16 or (cy2 - cy1) < 16:
        return ()

    effective_conf = max(PERSON_CROP_PHONE_CONFIDENCE, float(conf_threshold))
    crop = frame[cy1:cy2, cx1:cx2]
    results = _run_yolo_predict(
        yolo_model,
        crop,
        min_conf=effective_conf,
        imgsz=imgsz,
        classes=[CELL_PHONE_CLASS_ID],
    )
    del crop
    if not results:
        return ()

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return ()

    crop_phones: list[DetectedObject] = []
    for raw_cls, raw_conf, raw_xyxy in zip(
        boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()
    ):
        cls_id = int(raw_cls)
        conf = float(raw_conf)
        if cls_id != CELL_PHONE_CLASS_ID or conf < effective_conf:
            continue
        bx1, by1, bx2, by2 = [int(round(float(v))) for v in raw_xyxy]
        fx1 = max(cx1, min(cx2, bx1 + cx1))
        fy1 = max(cy1, min(cy2, by1 + cy1))
        fx2 = max(fx1, min(cx2, bx2 + cx1))
        fy2 = max(fy1, min(cy2, by2 + cy1))
        if fx2 > fx1 and fy2 > fy1:
            crop_phones.append(
                DetectedObject(
                    class_id=CELL_PHONE_CLASS_ID,
                    label=DISTRACTED_OBJECT_CLASS_LABELS[CELL_PHONE_CLASS_ID],
                    box=(fx1, fy1, fx2, fy2),
                    conf=conf,
                )
            )

    return tuple(crop_phones)


def detect_scene_objects(
    yolo_model: YOLO,
    frame: np.ndarray,
    person_conf_threshold: float = SCENE_PERSON_CONFIDENCE,
    object_conf_threshold: float = MIN_MONITOR_CONFIDENCE,
    imgsz: int = YOLO_IMGSZ,
    phone_conf_threshold: Optional[float] = None,
    enable_person_crop: bool = False,
) -> SceneDetections:
    """Detect the primary person, monitors (tv=62, laptop=63), and cell phone (67)."""
    effective_person_conf = max(SCENE_PERSON_CONFIDENCE, float(person_conf_threshold))
    effective_monitor_conf = max(MIN_MONITOR_CONFIDENCE, float(object_conf_threshold))
    if phone_conf_threshold is not None:
        effective_phone_conf = max(MIN_PHONE_CONFIDENCE, float(phone_conf_threshold))
    elif float(object_conf_threshold) >= 1.0:
        effective_phone_conf = float(object_conf_threshold)
    else:
        effective_phone_conf = MIN_PHONE_CONFIDENCE

    min_conf = min(
        effective_person_conf, effective_monitor_conf, effective_phone_conf
    )
    results = _run_yolo_predict(yolo_model, frame, min_conf=min_conf, imgsz=imgsz)
    if not results:
        return SceneDetections(person_box=None, objects=(), monitors=())

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return SceneDetections(person_box=None, objects=(), monitors=())

    best_person: Optional[Tuple[int, int, int, int, float]] = None
    best_person_conf = -1.0
    detected_objects: list[DetectedObject] = []
    detected_monitors: list[DetectedObject] = []

    cls_list = boxes.cls.tolist()
    conf_list = boxes.conf.tolist()
    xyxy_list = boxes.xyxy.tolist()

    for raw_cls, raw_conf, raw_xyxy in zip(cls_list, conf_list, xyxy_list):
        cls_id = int(raw_cls)
        conf = float(raw_conf)
        x1, y1, x2, y2 = [int(v) for v in raw_xyxy]

        if cls_id == PERSON_CLASS_ID:
            if conf >= effective_person_conf and conf > best_person_conf:
                best_person_conf = conf
                best_person = (x1, y1, x2, y2, conf)
        elif cls_id in DISTRACTED_OBJECT_CLASS_LABELS and conf >= effective_phone_conf:
            detected_objects.append(
                DetectedObject(
                    class_id=cls_id,
                    label=DISTRACTED_OBJECT_CLASS_LABELS[cls_id],
                    box=(x1, y1, x2, y2),
                    conf=conf,
                )
            )
        elif cls_id in MONITOR_CLASS_LABELS and conf >= effective_monitor_conf:
            detected_monitors.append(
                DetectedObject(
                    class_id=cls_id,
                    label=MONITOR_CLASS_LABELS[cls_id],
                    box=(x1, y1, x2, y2),
                    conf=conf,
                )
            )

    if (
        enable_person_crop
        and best_person is not None
        and not any(obj.class_id == CELL_PHONE_CLASS_ID for obj in detected_objects)
        and effective_phone_conf < 1.0
    ):
        detected_objects.extend(
            detect_phone_in_person_crop(
                yolo_model,
                frame,
                best_person,
                conf_threshold=PERSON_CROP_PHONE_CONFIDENCE,
                imgsz=imgsz,
            )
        )

    return SceneDetections(
        person_box=best_person,
        objects=tuple(detected_objects),
        monitors=tuple(detected_monitors),
    )


def detect_person_yolo(
    yolo_model: YOLO,
    frame: np.ndarray,
    conf_threshold: float = MIN_PERSON_CONFIDENCE,
) -> Optional[Tuple[int, int, int, int, float]]:
    """Detect the highest-confidence person bounding box (conf >= 0.50) via YOLOv8n."""
    effective_conf = max(MIN_PERSON_CONFIDENCE, float(conf_threshold))
    return detect_scene_objects(
        yolo_model,
        frame,
        person_conf_threshold=effective_conf,
        object_conf_threshold=1.0,
        phone_conf_threshold=1.0,
    ).person_box


detect_primary_person = detect_person_yolo


def _boxes_overlap(
    box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]
) -> bool:
    """Return True when two (x1, y1, x2, y2) axis-aligned rectangles overlap."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return ax1 <= bx2 and ax2 >= bx1 and ay1 <= by2 and ay2 >= by1


def is_object_near_person(
    object_box: Tuple[int, int, int, int],
    person_box: Optional[Tuple[int, int, int, int, float]],
) -> bool:
    """Return True if a detected cell phone is within or close to the person box."""
    if person_box is None:
        return False

    px1, py1, px2, py2, _ = person_box
    pw = max(1, px2 - px1)
    ph = max(1, py2 - py1)
    pad_x = int(0.35 * pw)
    pad_y_top = int(0.20 * ph)
    pad_y_bottom = int(0.45 * ph)
    expanded_person = (
        px1 - pad_x,
        py1 - pad_y_top,
        px2 + pad_x,
        py2 + pad_y_bottom,
    )
    return _boxes_overlap(object_box, expanded_person)


is_phone_near_person = is_object_near_person


class PhoneHoldTracker:
    """Hold recent phone-near state briefly to bridge hand-movement flicker."""

    def __init__(self, hold_seconds: float = PHONE_HOLD_SECONDS) -> None:
        self.hold_seconds = max(0.0, float(hold_seconds))
        self._last_seen_at: Optional[float] = None

    def reset(self) -> None:
        """Clear phone hold timer."""
        self._last_seen_at = None

    def update(
        self,
        phone_near: bool,
        person_detected: bool,
        now: Optional[float] = None,
    ) -> bool:
        """Return True while a phone is seen or within hold_seconds after last sight."""
        if not person_detected:
            self.reset()
            return False

        ts = time.monotonic() if now is None else float(now)
        if phone_near:
            self._last_seen_at = ts
            return True

        if (
            self._last_seen_at is not None
            and (ts - self._last_seen_at) <= self.hold_seconds
        ):
            return True

        self._last_seen_at = None
        return False


def _box_area(box: Tuple[int, int, int, int]) -> int:
    """Return non-negative pixel area of an (x1, y1, x2, y2) box."""
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _box_iou(
    box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]
) -> float:
    """Return Intersection-over-Union in [0.0, 1.0] for two pixel boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = _box_area(box_a) + _box_area(box_b) - inter
    return float(inter / union) if union > 0 else 0.0


def _boxes_are_same_region(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
    frame_shape: Tuple[int, ...] = (),
) -> bool:
    """Return True if two boxes represent the same screen region."""
    if _box_iou(box_a, box_b) >= 0.30:
        return True
    if len(frame_shape) >= 2 and frame_shape[0] > 0 and frame_shape[1] > 0:
        diag = float(np.hypot(frame_shape[1], frame_shape[0]))
        ax = 0.5 * (box_a[0] + box_a[2])
        ay = 0.5 * (box_a[1] + box_a[3])
        bx = 0.5 * (box_b[0] + box_b[2])
        by = 0.5 * (box_b[1] + box_b[3])
        if diag > 0.0 and float(np.hypot(ax - bx, ay - by)) <= 0.12 * diag:
            return True
    return False


def measure_box_screen_brightness(
    frame: Optional[np.ndarray],
    box: Tuple[int, int, int, int],
    inner_keep_ratio: float = MONITOR_INNER_KEEP_RATIO,
    bright_threshold: int = BRIGHT_PIXEL_LUMINANCE_THRESHOLD,
) -> Tuple[float, float]:
    """Measure (mean_luminance, bright_pixel_ratio) inside the inner 70% of box.

    Uses only the transient RAM crop and never saves anything to disk.
    """
    if frame is None or frame.ndim < 2:
        return 0.0, 0.0

    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh <= 0 or fw <= 0:
        return 0.0, 0.0

    x1 = max(0, min(fw, int(box[0])))
    y1 = max(0, min(fh, int(box[1])))
    x2 = max(0, min(fw, int(box[2])))
    y2 = max(0, min(fh, int(box[3])))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0 or bh <= 0:
        return 0.0, 0.0

    margin_frac = max(0.0, min(0.45, (1.0 - inner_keep_ratio) * 0.5))
    inset_x = int(round(bw * margin_frac))
    inset_y = int(round(bh * margin_frac))
    ix1 = x1 + inset_x
    iy1 = y1 + inset_y
    ix2 = x2 - inset_x
    iy2 = y2 - inset_y
    if ix2 <= ix1 or iy2 <= iy1:
        ix1, iy1, ix2, iy2 = x1, y1, x2, y2

    crop = frame[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return 0.0, 0.0

    if crop.ndim == 3 and crop.shape[2] >= 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop

    mean_luminance = float(np.mean(gray))
    bright_ratio = float(np.mean(gray >= bright_threshold))
    return mean_luminance, bright_ratio


def _screen_aspect_score(box: Tuple[int, int, int, int]) -> float:
    """Score how closely a bounding box matches a landscape/rectangular screen."""
    bw = max(1, box[2] - box[0])
    bh = max(1, box[3] - box[1])
    aspect = bw / float(bh)
    if 0.80 <= aspect <= 2.80:
        return 1.0
    if aspect < 0.80:
        return max(0.25, aspect / 0.80)
    return max(0.25, 2.80 / aspect)


def select_primary_monitor(
    monitors: Sequence[DetectedObject],
    person_box: Optional[Tuple[int, int, int, int, float]] = None,
    frame: Optional[np.ndarray] = None,
) -> Optional[DetectedObject]:
    """Select the primary lit monitor screen (tv or laptop), rejecting dark PC cases."""
    del person_box  # screen selection relies on screen luminance/shape, not proximity
    if not monitors:
        return None

    if frame is None or frame.ndim < 2 or frame.size == 0:
        max_area = max(1, max(_box_area(m.box) for m in monitors))
        return max(
            monitors,
            key=lambda m: (
                0.45 * (_box_area(m.box) / float(max_area))
                + 0.40 * float(np.clip(m.conf, 0.0, 1.0))
                + 0.15 * _screen_aspect_score(m.box),
                m.conf,
            ),
        )

    evaluated: list[Tuple[DetectedObject, float, float, bool]] = []
    for mon in monitors:
        mean_lum, bright_ratio = measure_box_screen_brightness(frame, mon.box)
        is_mostly_dark = (
            mean_lum < MIN_SCREEN_MEAN_BRIGHTNESS
            or bright_ratio < MIN_SCREEN_BRIGHT_RATIO
        )
        evaluated.append((mon, mean_lum, bright_ratio, is_mostly_dark))

    lit_candidates = [item for item in evaluated if not item[3]]
    pool = lit_candidates if lit_candidates else evaluated
    max_area = max(1, max(_box_area(item[0].box) for item in pool))

    def _screen_score(item: Tuple[DetectedObject, float, float, bool]) -> Tuple[float, float, float]:
        mon, mean_lum, bright_ratio, _ = item
        brightness_score = 0.55 * bright_ratio + 0.45 * (mean_lum / 255.0)
        area_score = _box_area(mon.box) / float(max_area)
        conf_score = float(np.clip(mon.conf, 0.0, 1.0))
        aspect_score = _screen_aspect_score(mon.box)
        score = (
            0.45 * brightness_score
            + 0.25 * area_score
            + 0.20 * conf_score
            + 0.10 * aspect_score
        )
        return (score, brightness_score, conf_score)

    return max(pool, key=_screen_score)[0]


def monitor_roi_to_detected_object(
    monitor_roi: Optional[Sequence[float]],
    frame_shape: Tuple[int, ...],
) -> Optional[DetectedObject]:
    """Convert normalized [x1, y1, x2, y2] monitor_roi to a pixel DetectedObject."""
    parsed = parse_monitor_roi(monitor_roi)
    if parsed is None or len(frame_shape) < 2:
        return None
    fh, fw = int(frame_shape[0]), int(frame_shape[1])
    if fh <= 0 or fw <= 0:
        return None

    x1 = max(0, min(fw - 1, int(round(parsed[0] * fw))))
    y1 = max(0, min(fh - 1, int(round(parsed[1] * fh))))
    x2 = max(x1 + 1, min(fw, int(round(parsed[2] * fw))))
    y2 = max(y1 + 1, min(fh, int(round(parsed[3] * fh))))
    return DetectedObject(
        class_id=TV_CLASS_ID,
        label="locked",
        box=(x1, y1, x2, y2),
        conf=1.0,
    )


def prompt_select_monitor_roi(
    window_name: str,
    frame: np.ndarray,
    config_path: Optional[Union[str, Path]] = None,
) -> Optional[Tuple[float, float, float, float]]:
    """Pause preview, let user select monitor rectangle via cv2.selectROI, and save."""
    if frame is None or frame.ndim < 2:
        return None
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh <= 0 or fw <= 0:
        return None

    roi_canvas = frame.copy()
    banner_h = min(28, fh)
    cv2.rectangle(roi_canvas, (0, 0), (fw, banner_h), (24, 24, 24), -1)
    cv2.putText(
        roi_canvas,
        "Drag box around monitor -> ENTER to lock | ESC/c to cancel",
        (8, max(16, banner_h - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (0, 215, 255),
        1,
    )
    x, y, rw, rh = cv2.selectROI(
        window_name, roi_canvas, showCrosshair=True, fromCenter=False
    )
    del roi_canvas

    if rw <= 0 or rh <= 0:
        print("[MonitorLock] Selection cancelled; keeping current monitor_roi.")
        return None

    raw_roi = (
        float(np.clip(x / float(fw), 0.0, 1.0)),
        float(np.clip(y / float(fh), 0.0, 1.0)),
        float(np.clip((x + rw) / float(fw), 0.0, 1.0)),
        float(np.clip((y + rh) / float(fh), 0.0, 1.0)),
    )
    parsed = parse_monitor_roi(raw_roi)
    if parsed is None:
        print("[MonitorLock] Selected region was too small; keeping current monitor_roi.")
        return None

    save_monitor_roi(parsed, config_path=config_path)
    print(f"[MonitorLock] Locked monitor_roi={list(parsed)} in config.json.")
    return parsed


class MonitorTracker:
    """Applies light box smoothing and anti-jump hysteresis to monitor detection."""

    def __init__(
        self,
        alpha: float = MONITOR_SMOOTHING_ALPHA,
        switch_confirmations: int = MONITOR_SWITCH_CONFIRMATIONS,
        max_missing_updates: int = MONITOR_DROPOUT_HOLD_UPDATES,
    ) -> None:
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.switch_confirmations = max(1, int(switch_confirmations))
        self.max_missing_updates = max(0, int(max_missing_updates))
        self._smoothed_box: Optional[Tuple[float, float, float, float]] = None
        self._current_obj: Optional[DetectedObject] = None
        self._missing_count = 0
        self._pending_box: Optional[Tuple[int, int, int, int]] = None
        self._pending_count = 0

    def reset(self) -> None:
        """Clear tracked state (e.g. when toggling Monitor Lock)."""
        self._smoothed_box = None
        self._current_obj = None
        self._missing_count = 0
        self._pending_box = None
        self._pending_count = 0

    def _set_active(self, candidate: DetectedObject) -> DetectedObject:
        self._smoothed_box = tuple(float(v) for v in candidate.box)
        self._current_obj = candidate
        self._missing_count = 0
        self._pending_box = None
        self._pending_count = 0
        return candidate

    def update(
        self,
        monitors: Sequence[DetectedObject],
        person_box: Optional[Tuple[int, int, int, int, float]] = None,
        frame: Optional[np.ndarray] = None,
        monitor_roi: Optional[Sequence[float]] = None,
        frame_shape: Tuple[int, ...] = (),
    ) -> Optional[DetectedObject]:
        """Return locked ROI or smoothed, flicker-resistant primary monitor."""
        effective_shape = frame_shape if frame_shape else (frame.shape if frame is not None else ())
        locked = monitor_roi_to_detected_object(monitor_roi, effective_shape)
        if locked is not None:
            self.reset()
            return locked

        candidate = select_primary_monitor(monitors, person_box, frame=frame)
        if candidate is None:
            if (
                self._current_obj is not None
                and self._missing_count < self.max_missing_updates
            ):
                self._missing_count += 1
                return self._current_obj
            self.reset()
            return None

        self._missing_count = 0
        if self._current_obj is None or self._smoothed_box is None:
            return self._set_active(candidate)

        if _boxes_are_same_region(candidate.box, self._current_obj.box, effective_shape):
            self._pending_box = None
            self._pending_count = 0
            a = self.alpha
            sx1, sy1, sx2, sy2 = self._smoothed_box
            cx1, cy1, cx2, cy2 = candidate.box
            new_smoothed = (
                a * cx1 + (1.0 - a) * sx1,
                a * cy1 + (1.0 - a) * sy1,
                a * cx2 + (1.0 - a) * sx2,
                a * cy2 + (1.0 - a) * sy2,
            )
            self._smoothed_box = new_smoothed
            rounded_box = (
                int(round(new_smoothed[0])),
                int(round(new_smoothed[1])),
                int(round(new_smoothed[2])),
                int(round(new_smoothed[3])),
            )
            self._current_obj = DetectedObject(
                class_id=candidate.class_id,
                label=candidate.label,
                box=rounded_box,
                conf=candidate.conf,
            )
            return self._current_obj

        # Candidate jumped to a distant box: confirm across consecutive updates first
        if (
            self._pending_box is not None
            and _boxes_are_same_region(candidate.box, self._pending_box, effective_shape)
        ):
            self._pending_count += 1
        else:
            self._pending_box = candidate.box
            self._pending_count = 1

        if self._pending_count >= self.switch_confirmations:
            return self._set_active(candidate)

        return self._current_obj


def compute_monitor_offset(
    monitor_obj: Optional[DetectedObject],
    keypoints: Optional[np.ndarray],
    person_box: Optional[Tuple[int, int, int, int, float]],
    frame_shape: Tuple[int, ...],
) -> Tuple[bool, float, float]:
    """Return (monitor_detected, monitor_dx, monitor_dy) in normalized frame coords."""
    if monitor_obj is None or len(frame_shape) < 2:
        return False, 0.0, 0.0

    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h <= 0 or w <= 0:
        return False, 0.0, 0.0

    head_x, head_y = 0.5, 0.5
    resolved = False
    if keypoints is not None and len(keypoints) >= 5:
        if float(keypoints[0, 2]) >= 0.35:
            head_x, head_y = float(keypoints[0, 0]), float(keypoints[0, 1])
            resolved = True
        else:
            ear_pts = [keypoints[i, :2] for i in (1, 2) if float(keypoints[i, 2]) >= 0.35]
            if ear_pts:
                mean_ear = np.mean(ear_pts, axis=0)
                head_x, head_y = float(mean_ear[0]), float(mean_ear[1])
                resolved = True
            else:
                sh_pts = [keypoints[i, :2] for i in (3, 4) if float(keypoints[i, 2]) >= 0.35]
                if sh_pts:
                    mean_sh = np.mean(sh_pts, axis=0)
                    head_x, head_y = float(mean_sh[0]), float(mean_sh[1])
                    resolved = True

    if not resolved and person_box is not None:
        px1, py1, px2, py2, _ = person_box
        head_x = ((px1 + px2) * 0.5) / float(w)
        head_y = (py1 + 0.25 * max(1, py2 - py1)) / float(h)

    mx1, my1, mx2, my2 = monitor_obj.box
    mx_norm = ((mx1 + mx2) * 0.5) / float(w)
    my_norm = ((my1 + my2) * 0.5) / float(h)
    return True, float(mx_norm - head_x), float(my_norm - head_y)


def classify_near_objects(
    detections: SceneDetections,
    keypoints: Optional[np.ndarray] = None,
    frame_shape: Tuple[int, ...] = (),
    frame: Optional[np.ndarray] = None,
    monitor_roi: Optional[Sequence[float]] = None,
) -> Tuple[bool, Optional[DetectedObject], Tuple[DetectedObject, ...]]:
    """Evaluate near cell phone and select primary monitor (or locked monitor_roi)."""
    del keypoints  # kept in signature for clean pipeline compatibility
    effective_shape = frame_shape if frame_shape else (frame.shape if frame is not None else ())
    primary_monitor = monitor_roi_to_detected_object(monitor_roi, effective_shape)
    if primary_monitor is None:
        primary_monitor = select_primary_monitor(
            detections.monitors, detections.person_box, frame=frame
        )
    if detections.person_box is None:
        return False, primary_monitor, ()

    phone_near = False
    highlighted: list[DetectedObject] = []

    for obj in detections.objects:
        if obj.class_id == CELL_PHONE_CLASS_ID and is_phone_near_person(
            obj.box, detections.person_box
        ):
            phone_near = True
            highlighted.append(obj)

    return phone_near, primary_monitor, tuple(highlighted)


def format_ai_source_label(result: ActivityResult, with_prefix: bool = True) -> str:
    """Format posture AI source label for banner/logs (LSTM (xx%), Rules, or HeadDown)."""
    if result.ai_source == "LSTM" and result.ai_confidence is not None:
        tag = f"LSTM ({int(round(result.ai_confidence * 100))}%)"
    elif result.ai_source == "HeadDown":
        tag = "HeadDown"
    else:
        tag = "Rules"
    return f"AI: {tag}" if with_prefix else tag


def draw_preview_overlay(
    frame: np.ndarray,
    seat_id: str,
    secret_id: str,
    result: ActivityResult,
    person_box: Optional[Tuple[int, int, int, int, float]],
    ram_count: int,
    highlighted_objects: Sequence[DetectedObject] = (),
    latency_ms: float = 0.0,
    monitor_box: Optional[DetectedObject] = None,
    monitor_locked: bool = False,
) -> np.ndarray:
    """Render privacy-safe preview overlays without writing anything to disk.

    Draws green skeleton dots and lines ONLY on shoulders, elbows, and wrists (never the face).
    """
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    color = STATUS_BGR_COLORS[result.state]

    if monitor_box is not None:
        mx1, my1, mx2, my2 = monitor_box.box
        is_locked = monitor_locked or monitor_box.label == "locked"
        monitor_color = (255, 220, 40) if is_locked else (235, 195, 40)
        mon_title = (
            "Monitor (LOCKED)"
            if is_locked
            else f"Monitor ({monitor_box.label}) {monitor_box.conf:.2f}"
        )
        cv2.rectangle(canvas, (mx1, my1), (mx2, my2), monitor_color, 2)
        cv2.putText(
            canvas,
            mon_title,
            (mx1, max(92, my1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            monitor_color,
            2,
        )

    if person_box is not None:
        x1, y1, x2, y2, conf = person_box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"Person {conf:.2f}",
            (x1, max(92, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
        )

    for obj in highlighted_objects:
        ox1, oy1, ox2, oy2 = obj.box
        obj_color = (0, 215, 255)
        cv2.rectangle(canvas, (ox1, oy1), (ox2, oy2), obj_color, 2)
        cv2.putText(
            canvas,
            f"{obj.label} {obj.conf:.2f}",
            (ox1, max(92, oy1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            obj_color,
            2,
        )

    # Privacy rule: draw GREEN skeleton dots/lines ONLY on shoulders (3,4), elbows (5,6), wrists (7,8)
    if result.keypoints is not None:
        pts: dict[int, Tuple[int, int]] = {}
        for idx in PRIVACY_SKELETON_JOINT_INDICES:
            if idx < len(result.keypoints):
                x_norm, y_norm, vis = result.keypoints[idx]
                if vis >= 0.35:
                    px = int(np.clip(x_norm * w, 0, max(0, w - 1)))
                    py = int(np.clip(y_norm * h, 0, max(0, h - 1)))
                    pts[idx] = (px, py)

        for a, b in PRIVACY_SKELETON_EDGES:
            if a in pts and b in pts:
                cv2.line(canvas, pts[a], pts[b], SKELETON_BGR_COLOR, 2)

        for px, py in pts.values():
            cv2.circle(canvas, (px, py), 4, (255, 255, 255), -1)
            cv2.circle(canvas, (px, py), 2, SKELETON_BGR_COLOR, -1)

    # Top status banner (height 74px so preview remains unobstructed below)
    cv2.rectangle(canvas, (0, 0), (w, 74), (24, 24, 24), -1)
    timer_text = (
        f"Away: {result.away_seconds:.1f}s"
        if result.away_seconds > 0
        else f"Timer: {result.idle_seconds:.1f}s"
    )
    hint_text = (result.debug_hint or "Facing monitor")[:34]
    cv2.putText(
        canvas,
        f"{seat_id} | {result.state.value}: {result.reason} | {timer_text}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        color,
        2,
    )
    lock_tag = "LOCKED" if monitor_locked else "AUTO"
    ai_tag = format_ai_source_label(result, with_prefix=True)
    cv2.putText(
        canvas,
        f"Hint: {hint_text} | Mon:{lock_tag} | {ai_tag}",
        (10, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (235, 235, 235),
        1,
    )
    cv2.putText(
        canvas,
        f"Lat:{latency_ms:.0f}ms | ID:{secret_id[:8]}.. | RAM:{ram_count} | [m] Lock [r] Reset [q] Quit",
        (10, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (195, 195, 195),
        1,
    )
    return canvas


def build_status_payload(
    seat_id: str,
    secret_id: str,
    result: ActivityResult,
    person_detected: bool,
    ram_count: int,
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Build the JSON payload expected by POST /api/status."""
    return {
        "secret_id": secret_id,
        "seat_id": seat_id,
        "status": result.state.value,
        "reason": result.reason,
        "position": result.position,
        "person_detected": person_detected,
        "idle_seconds": round(result.idle_seconds, 2),
        "away_seconds": round(result.away_seconds, 2),
        "latency_ms": round(float(latency_ms), 2),
        "ram_buffer_count": ram_count,
        "keypoints_count": len(UPPER_BODY_KEYPOINT_INDICES),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


class AsyncStatusReporter:
    """Non-blocking background worker that delivers latest POST /api/status updates."""

    def __init__(self, server_url: str, timeout: float = 0.5) -> None:
        self.server_url = (server_url or "").strip().rstrip("/")
        self.endpoint = f"{self.server_url}/api/status" if self.server_url else ""
        self.timeout = float(timeout)

        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_payload: Optional[dict[str, Any]] = None
        self._worker: Optional[threading.Thread] = None

        if self.endpoint:
            self._worker = threading.Thread(
                target=self._run,
                name="BusinessSaverStatusReporter",
                daemon=True,
            )
            self._worker.start()

    def enqueue(self, payload: dict[str, Any]) -> None:
        """Queue the latest status payload without blocking the camera loop."""
        if not self.endpoint or self._stop_event.is_set():
            return
        with self._lock:
            self._pending_payload = payload
        self._wake_event.set()

    def _run(self) -> None:
        session = requests.Session()
        try:
            while not self._stop_event.is_set():
                self._wake_event.wait(timeout=0.5)
                self._wake_event.clear()

                with self._lock:
                    payload = self._pending_payload
                    self._pending_payload = None

                if payload is None:
                    continue

                try:
                    session.post(self.endpoint, json=payload, timeout=self.timeout)
                except requests.RequestException:
                    # Server may be offline in Phase 1 standalone mode; ignore safely.
                    pass
        finally:
            session.close()

    def close(self) -> None:
        """Stop the background reporter thread cleanly."""
        self._stop_event.set()
        self._wake_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None


def post_status_update(
    server_url: str,
    seat_id: str,
    secret_id: str,
    result: ActivityResult,
    person_detected: bool,
    ram_count: int,
    latency_ms: float = 0.0,
) -> None:
    """Safely send JSON status to server_url without crashing if server is off."""
    if not server_url:
        return

    endpoint = f"{server_url.rstrip('/')}/api/status"
    payload = build_status_payload(
        seat_id=seat_id,
        secret_id=secret_id,
        result=result,
        person_detected=person_detected,
        ram_count=ram_count,
        latency_ms=latency_ms,
    )
    try:
        requests.post(endpoint, json=payload, timeout=0.5)
    except requests.RequestException:
        # Server may be offline in Phase 1 standalone mode; ignore safely.
        pass


def run_detector(config_path: Optional[Path] = None) -> int:
    """Run the live BusinessSaver detector loop."""
    config = load_config(config_path)
    seat_id = str(config.get("seat_id", "Seat-01"))
    server_url = str(config.get("server_url", "http://127.0.0.1:8000"))
    purge_seconds = float(config.get("frame_purge_seconds", 5))
    person_conf = max(
        SCENE_PERSON_CONFIDENCE,
        float(config.get("scene_person_confidence", SCENE_PERSON_CONFIDENCE)),
    )
    monitor_conf = max(
        MIN_MONITOR_CONFIDENCE,
        float(config.get("monitor_confidence", MIN_MONITOR_CONFIDENCE)),
    )
    phone_conf = max(
        MIN_PHONE_CONFIDENCE,
        float(config.get("phone_confidence", MIN_PHONE_CONFIDENCE)),
    )
    monitor_roi = parse_monitor_roi(config.get("monitor_roi"))

    privacy = PrivacyManager(seat_id=seat_id, frame_purge_seconds=purge_seconds)
    lstm_predictor = LSTMPosturePredictor()
    classifier = ActivityClassifier(
        demo_mode=bool(config.get("demo_mode", True)),
        lstm_predictor=lstm_predictor,
        lstm_confidence_threshold=float(
            config.get("lstm_confidence_threshold", DEFAULT_LSTM_CONFIDENCE_THRESHOLD)
        ),
    )
    monitor_tracker = MonitorTracker()
    phone_hold = PhoneHoldTracker(hold_seconds=PHONE_HOLD_SECONDS)

    if lstm_predictor.is_available:
        print(
            f"[Detector] LSTM posture model loaded on CPU "
            f"(seq_len={lstm_predictor.seq_len}, classes={len(lstm_predictor.classes)})."
        )
    else:
        print("[Detector] LSTM model files missing/unavailable; using geometric rules fallback.")

    print("[Detector] Loading YOLOv8n and MediaPipe Pose...")
    yolo_source = str(YOLO_MODEL_PATH) if YOLO_MODEL_PATH.exists() else "yolov8n.pt"
    yolo_model = YOLO(yolo_source)
    pose_estimator = PoseEstimator()

    camera = CameraSource(config_path=config_path)
    if not camera.open():
        pose_estimator.close()
        return 1

    reporter = AsyncStatusReporter(server_url=server_url)
    last_print_time = 0.0
    last_post_time = 0.0
    last_state: Optional[ActivityState] = None
    last_reason: Optional[str] = None
    frame_idx = 0
    last_detections = SceneDetections(person_box=None, objects=(), monitors=())
    tracked_monitor: Optional[DetectedObject] = None

    print(
        "[Detector] Running. Keys: [m] Lock Monitor ROI, [r] Reset Auto, [q] Quit."
    )
    try:
        while True:
            ok, raw_frame = camera.read()
            if not ok or raw_frame is None:
                print("[Detector] Failed to read frame from camera_source. Exiting.")
                break

            infer_start = time.perf_counter()

            # Resize to <= 640px wide keeping aspect ratio before AI inference
            proc_frame = resize_frame_max_width(raw_frame, MAX_INFERENCE_WIDTH)
            del raw_frame

            # Keep processed frame strictly in RAM during inference
            privacy.hold_frame_in_ram(proc_frame)
            privacy.purge_expired_frames()

            secret_id = privacy.get_secret_id()

            # Run YOLOv8n (imgsz=640) every 3rd frame and reuse latest boxes in between
            ran_yolo = (frame_idx % YOLO_DETECT_INTERVAL) == 0
            if ran_yolo:
                last_detections = detect_scene_objects(
                    yolo_model,
                    proc_frame,
                    person_conf_threshold=person_conf,
                    object_conf_threshold=monitor_conf,
                    imgsz=YOLO_IMGSZ,
                    phone_conf_threshold=phone_conf,
                    enable_person_crop=True,
                )
                tracked_monitor = monitor_tracker.update(
                    last_detections.monitors,
                    last_detections.person_box,
                    frame=proc_frame,
                    monitor_roi=monitor_roi,
                    frame_shape=proc_frame.shape,
                )
            elif monitor_roi is not None:
                tracked_monitor = monitor_roi_to_detected_object(
                    monitor_roi, proc_frame.shape
                )
            frame_idx += 1

            detections = last_detections
            person_box = detections.person_box
            person_detected = person_box is not None

            landmarks = pose_estimator.detect(proc_frame) if person_detected else None
            raw_keypoints = (
                extract_pose_keypoints(landmarks)
                if landmarks is not None
                else None
            )
            phone_near, _, highlighted_objects = classify_near_objects(
                detections,
                raw_keypoints,
                proc_frame.shape,
                frame=proc_frame,
                monitor_roi=monitor_roi,
            )
            effective_phone_near = phone_hold.update(phone_near, person_detected)
            monitor_obj = tracked_monitor
            monitor_detected, monitor_dx, monitor_dy = compute_monitor_offset(
                monitor_obj, raw_keypoints, person_box, proc_frame.shape
            )

            result = classifier.update(
                person_detected=person_detected,
                landmarks=landmarks,
                phone_detected=effective_phone_near,
                monitor_detected=monitor_detected,
                monitor_dx=monitor_dx,
                monitor_dy=monitor_dy,
            )

            latency_ms = round((time.perf_counter() - infer_start) * 1000.0, 2)

            # Clear frame from RAM right after inference (ram_buffer_count -> 0)
            privacy.clear_ram_buffer()
            ram_count = privacy.ram_buffer_count

            now = time.monotonic()
            state_or_reason_changed = (
                result.state != last_state or result.reason != last_reason
            )
            if (now - last_print_time) >= 1.0 or state_or_reason_changed:
                ai_tag = format_ai_source_label(result, with_prefix=False)
                print(
                    f"[BusinessSaver] SecretID={secret_id} | "
                    f"Status={result.state.value} ({result.reason}) | "
                    f"AI={ai_tag} | "
                    f"Hint={result.debug_hint} | "
                    f"Latency={latency_ms:.0f}ms | RAM buffer count={ram_count}"
                )
                last_print_time = now

            if (now - last_post_time) >= STATUS_POST_INTERVAL_SECONDS or state_or_reason_changed:
                payload = build_status_payload(
                    seat_id=seat_id,
                    secret_id=secret_id,
                    result=result,
                    person_detected=person_detected,
                    ram_count=ram_count,
                    latency_ms=latency_ms,
                )
                reporter.enqueue(payload)
                last_post_time = now

            last_state = result.state
            last_reason = result.reason

            preview = draw_preview_overlay(
                proc_frame,
                seat_id=seat_id,
                secret_id=secret_id,
                result=result,
                person_box=person_box,
                ram_count=ram_count,
                highlighted_objects=highlighted_objects,
                latency_ms=latency_ms,
                monitor_box=monitor_obj,
                monitor_locked=monitor_roi is not None,
            )
            cv2.imshow(DETECTOR_WINDOW_NAME, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("m"), ord("M")):
                new_roi = prompt_select_monitor_roi(
                    DETECTOR_WINDOW_NAME, proc_frame, config_path=config_path
                )
                if new_roi is not None:
                    monitor_roi = new_roi
                    monitor_tracker.reset()
                    tracked_monitor = monitor_roi_to_detected_object(
                        monitor_roi, proc_frame.shape
                    )
            elif key in (ord("r"), ord("R")):
                save_monitor_roi(None, config_path=config_path)
                monitor_roi = None
                monitor_tracker.reset()
                tracked_monitor = None
                print("[Detector] Reset monitor_roi to null (auto-detect mode).")
    except KeyboardInterrupt:
        print("\n[Detector] Stopped by user.")
    finally:
        reporter.close()
        privacy.clear_ram_buffer()
        camera.release()
        pose_estimator.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run_detector())
