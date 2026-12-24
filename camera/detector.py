"""Main BusinessSaver Phase 1 detector pipeline.

Combines:
- CameraSource (background latest-frame grabber for live streams; frame-by-frame for .mp4)
- Frame resizing to max 640px width before AI inference
- YOLOv8n (yolov8n.pt, imgsz=320, every 3rd frame) for person, cell phone (67), book (73)
- MediaPipe Pose (13 upper-body keypoints via installed MediaPipe API)
- PrivacyManager (daily-rotating SHA-256 ID, RAM-only buffer purged <= 5s)
- Privacy-safe preview (skeleton drawn only on shoulders, elbows, and wrists)
- ActivityClassifier (facing-monitor GREEN vs distracted YELLOW / away RED)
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
from typing import Any, Optional, Sequence, Tuple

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
from camera.camera_source import CameraSource, PROJECT_ROOT, load_config
from camera.privacy import PrivacyManager, anonymize_and_purge_frame

YOLO_MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"
POSE_MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# Performance & inference tuning constants
MAX_INFERENCE_WIDTH = 640
YOLO_IMGSZ = 320
YOLO_DETECT_INTERVAL = 3
STATUS_POST_INTERVAL_SECONDS = 0.5

# Enforced YOLOv8n minimum confidence thresholds
MIN_PERSON_CONFIDENCE = 0.50
MIN_OBJECT_CONFIDENCE = 0.35

# Built-in YOLOv8n COCO class IDs
PERSON_CLASS_ID = 0
CELL_PHONE_CLASS_ID = 67
BOOK_CLASS_ID = 73
DISTRACTED_OBJECT_CLASS_LABELS = {
    CELL_PHONE_CLASS_ID: "cell phone",
    BOOK_CLASS_ID: "book",
}
DETECTED_COCO_CLASSES = [
    PERSON_CLASS_ID,
    CELL_PHONE_CLASS_ID,
    BOOK_CLASS_ID,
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
) -> Any:
    """Invoke yolo_model.predict passing imgsz=320 when supported by the model."""
    kwargs: dict[str, Any] = {
        "classes": DETECTED_COCO_CLASSES,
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


def detect_scene_objects(
    yolo_model: YOLO,
    frame: np.ndarray,
    person_conf_threshold: float = MIN_PERSON_CONFIDENCE,
    object_conf_threshold: float = MIN_OBJECT_CONFIDENCE,
    imgsz: int = YOLO_IMGSZ,
) -> SceneDetections:
    """Detect the primary person plus cell phone (67) and book (73) in one pass."""
    effective_person_conf = max(MIN_PERSON_CONFIDENCE, float(person_conf_threshold))
    effective_object_conf = max(MIN_OBJECT_CONFIDENCE, float(object_conf_threshold))
    min_conf = min(effective_person_conf, effective_object_conf)
    results = _run_yolo_predict(yolo_model, frame, min_conf=min_conf, imgsz=imgsz)
    if not results:
        return SceneDetections(person_box=None, objects=())

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return SceneDetections(person_box=None, objects=())

    best_person: Optional[Tuple[int, int, int, int, float]] = None
    best_person_conf = -1.0
    detected_objects: list[DetectedObject] = []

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
        elif cls_id in DISTRACTED_OBJECT_CLASS_LABELS and conf >= effective_object_conf:
            detected_objects.append(
                DetectedObject(
                    class_id=cls_id,
                    label=DISTRACTED_OBJECT_CLASS_LABELS[cls_id],
                    box=(x1, y1, x2, y2),
                    conf=conf,
                )
            )

    return SceneDetections(person_box=best_person, objects=tuple(detected_objects))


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
    """Return True if a detected phone or book is within or close to the person box."""
    if person_box is None:
        return False

    px1, py1, px2, py2, _ = person_box
    pw = max(1, px2 - px1)
    ph = max(1, py2 - py1)
    pad_x = int(0.25 * pw)
    pad_y = int(0.20 * ph)
    expanded_person = (px1 - pad_x, py1 - pad_y, px2 + pad_x, py2 + pad_y)
    return _boxes_overlap(object_box, expanded_person)


is_phone_near_person = is_object_near_person
is_book_near_person = is_object_near_person


def classify_near_objects(
    detections: SceneDetections,
    keypoints: Optional[np.ndarray] = None,
    frame_shape: Tuple[int, ...] = (),
) -> Tuple[bool, bool, Tuple[DetectedObject, ...]]:
    """Evaluate which detected YOLO objects (phone/book) are near the monitored person."""
    del keypoints, frame_shape  # kept in signature for clean pipeline compatibility
    if detections.person_box is None:
        return False, False, ()

    phone_near = False
    book_near = False
    highlighted: list[DetectedObject] = []

    for obj in detections.objects:
        if obj.class_id == CELL_PHONE_CLASS_ID and is_phone_near_person(
            obj.box, detections.person_box
        ):
            phone_near = True
            highlighted.append(obj)
        elif obj.class_id == BOOK_CLASS_ID and is_book_near_person(
            obj.box, detections.person_box
        ):
            book_near = True
            highlighted.append(obj)

    return phone_near, book_near, tuple(highlighted)


def draw_preview_overlay(
    frame: np.ndarray,
    seat_id: str,
    secret_id: str,
    result: ActivityResult,
    person_box: Optional[Tuple[int, int, int, int, float]],
    ram_count: int,
    highlighted_objects: Sequence[DetectedObject] = (),
    latency_ms: float = 0.0,
) -> np.ndarray:
    """Render privacy-safe preview overlays without writing anything to disk.

    Draws green skeleton dots and lines ONLY on shoulders, elbows, and wrists (never the face).
    """
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    color = STATUS_BGR_COLORS[result.state]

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
    hint_text = (result.debug_hint or "Facing monitor")[:52]
    cv2.putText(
        canvas,
        f"{seat_id} | {result.state.value}: {result.reason} | {timer_text}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        color,
        2,
    )
    cv2.putText(
        canvas,
        f"Hint: {hint_text}",
        (10, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (235, 235, 235),
        1,
    )
    cv2.putText(
        canvas,
        f"Latency: {latency_ms:.0f}ms | ID: {secret_id[:10]}.. | RAM: {ram_count} (0 saved) | 'q' quit",
        (10, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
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
        MIN_PERSON_CONFIDENCE, float(config.get("person_confidence", MIN_PERSON_CONFIDENCE))
    )
    object_conf = max(
        MIN_OBJECT_CONFIDENCE, float(config.get("object_confidence", MIN_OBJECT_CONFIDENCE))
    )

    privacy = PrivacyManager(seat_id=seat_id, frame_purge_seconds=purge_seconds)
    classifier = ActivityClassifier.from_config(config)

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
    last_detections = SceneDetections(person_box=None, objects=())

    print("[Detector] Running. Press 'q' in the preview window to quit.")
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

            # Run YOLOv8n (imgsz=320) every 3rd frame and reuse latest boxes in between
            if (frame_idx % YOLO_DETECT_INTERVAL) == 0:
                last_detections = detect_scene_objects(
                    yolo_model,
                    proc_frame,
                    person_conf_threshold=person_conf,
                    object_conf_threshold=object_conf,
                    imgsz=YOLO_IMGSZ,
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
            phone_near, book_near, highlighted_objects = classify_near_objects(
                detections, raw_keypoints, proc_frame.shape
            )

            result = classifier.update(
                person_detected=person_detected,
                landmarks=landmarks,
                phone_detected=phone_near,
                book_detected=book_near,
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
                print(
                    f"[BusinessSaver] SecretID={secret_id} | "
                    f"Status={result.state.value} ({result.reason}) | "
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
            )
            cv2.imshow("BusinessSaver - Live Monitor", preview)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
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
