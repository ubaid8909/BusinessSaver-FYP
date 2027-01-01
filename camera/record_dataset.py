"""Standalone Phase 2 pose dataset recorder for BusinessSaver (US-09).

Reuses:
- CameraSource from config.json
- 640px max-width frame resize
- YOLOv8n monitor (tv=62, laptop=63) + person (0) + cell phone (67) detection
- 13 upper-body MediaPipe Pose keypoints
- Strict privacy: zero images/videos saved, RAM-only frames, arm/shoulder skeleton only

Saves ONLY anonymous numeric rows to data/pose_dataset.csv, appending cleanly
across sessions without overwriting existing data.
"""

from __future__ import annotations

import csv
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from camera.activity_classifier import (
    NUM_UPPER_BODY_KEYPOINTS,
    extract_pose_keypoints,
)
from camera.camera_source import (
    CameraSource,
    PROJECT_ROOT,
    load_config,
    parse_monitor_roi,
    save_monitor_roi,
)
from camera.detector import (
    DetectedObject,
    MAX_INFERENCE_WIDTH,
    MIN_OBJECT_CONFIDENCE,
    MIN_PERSON_CONFIDENCE,
    MonitorTracker,
    PRIVACY_SKELETON_EDGES,
    PRIVACY_SKELETON_JOINT_INDICES,
    PoseEstimator,
    SKELETON_BGR_COLOR,
    SceneDetections,
    YOLO_DETECT_INTERVAL,
    YOLO_IMGSZ,
    YOLO_MODEL_PATH,
    classify_near_objects,
    compute_monitor_offset,
    detect_scene_objects,
    monitor_roi_to_detected_object,
    prompt_select_monitor_roi,
    resize_frame_max_width,
)
from camera.privacy import PrivacyManager

RECORDER_WINDOW_NAME = "BusinessSaver - Pose Dataset Recorder"

DEFAULT_DATASET_REL_PATH = Path("data") / "pose_dataset.csv"
DEFAULT_DATASET_PATH = PROJECT_ROOT / DEFAULT_DATASET_REL_PATH

CLASS_KEY_MAP: dict[str, str] = {
    "1": "Seated-Active",
    "2": "Looking Away / Turned",
    "3": "Leaning / Head Down",
    "4": "Using Mobile Phone",
}
DATASET_LABELS: Tuple[str, ...] = tuple(CLASS_KEY_MAP.values())

KEYPOINT_COLUMNS: Tuple[str, ...] = tuple(
    col
    for idx in range(NUM_UPPER_BODY_KEYPOINTS)
    for col in (f"kp{idx}_x", f"kp{idx}_y", f"kp{idx}_vis")
)

DATASET_COLUMNS: Tuple[str, ...] = (
    "timestamp",
    "session_id",
    "label",
    "monitor_detected",
    "monitor_dx",
    "monitor_dy",
    *KEYPOINT_COLUMNS,
)


def resolve_dataset_path(output_path: Optional[Path] = None) -> Path:
    """Resolve dataset CSV path cleanly using portable relative pathlib paths."""
    if output_path is None:
        return DEFAULT_DATASET_PATH
    path = Path(output_path)
    if not path.is_absolute():
        return PROJECT_ROOT / path
    return path


def build_dataset_row(
    timestamp: str,
    session_id: str,
    label: str,
    monitor_detected: bool,
    monitor_dx: float,
    monitor_dy: float,
    keypoints: Optional[np.ndarray],
) -> list[Any]:
    """Format a single anonymous numeric dataset row matching DATASET_COLUMNS."""
    if label not in DATASET_LABELS:
        raise ValueError(f"Unsupported dataset label: {label!r}")

    mon_flag = 1 if monitor_detected else 0
    dx_val = round(float(monitor_dx), 6) if mon_flag else 0.0
    dy_val = round(float(monitor_dy), 6) if mon_flag else 0.0

    row: list[Any] = [
        str(timestamp),
        str(session_id),
        str(label),
        mon_flag,
        dx_val,
        dy_val,
    ]

    if keypoints is None:
        row.extend([0.0] * (NUM_UPPER_BODY_KEYPOINTS * 3))
    else:
        kp_arr = np.asarray(keypoints, dtype=np.float32)
        if kp_arr.shape != (NUM_UPPER_BODY_KEYPOINTS, 3):
            raise ValueError(
                f"Expected keypoints shape ({NUM_UPPER_BODY_KEYPOINTS}, 3), got {kp_arr.shape}"
            )
        for idx in range(NUM_UPPER_BODY_KEYPOINTS):
            row.append(round(float(kp_arr[idx, 0]), 6))
            row.append(round(float(kp_arr[idx, 1]), 6))
            row.append(round(float(kp_arr[idx, 2]), 6))

    return row


class PoseDatasetWriter:
    """Append-safe CSV writer for anonymous pose + monitor-offset rows."""

    def __init__(self, csv_path: Optional[Path] = None) -> None:
        self.csv_path = resolve_dataset_path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.counts: dict[str, int] = {label: 0 for label in DATASET_LABELS}
        self._load_existing_counts()

        needs_header = (
            not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        )
        self._file = self.csv_path.open("a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if needs_header:
            self._writer.writerow(DATASET_COLUMNS)
            self._file.flush()

    def _load_existing_counts(self) -> None:
        """Count pre-existing rows per class when appending to an existing CSV."""
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return
        try:
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    lbl = row.get("label")
                    if lbl in self.counts:
                        self.counts[lbl] += 1
        except OSError:
            pass

    @property
    def total_rows(self) -> int:
        """Total rows across all 4 activity classes."""
        return sum(self.counts.values())

    def append_sample(
        self,
        session_id: str,
        label: str,
        monitor_detected: bool,
        monitor_dx: float,
        monitor_dy: float,
        keypoints: np.ndarray,
        timestamp: Optional[str] = None,
    ) -> list[Any]:
        """Write one numeric pose row to CSV and flush safely."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        row = build_dataset_row(
            timestamp=ts,
            session_id=session_id,
            label=label,
            monitor_detected=monitor_detected,
            monitor_dx=monitor_dx,
            monitor_dy=monitor_dy,
            keypoints=keypoints,
        )
        self._writer.writerow(row)
        self._file.flush()
        self.counts[label] = self.counts.get(label, 0) + 1
        return row

    def close(self) -> None:
        """Flush and close the underlying CSV file handle."""
        if self._file is not None and not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> "PoseDatasetWriter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def draw_recorder_preview(
    frame: np.ndarray,
    active_label: Optional[str],
    counts: Mapping[str, int],
    session_id: str,
    person_box: Optional[Tuple[int, int, int, int, float]],
    monitor_box: Optional[DetectedObject],
    monitor_detected: bool,
    monitor_dx: float,
    monitor_dy: float,
    keypoints: Optional[np.ndarray],
    highlighted_objects: Sequence[DetectedObject] = (),
    monitor_locked: bool = False,
) -> np.ndarray:
    """Render privacy-safe video frame + big readable recorder controls panel."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Draw monitor box (cyan-yellow) and person box
    if monitor_box is not None:
        mx1, my1, mx2, my2 = monitor_box.box
        is_locked = monitor_locked or monitor_box.label == "locked"
        mon_color = (255, 220, 40) if is_locked else (235, 195, 40)
        mon_title = (
            "Monitor (LOCKED)"
            if is_locked
            else f"Monitor ({monitor_box.label}) {monitor_box.conf:.2f}"
        )
        cv2.rectangle(canvas, (mx1, my1), (mx2, my2), mon_color, 2)
        cv2.putText(
            canvas,
            mon_title,
            (mx1, max(20, my1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            mon_color,
            2,
        )

    for obj in highlighted_objects:
        ox1, oy1, ox2, oy2 = obj.box
        cv2.rectangle(canvas, (ox1, oy1), (ox2, oy2), (0, 215, 255), 2)
        cv2.putText(
            canvas,
            f"{obj.label} {obj.conf:.2f}",
            (ox1, max(20, oy1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 215, 255),
            2,
        )

    if person_box is not None:
        px1, py1, px2, py2, conf = person_box
        box_color = (60, 210, 60) if active_label else (180, 180, 180)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), box_color, 2)
        cv2.putText(
            canvas,
            f"Person {conf:.2f}",
            (px1, max(20, py1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            box_color,
            2,
        )

    # Strict privacy rule: draw GREEN skeleton ONLY on shoulders, elbows, wrists (no face dots)
    if keypoints is not None:
        pts: dict[int, Tuple[int, int]] = {}
        for idx in PRIVACY_SKELETON_JOINT_INDICES:
            if idx < len(keypoints):
                x_norm, y_norm, vis = keypoints[idx]
                if float(vis) >= 0.35:
                    px = int(np.clip(float(x_norm) * w, 0, max(0, w - 1)))
                    py = int(np.clip(float(y_norm) * h, 0, max(0, h - 1)))
                    pts[idx] = (px, py)

        for a, b in PRIVACY_SKELETON_EDGES:
            if a in pts and b in pts:
                cv2.line(canvas, pts[a], pts[b], SKELETON_BGR_COLOR, 2)

        for px, py in pts.values():
            cv2.circle(canvas, (px, py), 4, (255, 255, 255), -1)
            cv2.circle(canvas, (px, py), 2, SKELETON_BGR_COLOR, -1)

    panel_w = max(w, 640)
    if w < panel_w:
        pad_right = panel_w - w
        canvas = cv2.copyMakeBorder(
            canvas, 0, 0, 0, pad_right, cv2.BORDER_CONSTANT, value=(18, 18, 18)
        )

    panel_h = 250
    panel = np.full((panel_h, panel_w, 3), (22, 24, 28), dtype=np.uint8)

    if active_label is not None:
        cv2.circle(panel, (24, 28), 10, (50, 50, 240), -1)
        status_text = f"RECORDING: {active_label}"
        status_color = (80, 235, 80)
    else:
        cv2.rectangle(panel, (15, 19), (33, 37), (0, 200, 255), -1)
        status_text = "PAUSED - Press 1, 2, 3, or 4 to Record"
        status_color = (0, 215, 255)

    cv2.putText(
        panel,
        status_text,
        (44, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        status_color,
        2,
    )

    is_locked = monitor_locked or (
        monitor_box is not None and monitor_box.label == "locked"
    )
    mon_mode = "LOCKED" if is_locked else "AUTO"
    mon_text = (
        f"Monitor ({mon_mode}): YES (dx={monitor_dx:+.2f}, dy={monitor_dy:+.2f})"
        if monitor_detected
        else f"Monitor ({mon_mode}): NOT VISIBLE (dx=0.00, dy=0.00)"
    )
    pose_text = "Pose: 13 Keypoints OK" if keypoints is not None else "Pose: Waiting for person..."
    cv2.putText(
        panel,
        f"{mon_text}  |  {pose_text}",
        (16, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (225, 225, 225),
        1,
    )

    y_row = 100
    for key_num, lbl in CLASS_KEY_MAP.items():
        cnt = int(counts.get(lbl, 0))
        is_active = active_label == lbl
        row_color = (80, 245, 80) if is_active else (235, 235, 235)
        prefix = ">> " if is_active else "   "
        cv2.putText(
            panel,
            f"{prefix}[{key_num}] {lbl:<22} : {cnt} rows",
            (16, y_row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            row_color,
            2 if is_active else 1,
        )
        y_row += 28

    cv2.putText(
        panel,
        "[0/Space] Pause  |  [m] Lock Monitor  |  [r] Reset Auto  |  [q] Quit",
        (16, 218),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 215, 255),
        2,
    )

    total_rows = sum(int(counts.get(lbl, 0)) for lbl in DATASET_LABELS)
    cv2.putText(
        panel,
        f"CSV: data/pose_dataset.csv | Session: {session_id} | Total: {total_rows} | 0 images saved",
        (16, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (175, 175, 175),
        1,
    )

    return np.vstack([canvas, panel])


def run_recorder(
    config_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> int:
    """Run the interactive BusinessSaver pose dataset recorder."""
    config = load_config(config_path)
    seat_id = str(config.get("seat_id", "Seat-01"))
    purge_seconds = float(config.get("frame_purge_seconds", 5))
    person_conf = max(
        MIN_PERSON_CONFIDENCE,
        float(config.get("person_confidence", MIN_PERSON_CONFIDENCE)),
    )
    object_conf = max(
        MIN_OBJECT_CONFIDENCE,
        float(config.get("object_confidence", MIN_OBJECT_CONFIDENCE)),
    )
    monitor_roi = parse_monitor_roi(config.get("monitor_roi"))

    session_id = f"sess-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    privacy = PrivacyManager(seat_id=seat_id, frame_purge_seconds=purge_seconds)
    monitor_tracker = MonitorTracker()

    print("[DatasetRecorder] Loading YOLOv8n and MediaPipe Pose...")
    yolo_source = str(YOLO_MODEL_PATH) if YOLO_MODEL_PATH.exists() else "yolov8n.pt"
    yolo_model = YOLO(yolo_source)
    pose_estimator = PoseEstimator()

    camera = CameraSource(config_path=config_path)
    if not camera.open():
        pose_estimator.close()
        return 1

    dataset_writer = PoseDatasetWriter(output_path)
    active_label: Optional[str] = None
    frame_idx = 0
    last_detections = SceneDetections(person_box=None, objects=(), monitors=())
    tracked_monitor: Optional[DetectedObject] = None

    print(f"[DatasetRecorder] Output CSV: {dataset_writer.csv_path}")
    print(
        "[DatasetRecorder] Controls: 1=Seated-Active, 2=Looking Away / Turned, "
        "3=Leaning / Head Down, 4=Using Mobile Phone, 0/Space=Pause, "
        "m=Lock Monitor ROI, r=Reset Auto, q=Save & Quit"
    )

    try:
        while True:
            ok, raw_frame = camera.read()
            if not ok or raw_frame is None:
                print("[DatasetRecorder] Failed to read frame from camera_source. Exiting.")
                break

            proc_frame = resize_frame_max_width(raw_frame, MAX_INFERENCE_WIDTH)
            del raw_frame

            privacy.hold_frame_in_ram(proc_frame)
            privacy.purge_expired_frames()

            if (frame_idx % YOLO_DETECT_INTERVAL) == 0:
                last_detections = detect_scene_objects(
                    yolo_model,
                    proc_frame,
                    person_conf_threshold=person_conf,
                    object_conf_threshold=object_conf,
                    imgsz=YOLO_IMGSZ,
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
            keypoints = (
                extract_pose_keypoints(landmarks)
                if landmarks is not None
                else None
            )
            _, _, highlighted_objects = classify_near_objects(
                detections,
                keypoints,
                proc_frame.shape,
                frame=proc_frame,
                monitor_roi=monitor_roi,
            )
            monitor_obj = tracked_monitor
            monitor_detected, monitor_dx, monitor_dy = compute_monitor_offset(
                monitor_obj, keypoints, person_box, proc_frame.shape
            )

            privacy.clear_ram_buffer()

            if active_label is not None and keypoints is not None:
                dataset_writer.append_sample(
                    session_id=session_id,
                    label=active_label,
                    monitor_detected=monitor_detected,
                    monitor_dx=monitor_dx,
                    monitor_dy=monitor_dy,
                    keypoints=keypoints,
                )

            preview = draw_recorder_preview(
                proc_frame,
                active_label=active_label,
                counts=dataset_writer.counts,
                session_id=session_id,
                person_box=person_box,
                monitor_box=monitor_obj,
                monitor_detected=monitor_detected,
                monitor_dx=monitor_dx,
                monitor_dy=monitor_dy,
                keypoints=keypoints,
                highlighted_objects=highlighted_objects,
                monitor_locked=monitor_roi is not None,
            )
            cv2.imshow(RECORDER_WINDOW_NAME, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("0"), ord(" ")):
                active_label = None
            elif key in (ord("m"), ord("M")):
                new_roi = prompt_select_monitor_roi(
                    RECORDER_WINDOW_NAME, proc_frame, config_path=config_path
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
                print("[DatasetRecorder] Reset monitor_roi to null (auto-detect mode).")
            elif chr(key) in CLASS_KEY_MAP if key < 256 else False:
                active_label = CLASS_KEY_MAP[chr(key)]
    except KeyboardInterrupt:
        print("\n[DatasetRecorder] Stopped by user.")
    finally:
        dataset_writer.close()
        privacy.clear_ram_buffer()
        camera.release()
        pose_estimator.close()
        cv2.destroyAllWindows()
        print(
            f"[DatasetRecorder] Saved dataset cleanly to {dataset_writer.csv_path} "
            f"(Total rows: {dataset_writer.total_rows})."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(run_recorder())
