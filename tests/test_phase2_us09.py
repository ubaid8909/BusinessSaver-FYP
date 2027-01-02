"""Phase 2 (US-09) tests: monitor-facing logic, removed book class, and dataset recorder."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera.activity_classifier import (  # noqa: E402
    ActivityClassifier,
    ActivityState,
    NUM_UPPER_BODY_KEYPOINTS,
)
from camera.camera_source import (  # noqa: E402
    load_config,
    parse_monitor_roi,
    save_monitor_roi,
)
from camera.detector import (  # noqa: E402
    CELL_PHONE_CLASS_ID,
    DETECTED_COCO_CLASSES,
    DetectedObject,
    LAPTOP_CLASS_ID,
    MonitorTracker,
    PERSON_CLASS_ID,
    SceneDetections,
    TV_CLASS_ID,
    classify_near_objects,
    compute_monitor_offset,
    detect_scene_objects,
    measure_box_screen_brightness,
    select_primary_monitor,
)
from camera.record_dataset import (  # noqa: E402
    CLASS_KEY_MAP,
    DATASET_COLUMNS,
    PoseDatasetWriter,
    draw_recorder_preview,
)


class _FakeBoxes:
    def __init__(self, items: list[tuple[int, float, list[float]]]) -> None:
        self.cls = np.array([it[0] for it in items], dtype=np.float32)
        self.conf = np.array([it[1] for it in items], dtype=np.float32)
        self.xyxy = np.array([it[2] for it in items], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.cls)


class _FakeYolo:
    def __init__(self, items: list[tuple[int, float, list[float]]]) -> None:
        self._items = items

    def predict(self, frame, classes=None, conf=0.35, imgsz=320, verbose=False):
        filtered = [
            it
            for it in self._items
            if (classes is None or it[0] in classes) and it[1] >= conf
        ]
        return [SimpleNamespace(boxes=_FakeBoxes(filtered))]


def _make_upright_kps() -> np.ndarray:
    return np.array(
        [
            [0.50, 0.25, 0.95],  # 0: nose
            [0.46, 0.25, 0.95],  # 1: L_ear
            [0.54, 0.25, 0.95],  # 2: R_ear
            [0.38, 0.48, 0.95],  # 3: L_shoulder
            [0.62, 0.48, 0.95],  # 4: R_shoulder
            [0.34, 0.65, 0.95],  # 5: L_elbow
            [0.66, 0.65, 0.95],  # 6: R_elbow
            [0.42, 0.72, 0.95],  # 7: L_wrist
            [0.58, 0.72, 0.95],  # 8: R_wrist
            [0.44, 0.74, 0.95],  # 9: L_index
            [0.56, 0.74, 0.95],  # 10: R_index
            [0.42, 0.85, 0.95],  # 11: L_hip
            [0.58, 0.85, 0.95],  # 12: R_hip
        ],
        dtype=np.float32,
    )


def test_coco_classes_keep_only_person_phone_and_monitors() -> None:
    assert set(DETECTED_COCO_CLASSES) == {
        PERSON_CLASS_ID,
        TV_CLASS_ID,
        LAPTOP_CLASS_ID,
        CELL_PHONE_CLASS_ID,
    }
    assert 73 not in DETECTED_COCO_CLASSES

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    fake = _FakeYolo(
        [
            (PERSON_CLASS_ID, 0.90, [40, 30, 180, 230]),
            (TV_CLASS_ID, 0.82, [200, 50, 300, 150]),
            (LAPTOP_CLASS_ID, 0.75, [190, 130, 280, 210]),
            (CELL_PHONE_CLASS_ID, 0.68, [90, 140, 120, 180]),
            (73, 0.95, [80, 150, 150, 200]),  # book must never be returned
        ]
    )
    det = detect_scene_objects(fake, frame)
    assert det.person_box is not None
    assert len(det.monitors) == 2
    assert len(det.objects) == 1 and det.objects[0].class_id == CELL_PHONE_CLASS_ID


def test_monitor_facing_and_no_monitor_fallback() -> None:
    clf = ActivityClassifier(demo_mode=True)
    kps = _make_upright_kps()

    # Side view facing right-side monitor -> GREEN
    side_right = kps.copy()
    side_right[0, 0] = 0.36
    side_right[1, 0] = 0.28
    side_right[2, 2] = 0.10
    side_right[3, 0] = 0.25
    side_right[4, 0] = 0.33
    assert (
        clf.update(True, side_right, timestamp=0.0, monitor_detected=True, monitor_dx=0.40).state
        == ActivityState.GREEN
    )
    assert (
        clf.update(True, side_right, timestamp=4.0, monitor_detected=True, monitor_dx=0.40).state
        == ActivityState.GREEN
    )

    # Turned left away from right-side monitor -> flush 5-kp + 7-posture smoothers -> YELLOW -> RED
    turned_left = side_right.copy()
    turned_left[0, 0] = 0.23
    turned_left[2, 2] = 0.90
    turned_left[2, 0] = 0.32
    for step in range(9):
        clf.update(
            True, turned_left, timestamp=5.0 + 0.1 * step, monitor_detected=True, monitor_dx=0.40
        )
    res_y = clf.update(True, turned_left, timestamp=9.0, monitor_detected=True, monitor_dx=0.40)
    assert res_y.state == ActivityState.YELLOW and res_y.reason == "Looking Away / Turned"
    res_r = clf.update(True, turned_left, timestamp=16.0, monitor_detected=True, monitor_dx=0.40)
    assert res_r.state == ActivityState.RED and res_r.reason == "Looking Away / Turned"

    # No monitor visible fallback -> front-facing stays GREEN
    clf_fb = ActivityClassifier(demo_mode=True)
    for t in (0.0, 2.0, 5.0):
        r = clf_fb.update(True, kps, timestamp=t, monitor_detected=False)
        assert r.state == ActivityState.GREEN and r.reason == "Seated-Active"


def test_record_dataset_writes_and_appends_valid_csv_rows() -> None:
    assert len(DATASET_COLUMNS) == 6 + NUM_UPPER_BODY_KEYPOINTS * 3
    assert CLASS_KEY_MAP == {
        "1": "Seated-Active",
        "2": "Looking Away / Turned",
        "3": "Leaning / Head Down",
        "4": "Using Mobile Phone",
    }

    kps = _make_upright_kps()
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = Path(tmp_dir) / "data" / "pose_dataset.csv"

        # Session 1: auto-creates parent dir, writes header + 2 rows
        with PoseDatasetWriter(csv_path) as writer1:
            writer1.append_sample(
                session_id="sess-1",
                label="Seated-Active",
                monitor_detected=True,
                monitor_dx=0.25,
                monitor_dy=-0.05,
                keypoints=kps,
            )
            writer1.append_sample(
                session_id="sess-1",
                label="Looking Away / Turned",
                monitor_detected=False,
                monitor_dx=0.0,
                monitor_dy=0.0,
                keypoints=kps,
            )
            assert writer1.total_rows == 2

        # Session 2: appends cleanly without overwriting or duplicating header
        with PoseDatasetWriter(csv_path) as writer2:
            assert writer2.counts["Seated-Active"] == 1
            assert writer2.counts["Looking Away / Turned"] == 1
            writer2.append_sample(
                session_id="sess-2",
                label="Using Mobile Phone",
                monitor_detected=True,
                monitor_dx=-0.18,
                monitor_dy=0.10,
                keypoints=kps,
            )
            assert writer2.total_rows == 3

        with csv_path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        assert rows[0] == list(DATASET_COLUMNS)
        assert len(rows) == 4  # 1 header + 3 data rows
        assert rows[1][1] == "sess-1" and rows[1][2] == "Seated-Active" and rows[1][3] == "1"
        assert rows[2][1] == "sess-1" and rows[2][2] == "Looking Away / Turned" and rows[2][3] == "0"
        assert rows[3][1] == "sess-2" and rows[3][2] == "Using Mobile Phone" and rows[3][3] == "1"

        # Verify preview renders cleanly without drawing face dots
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        preview = draw_recorder_preview(
            blank,
            active_label="Seated-Active",
            counts={"Seated-Active": 1, "Looking Away / Turned": 1, "Leaning / Head Down": 0, "Using Mobile Phone": 1},
            session_id="sess-2",
            person_box=None,
            monitor_box=None,
            monitor_detected=False,
            monitor_dx=0.0,
            monitor_dy=0.0,
            keypoints=kps,
        )
        assert preview.shape[1] == 640 and preview.shape[0] == 240 + 250
        # Nose at (0.50*320=160, 0.25*240=60) must remain dark (0,0,0) for privacy
        assert np.all(preview[60, 160] == 0)


def test_compute_monitor_offset_helper() -> None:
    kps = _make_upright_kps()
    mon_det, dx, dy = compute_monitor_offset(None, kps, None, (240, 320, 3))
    assert (mon_det, dx, dy) == (False, 0.0, 0.0)


def test_bright_monitor_chosen_over_closer_dark_pc_case() -> None:
    # Frame: 240x320 dark room
    frame = np.full((240, 320, 3), 15, dtype=np.uint8)
    # Person seated on the left/center
    person_box = (30, 30, 130, 230, 0.92)
    # Dark glass PC tower right next to the person (higher YOLO conf, closer to person),
    # with only a tiny bright RGB fan spot inside
    pc_case = DetectedObject(TV_CLASS_ID, "tv", (135, 60, 195, 190), 0.89)
    frame[115:128, 158:172] = (230, 120, 255)  # small RGB fan highlight (< 10% inner area)

    # Real glowing monitor further to the right (lower conf, farther from person)
    real_monitor = DetectedObject(TV_CLASS_ID, "tv", (210, 50, 310, 135), 0.68)
    frame[56:129, 218:302] = (205, 200, 190)

    pc_lum, pc_bright = measure_box_screen_brightness(frame, pc_case.box)
    mon_lum, mon_bright = measure_box_screen_brightness(frame, real_monitor.box)
    assert mon_lum > 150.0 and mon_bright > 0.80
    assert pc_lum < 45.0 and pc_bright < 0.20

    chosen = select_primary_monitor([pc_case, real_monitor], person_box, frame=frame)
    assert chosen == real_monitor

    # MonitorTracker smooths small jitter and ignores a single-frame jump back to PC case
    tracker = MonitorTracker(alpha=0.5, switch_confirmations=3, max_missing_updates=1)
    first = tracker.update([pc_case, real_monitor], person_box, frame=frame)
    assert first is not None and first.box == real_monitor.box

    # Single-frame spike where only pc_case is reported must NOT jump onto pc_case immediately
    held = tracker.update([pc_case], person_box, frame=frame)
    assert held is not None and held.box == real_monitor.box


def test_saved_monitor_roi_overrides_auto_detection() -> None:
    frame = np.full((240, 320, 3), 20, dtype=np.uint8)
    frame[40:120, 20:110] = (220, 220, 220)  # bright distractor on the left
    distractor = DetectedObject(TV_CLASS_ID, "tv", (20, 40, 110, 120), 0.91)
    pc_case = DetectedObject(TV_CLASS_ID, "tv", (120, 50, 180, 190), 0.88)
    person_box = (80, 40, 170, 230, 0.90)

    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg_path = Path(tmp_dir) / "config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "camera_source": "0",
                    "seat_id": "Seat-01",
                    "demo_mode": True,
                    "monitor_roi": None,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Save normalized monitor_roi on the right half [0.625, 0.25, 0.9375, 0.625]
        saved = save_monitor_roi((0.625, 0.25, 0.9375, 0.625), config_path=cfg_path)
        assert saved == (0.625, 0.25, 0.9375, 0.625)

        loaded_cfg = load_config(cfg_path)
        roi = parse_monitor_roi(loaded_cfg.get("monitor_roi"))
        assert roi == (0.625, 0.25, 0.9375, 0.625)
        assert loaded_cfg["seat_id"] == "Seat-01"

        # Saved monitor_roi overrides auto-detection cleanly even with bright distractor present
        _, mon_locked, _ = classify_near_objects(
            SceneDetections(person_box, (), (distractor, pc_case)),
            frame_shape=frame.shape,
            frame=frame,
            monitor_roi=roi,
        )
        assert mon_locked is not None
        assert mon_locked.label == "locked"
        assert mon_locked.box == (200, 60, 300, 150)

        tracker = MonitorTracker()
        tracked = tracker.update(
            (distractor, pc_case), person_box, frame=frame, monitor_roi=roi
        )
        assert tracked is not None and tracked.box == (200, 60, 300, 150)

        # Reset back to null restores auto-detect
        assert save_monitor_roi(None, config_path=cfg_path) is None
        reset_cfg = load_config(cfg_path)
        assert reset_cfg["monitor_roi"] is None
        _, mon_auto, _ = classify_near_objects(
            SceneDetections(person_box, (), (distractor, pc_case)),
            frame_shape=frame.shape,
            frame=frame,
            monitor_roi=parse_monitor_roi(reset_cfg.get("monitor_roi")),
        )
        assert mon_auto == distractor
