"""Automated self-test suite for BusinessSaver Phase 1 camera pipeline."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera.activity_classifier import (  # noqa: E402
    ActivityClassifier,
    ActivityState,
    NUM_UPPER_BODY_KEYPOINTS,
)
from camera.camera_source import (  # noqa: E402
    CameraSource,
    load_config,
    resolve_camera_source,
)
from camera.detector import (  # noqa: E402
    AsyncStatusReporter,
    CELL_PHONE_CLASS_ID,
    DetectedObject,
    LAPTOP_CLASS_ID,
    MAX_INFERENCE_WIDTH,
    MIN_MONITOR_CONFIDENCE,
    MIN_OBJECT_CONFIDENCE,
    MIN_PHONE_CONFIDENCE,
    SCENE_PERSON_CONFIDENCE,
    SceneDetections,
    TV_CLASS_ID,
    YOLO_IMGSZ,
    YOLO_MODEL_PATH,
    build_status_payload,
    classify_near_objects,
    compute_monitor_offset,
    detect_scene_objects,
    draw_preview_overlay,
    resize_frame_max_width,
)
from camera.privacy import PrivacyManager  # noqa: E402


def make_upright_keypoints() -> np.ndarray:
    """Create normalized (13, 3) keypoints representing an upright seated person."""
    kps = np.array(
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
    return kps


class _MockLiveCap:
    """Simulated OpenCV capture producing sequential frames quickly."""

    def __init__(self, total_frames: int = 8) -> None:
        self._idx = 0
        self._total = total_frames
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, value: float) -> bool:
        return True

    def read(self):
        if not self._opened or self._idx >= self._total:
            return False, None
        frame = np.full((60, 80, 3), self._idx, dtype=np.uint8)
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self._opened = False


def run_all_tests() -> None:
    # 1. Config check
    cfg = load_config()
    assert "seat_id" in cfg and "demo_mode" in cfg
    assert float(cfg.get("object_confidence", 0.0)) >= 0.35
    print("[PASS] config.json loaded cleanly (object_confidence >= 0.35).")

    # 2. Frame resize (max width 640px, aspect ratio kept) & CameraSource modes
    wide_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized = resize_frame_max_width(wide_frame, MAX_INFERENCE_WIDTH)
    assert resized.shape == (360, 640, 3), f"Unexpected resize shape: {resized.shape}"

    small_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert resize_frame_max_width(small_frame, MAX_INFERENCE_WIDTH).shape == (240, 320, 3)

    assert resolve_camera_source("0") == (0, False)
    assert resolve_camera_source("http://192.168.0.105:8080/video") == (
        "http://192.168.0.105:8080/video",
        False,
    )
    assert resolve_camera_source("rtsp://192.168.1.10/stream1")[1] is False
    assert resolve_camera_source("sample.mp4")[1] is True

    # Verify live-source background grabber keeps latest frame & drops stale ones
    live_src = CameraSource("http://127.0.0.1:9999/video", read_timeout=1.0)
    mock_cap = _MockLiveCap(total_frames=5)
    live_src.cap = mock_cap
    live_src._start_grabber()
    # Wait briefly for background grabber to drain all 5 frames; only the latest remains
    import time as _time

    _time.sleep(0.15)
    ok, latest = live_src.read()
    assert ok and latest is not None
    assert int(latest[0, 0, 0]) == 4, "Background grabber must drop stale frames and keep latest"
    live_src.release()

    # Verify .mp4 video file still reads frame-by-frame sequentially and loops cleanly
    with tempfile.TemporaryDirectory() as tmp_dir:
        mp4_path = Path(tmp_dir) / "tiny.mp4"
        writer = cv2.VideoWriter(
            str(mp4_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10.0,
            (64, 48),
        )
        for val in (10, 120, 220):
            writer.write(np.full((48, 64, 3), val, dtype=np.uint8))
        writer.release()

        vid_src = CameraSource(str(mp4_path))
        assert vid_src.is_video_file is True
        assert vid_src.open() is True
        assert vid_src._grab_thread is None, "Video files must read synchronously frame-by-frame"
        for _ in range(4):  # 4 reads on 3-frame file verifies EOF looping
            v_ok, v_frame = vid_src.read()
            assert v_ok and v_frame is not None and v_frame.shape == (48, 64, 3)
        vid_src.release()
    print("[PASS] 640px aspect-preserving resize & live/video CameraSource verified.")

    # 3. YOLOv8n built-in COCO class verification (person=0, tv=62, laptop=63, cell phone=67) & imgsz=640
    yolo_source = str(YOLO_MODEL_PATH) if YOLO_MODEL_PATH.exists() else "yolov8n.pt"
    yolo_model = YOLO(yolo_source)
    assert yolo_model.names[0] == "person"
    assert yolo_model.names[TV_CLASS_ID] == "tv"
    assert yolo_model.names[LAPTOP_CLASS_ID] == "laptop"
    assert yolo_model.names[CELL_PHONE_CLASS_ID] == "cell phone"
    assert SCENE_PERSON_CONFIDENCE == 0.40
    assert MIN_MONITOR_CONFIDENCE == 0.30
    assert MIN_OBJECT_CONFIDENCE == 0.30
    assert MIN_PHONE_CONFIDENCE == 0.22
    assert YOLO_IMGSZ == 640

    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    empty_det = detect_scene_objects(yolo_model, blank, imgsz=YOLO_IMGSZ)
    assert empty_det.person_box is None and empty_det.objects == () and empty_det.monitors == ()

    # Dedicated floors: person >= 0.40, tv/laptop >= 0.30, cell phone >= 0.22
    class _FakeBoxes:
        def __init__(self, items):
            self.cls = np.array([it[0] for it in items], dtype=np.float32)
            self.conf = np.array([it[1] for it in items], dtype=np.float32)
            self.xyxy = np.array([it[2] for it in items], dtype=np.float32)

        def __len__(self):
            return len(self.cls)

    class _FakeYolo:
        def predict(self, frame, classes=None, conf=0.22, imgsz=640, verbose=False):
            assert imgsz == 640
            items = [
                (0, 0.85, [90, 40, 230, 230]),
                (CELL_PHONE_CLASS_ID, 0.18, [130, 140, 160, 185]),  # < 0.22 filtered
                (TV_CLASS_ID, 0.26, [20, 10, 100, 80]),             # < 0.30 filtered
                (LAPTOP_CLASS_ID, 0.62, [210, 120, 305, 220]),
                (73, 0.90, [140, 150, 200, 210]),  # book (73) must be ignored
            ]
            return [SimpleNamespace(boxes=_FakeBoxes(items))]

    det_filtered = detect_scene_objects(
        _FakeYolo(), blank, object_conf_threshold=0.20, phone_conf_threshold=0.15
    )
    assert det_filtered.person_box is not None
    assert det_filtered.objects == ()
    assert len(det_filtered.monitors) == 1 and det_filtered.monitors[0].class_id == LAPTOP_CLASS_ID
    print("[PASS] YOLOv8n COCO person (0), tv (62), laptop (63), cell phone (67) & imgsz=640 verified.")

    # 4. Proximity checks (cell phone near person vs far background) & monitor selection
    kps = make_upright_keypoints()
    person_box = (90, 40, 230, 230, 0.92)  # on 320x240 frame
    phone_near_obj = DetectedObject(CELL_PHONE_CLASS_ID, "cell phone", (130, 140, 160, 185), 0.75)
    phone_far_obj = DetectedObject(CELL_PHONE_CLASS_ID, "cell phone", (0, 0, 25, 35), 0.75)
    laptop_obj = DetectedObject(LAPTOP_CLASS_ID, "laptop", (210, 120, 305, 220), 0.78)
    tv_obj = DetectedObject(TV_CLASS_ID, "tv", (20, 10, 100, 80), 0.65)

    p_near, mon_sel, hi = classify_near_objects(
        SceneDetections(person_box, (phone_near_obj,), (laptop_obj, tv_obj)),
        kps,
        (240, 320, 3),
    )
    assert p_near is True and len(hi) == 1
    assert mon_sel is not None and mon_sel.class_id == LAPTOP_CLASS_ID
    mon_det, mon_dx, mon_dy = compute_monitor_offset(mon_sel, kps, person_box, (240, 320, 3))
    assert mon_det is True and mon_dx > 0.25

    p_far, mon_none, hi_far = classify_near_objects(
        SceneDetections(person_box, (phone_far_obj,), ()),
        kps,
        (240, 320, 3),
    )
    assert p_far is False and mon_none is None and len(hi_far) == 0

    p_none, _, _ = classify_near_objects(
        SceneDetections(None, (phone_near_obj,), (laptop_obj,)),
        None,
        (240, 320, 3),
    )
    assert p_none is False
    print("[PASS] Phone proximity filter & monitor offset calculation verified.")

    # 5. Upright & facing monitor stays GREEN continuously even when hands stay completely still
    rng = np.random.default_rng(42)
    clf_upright_demo = ActivityClassifier(demo_mode=True)
    for step in range(200):  # 0.0s .. 19.9s (well past 3s and 10s!)
        t = step * 0.1
        noisy_kps = kps.copy()
        noisy_kps[:, :2] += rng.normal(0.0, 0.004, size=(NUM_UPPER_BODY_KEYPOINTS, 2)).astype(np.float32)
        r = clf_upright_demo.update(True, noisy_kps, timestamp=t)
        assert r.state == ActivityState.GREEN and r.reason == "Seated-Active", (
            f"Upright person facing monitor must stay GREEN even when still (got {r.state} at t={t})"
        )

    clf_upright_prod = ActivityClassifier(demo_mode=False)
    for t in (0.0, 15.0, 120.0, 600.0):
        r_prod = clf_upright_prod.update(True, kps, timestamp=t)
        assert r_prod.state == ActivityState.GREEN and r_prod.reason == "Seated-Active"
    print("[PASS] Upright facing-monitor stays GREEN continuously (even while still) verified.")

    # 6. Phone ("Using Mobile Phone"): 3s YELLOW / 10s RED (demo), 15s / 480s (prod)
    clf_obj = ActivityClassifier(demo_mode=True)
    assert clf_obj.update(True, kps, timestamp=0.0, phone_detected=True).state == ActivityState.GREEN
    assert clf_obj.update(True, kps, timestamp=2.5, phone_detected=True).state == ActivityState.GREEN
    res_phone_y = clf_obj.update(True, kps, timestamp=3.1, phone_detected=True)
    assert res_phone_y.state == ActivityState.YELLOW and res_phone_y.reason == "Using Mobile Phone"
    res_phone_r = clf_obj.update(True, kps, timestamp=10.1, phone_detected=True)
    assert res_phone_r.state == ActivityState.RED and res_phone_r.reason == "Using Mobile Phone"

    # Put phone away (> 0.35s grace) -> returns to GREEN
    assert clf_obj.update(True, kps, timestamp=11.0).state == ActivityState.GREEN

    clf_obj_prod = ActivityClassifier(demo_mode=False)
    clf_obj_prod.update(True, kps, timestamp=0.0, phone_detected=True)
    assert clf_obj_prod.update(True, kps, timestamp=10.0, phone_detected=True).state == ActivityState.GREEN
    res_phone_prod_y = clf_obj_prod.update(True, kps, timestamp=15.1, phone_detected=True)
    assert res_phone_prod_y.state == ActivityState.YELLOW and res_phone_prod_y.reason == "Using Mobile Phone"
    res_phone_prod_r = clf_obj_prod.update(True, kps, timestamp=480.5, phone_detected=True)
    assert res_phone_prod_r.state == ActivityState.RED and res_phone_prod_r.reason == "Using Mobile Phone"
    print("[PASS] Using Mobile Phone timers (3s/10s demo, 15s/480s prod) verified.")

    # 6b. Monitor-facing logic: facing lateral monitor -> GREEN; turned away/backward -> Looking Away
    clf_mon = ActivityClassifier(demo_mode=True)
    facing_right_mon = make_upright_keypoints()
    facing_right_mon[0, 0] = 0.36  # nose looking right toward monitor at dx=+0.40
    facing_right_mon[1, 0] = 0.28  # L_ear visible
    facing_right_mon[2, 2] = 0.10  # R_ear occluded in side-profile facing right monitor
    facing_right_mon[3, 0] = 0.26
    facing_right_mon[4, 0] = 0.34
    for t in (0.0, 2.0, 5.0):
        r_mon = clf_mon.update(
            True, facing_right_mon, timestamp=t, monitor_detected=True, monitor_dx=0.40, monitor_dy=0.0
        )
        assert r_mon.state == ActivityState.GREEN and r_mon.reason == "Seated-Active"

    # Turn head LEFT (away from right-hand monitor) -> flush 5-frame smoother, then YELLOW
    away_left_mon = make_upright_keypoints()
    away_left_mon[0, 0] = 0.24  # nose left of ear (0.28) while monitor is right (+0.40)
    away_left_mon[1, 0] = 0.28
    away_left_mon[2, 0] = 0.32
    for step in range(5):
        clf_mon.update(
            True, away_left_mon, timestamp=6.0 + 0.1 * step, monitor_detected=True, monitor_dx=0.40
        )
    res_mon_away = clf_mon.update(
        True, away_left_mon, timestamp=9.6, monitor_detected=True, monitor_dx=0.40
    )
    assert res_mon_away.state == ActivityState.YELLOW and res_mon_away.reason == "Looking Away / Turned"

    # Turn backward (nose occluded while ears visible) -> Looking Away / Turned
    clf_back = ActivityClassifier(demo_mode=True)
    back_kps = make_upright_keypoints()
    back_kps[0, 2] = 0.05  # nose occluded
    clf_back.update(True, back_kps, timestamp=0.0, monitor_detected=True, monitor_dx=0.35)
    res_back = clf_back.update(True, back_kps, timestamp=3.2, monitor_detected=True, monitor_dx=0.35)
    assert res_back.state == ActivityState.YELLOW and res_back.reason == "Looking Away / Turned"
    print("[PASS] Monitor-facing GREEN & away/backward Looking Away logic verified.")

    # 7. Leaning / Head Down checks (nose dropped close to shoulder line, downward pitch, missing face)
    # 7a. Shrunk vertical gap (nose dropped very close to shoulder midpoint line)
    clf_head = ActivityClassifier(demo_mode=True)
    slight_lean = make_upright_keypoints()
    slight_lean[0, 1] = 0.39  # leaning slightly forward toward monitor -> stays GREEN
    assert clf_head.update(True, slight_lean, timestamp=0.0).state == ActivityState.GREEN
    clf_head.reset()

    low_angle_head_down = make_upright_keypoints()
    low_angle_head_down[0, 1] = 0.45  # gap = 0.48 - 0.45 = 0.03 < 0.18 * 0.24 = 0.0432
    assert clf_head.update(True, low_angle_head_down, timestamp=0.0).state == ActivityState.GREEN
    res_hd_y = clf_head.update(True, low_angle_head_down, timestamp=3.1)
    assert res_hd_y.state == ActivityState.YELLOW and res_hd_y.reason == "Leaning / Head Down"
    res_hd_r = clf_head.update(True, low_angle_head_down, timestamp=10.2)
    assert res_hd_r.state == ActivityState.RED and res_hd_r.reason == "Leaning / Head Down"

    # 7b. Downward head pitch with nose dropped near shoulder line
    clf_pitch = ActivityClassifier(demo_mode=True)
    pitch_kps = make_upright_keypoints()
    pitch_kps[0, 1] = 0.46  # nose dropped close to shoulder midpoint (0.48)
    pitch_kps[1, 1] = 0.38  # L_ear
    pitch_kps[2, 1] = 0.38  # R_ear
    clf_pitch.update(True, pitch_kps, timestamp=0.0)
    res_pitch = clf_pitch.update(True, pitch_kps, timestamp=3.2)
    assert res_pitch.state == ActivityState.YELLOW and res_pitch.reason == "Leaning / Head Down"

    # 7c. Person detected by YOLO while upper-face/nose landmarks disappear
    clf_no_face = ActivityClassifier(demo_mode=True)
    clf_no_face.update(True, None, timestamp=0.0)
    res_nf = clf_no_face.update(True, None, timestamp=3.2)
    assert res_nf.state == ActivityState.YELLOW and res_nf.reason == "Leaning / Head Down"
    print("[PASS] Leaning / Head Down (low desk angle, pitch, missing face) verified.")

    # 8. Looking Away / Turned checks (horizontal nose shift, side profile, leaning far back)
    # 8a. Nose shifted horizontally close to / past shoulder
    clf_turn = ActivityClassifier(demo_mode=True)
    turned_kps = make_upright_keypoints()
    turned_kps[0, 0] = 0.60  # R_shoulder is 0.62, midpoint 0.50 -> offset 0.10/0.24 = 0.42 >= 0.36
    assert clf_turn.update(True, turned_kps, timestamp=0.0).state == ActivityState.GREEN
    res_turn_y = clf_turn.update(True, turned_kps, timestamp=3.1)
    assert res_turn_y.state == ActivityState.YELLOW and res_turn_y.reason == "Looking Away / Turned"
    res_turn_r = clf_turn.update(True, turned_kps, timestamp=10.1)
    assert res_turn_r.state == ActivityState.RED and res_turn_r.reason == "Looking Away / Turned"

    # 8b. Strong side profile (one ear occluded + off-center nose)
    clf_side = ActivityClassifier(demo_mode=True)
    side_kps = make_upright_keypoints()
    side_kps[2, 2] = 0.10  # R_ear occluded
    side_kps[0, 0] = 0.56  # nose shifted right
    clf_side.update(True, side_kps, timestamp=0.0)
    res_side = clf_side.update(True, side_kps, timestamp=3.2)
    assert res_side.state == ActivityState.YELLOW and res_side.reason == "Looking Away / Turned"

    # 8c. Leaning noticeably far back from desk (shoulder width shrinks sharply vs baseline)
    clf_lean_back = ActivityClassifier(demo_mode=True)
    clf_lean_back.update(True, make_upright_keypoints(), timestamp=0.0)  # baseline sw=0.24
    far_back_kps = make_upright_keypoints()
    far_back_kps[3, 0] = 0.44
    far_back_kps[4, 0] = 0.56  # sw=0.12 < 0.62 * 0.24 (0.1488)
    for step in range(8):  # flush 5-frame keypoint & 7-frame posture smoothers
        clf_lean_back.update(True, far_back_kps, timestamp=0.1 * (step + 1))
    res_fb = clf_lean_back.update(True, far_back_kps, timestamp=4.0)
    assert res_fb.state == ActivityState.YELLOW and res_fb.reason == "Looking Away / Turned"
    print("[PASS] Looking Away / Turned (head turn, side profile, leaning back) verified.")

    # 9. Away timeout check (3 consecutive seconds -> RED Away from Desk)
    clf_away = ActivityClassifier(demo_mode=True)
    assert clf_away.update(False, None, timestamp=0.0).state == ActivityState.GREEN
    r_away_y = clf_away.update(False, None, timestamp=1.5)
    assert r_away_y.state == ActivityState.YELLOW and r_away_y.reason == "Briefly away"
    r_away_r = clf_away.update(False, None, timestamp=3.1)
    assert r_away_r.state == ActivityState.RED and r_away_r.reason == "Away from Desk"
    print("[PASS] Away from Desk (3s RED) progression verified.")

    # 10. Visual privacy preview check: face landmarks NOT drawn, shoulders/elbows/wrists ARE drawn
    dark_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    face_test_kps = make_upright_keypoints()
    face_test_kps[0] = [0.50, 0.375, 0.99]  # (160, 90) - below 74px banner
    face_test_kps[1] = [0.45, 0.375, 0.99]  # (144, 90)
    face_test_kps[2] = [0.55, 0.375, 0.99]  # (176, 90)
    face_test_kps[3] = [0.38, 0.625, 0.99]  # L_shoulder (121, 150)
    face_test_kps[4] = [0.62, 0.625, 0.99]  # R_shoulder (198, 150)
    face_res = ActivityClassifier(demo_mode=True).update(True, face_test_kps, timestamp=0.0)
    overlay = draw_preview_overlay(
        dark_frame,
        seat_id="Seat-01",
        secret_id="a" * 64,
        result=face_res,
        person_box=None,
        ram_count=0,
        latency_ms=25.0,
    )
    assert np.all(overlay[90, 160] == 0), "Nose landmark must NOT be drawn for privacy"
    assert np.all(overlay[90, 144] == 0), "Left ear landmark must NOT be drawn for privacy"
    assert np.all(overlay[90, 176] == 0), "Right ear landmark must NOT be drawn for privacy"
    assert np.any(overlay[150, 121] > 0), "Left shoulder joint SHOULD be drawn"
    assert np.any(overlay[150, 198] > 0), "Right shoulder joint SHOULD be drawn"
    assert np.any(overlay[150, 160] > 0), "Shoulder-to-shoulder skeleton line SHOULD be drawn"
    assert overlay.shape == dark_frame.shape
    print("[PASS] Preview visual privacy (no face skeleton, arm/shoulder skeleton drawn) verified.")

    # 11. Non-blocking AsyncStatusReporter + Phase 2 LSTM hook + RAM-only buffer
    reporter = AsyncStatusReporter(server_url="http://127.0.0.1:59999", timeout=0.05)
    t0 = _time.perf_counter()
    reporter.enqueue(
        build_status_payload("Seat-01", "a" * 64, face_res, True, 0, latency_ms=20.0)
    )
    enqueue_ms = (_time.perf_counter() - t0) * 1000.0
    assert enqueue_ms < 25.0, f"AsyncStatusReporter.enqueue blocked for {enqueue_ms:.1f}ms"
    reporter.close()

    lstm_calls = []

    def fake_lstm(seq: np.ndarray) -> ActivityState:
        lstm_calls.append(seq.shape)
        return ActivityState.YELLOW

    clf_lstm = ActivityClassifier(demo_mode=True, sequence_length=5, lstm_predictor=fake_lstm)
    for i in range(5):
        r_lstm = clf_lstm.update(True, kps, timestamp=float(i))
    assert lstm_calls == [(5, NUM_UPPER_BODY_KEYPOINTS, 3)]
    assert r_lstm.state == ActivityState.YELLOW and r_lstm.reason == "LSTM model"

    pm = PrivacyManager("Seat-01", frame_purge_seconds=5.0)
    pm.hold_frame_in_ram(dark_frame)
    assert pm.ram_buffer_count == 1
    pm.clear_ram_buffer()
    assert pm.ram_buffer_count == 0
    print("[PASS] Non-blocking AsyncStatusReporter, Phase 2 LSTM hook & RAM-only buffer verified.")

    print("\nALL CAMERA SELF-TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    run_all_tests()
