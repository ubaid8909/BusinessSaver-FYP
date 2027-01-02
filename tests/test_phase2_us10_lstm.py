"""Phase 2 (US-10) unit tests for PyTorch LSTM posture integration."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera.activity_classifier import (  # noqa: E402
    ActivityClassifier,
    ActivityState,
    NUM_UPPER_BODY_KEYPOINTS,
)
from camera.detector import (  # noqa: E402
    CELL_PHONE_CLASS_ID,
    LAPTOP_CLASS_ID,
    PERSON_CLASS_ID,
    PERSON_CROP_PHONE_CONFIDENCE,
    PHONE_HOLD_SECONDS,
    PhoneHoldTracker,
    TV_CLASS_ID,
    YOLO_IMGSZ,
    classify_near_objects,
    detect_scene_objects,
    draw_preview_overlay,
    format_ai_source_label,
)
from camera.lstm_model import (  # noqa: E402
    DEFAULT_LSTM_CONFIDENCE_THRESHOLD,
    DEFAULT_LSTM_META_REL_PATH,
    DEFAULT_LSTM_MODEL_REL_PATH,
    LSTMPosturePredictor,
    PostureLSTM,
)


def _make_upright_kps() -> np.ndarray:
    """Create normalized (13, 3) keypoints representing an upright seated person."""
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


def test_lstm_model_and_metadata_load_cleanly_on_cpu() -> None:
    predictor = LSTMPosturePredictor(
        model_path=DEFAULT_LSTM_MODEL_REL_PATH,
        meta_path=DEFAULT_LSTM_META_REL_PATH,
    )
    assert predictor.is_available is True
    assert isinstance(predictor.model, PostureLSTM)
    assert predictor.seq_len == 20
    assert len(predictor.feature_columns) == 3 + NUM_UPPER_BODY_KEYPOINTS * 3
    assert set(predictor.classes) == {
        "Leaning / Head Down",
        "Looking Away / Turned",
        "Seated-Active",
        "Using Mobile Phone",
    }
    assert predictor.mean is not None and predictor.mean.shape == (42,)
    assert predictor.std is not None and predictor.std.shape == (42,)
    assert next(predictor.model.parameters()).device == torch.device("cpu")


def test_lstm_warmup_20_frames_prediction_and_reset() -> None:
    predictor = LSTMPosturePredictor()
    assert predictor.is_available is True

    kps = _make_upright_kps()
    for _ in range(predictor.seq_len - 1):
        out = predictor.predict(
            monitor_detected=True,
            monitor_dx=-0.35,
            monitor_dy=0.10,
            keypoints=kps,
        )
        assert out is None

    assert len(predictor.buffer) == predictor.seq_len - 1

    pred = predictor.predict(
        monitor_detected=True,
        monitor_dx=-0.35,
        monitor_dy=0.10,
        keypoints=kps,
    )
    assert pred is not None
    label, confidence = pred
    assert label in predictor.classes
    assert isinstance(confidence, float)
    assert 0.0 <= confidence <= 1.0

    # Reset clears rolling buffer and returns to warm-up state
    predictor.reset()
    assert len(predictor.buffer) == 0
    assert (
        predictor.predict(
            monitor_detected=True,
            monitor_dx=-0.35,
            monitor_dy=0.10,
            keypoints=kps,
        )
        is None
    )


def test_missing_model_files_fallback_gracefully_to_rules() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        missing_pt = Path(tmp_dir) / "missing_posture_lstm.pt"
        missing_meta = Path(tmp_dir) / "missing_posture_lstm_meta.json"

        predictor = LSTMPosturePredictor(model_path=missing_pt, meta_path=missing_meta)
        assert predictor.is_available is False
        assert predictor.model is None

        kps = _make_upright_kps()
        for _ in range(25):
            assert predictor.predict(True, -0.35, 0.10, kps) is None

        clf = ActivityClassifier(demo_mode=True, lstm_predictor=predictor)
        res_green = clf.update(True, kps, timestamp=0.0)
        assert res_green.state == ActivityState.GREEN
        assert res_green.reason == "Seated-Active"
        assert res_green.ai_source == "Rules"
        assert res_green.ai_confidence is None

        # Geometric head-down fallback still transitions to YELLOW at >= 3s
        clf_hd = ActivityClassifier(demo_mode=True, lstm_predictor=predictor)
        head_down = kps.copy()
        head_down[0, 1] = 0.45
        clf_hd.update(True, head_down, timestamp=0.0)
        res_hd = clf_hd.update(True, head_down, timestamp=3.2)
        assert res_hd.state == ActivityState.YELLOW
        assert res_hd.reason == "Leaning / Head Down"
        assert res_hd.ai_source == "Rules"


class _StubLSTMPredictor:
    """Deterministic stub mimicking LSTMPosturePredictor for classifier priority tests."""

    def __init__(self, seq_len: int = 20) -> None:
        self.seq_len = seq_len
        self.buffer: list[tuple[bool, float, float]] = []
        self.next_output: tuple[str, float] = ("Seated-Active", 0.90)
        self.reset_calls = 0

    def reset(self) -> None:
        self.buffer.clear()
        self.reset_calls += 1

    def predict(
        self,
        monitor_detected: bool = False,
        monitor_dx: float = 0.0,
        monitor_dy: float = 0.0,
        keypoints: np.ndarray | None = None,
    ):
        if keypoints is None:
            return None
        self.buffer.append((monitor_detected, monitor_dx, monitor_dy))
        if len(self.buffer) > self.seq_len:
            self.buffer.pop(0)
        if len(self.buffer) < self.seq_len:
            return None
        return self.next_output


def test_classifier_priorities_and_lstm_confidence_threshold() -> None:
    assert DEFAULT_LSTM_CONFIDENCE_THRESHOLD == 0.55
    stub = _StubLSTMPredictor(seq_len=20)
    clf = ActivityClassifier(demo_mode=True, lstm_predictor=stub)
    kps = _make_upright_kps()

    # 1. Warm-up (first 19 frames) uses geometric Rules
    for i in range(19):
        res = clf.update(True, kps, timestamp=i * 0.1)
        assert res.state == ActivityState.GREEN
        assert res.ai_source == "Rules"

    # 2. Frame 20 activates LSTM when confidence >= 0.55
    stub.next_output = ("Seated-Active", 0.86)
    res_lstm_active = clf.update(True, kps, timestamp=2.0)
    assert res_lstm_active.state == ActivityState.GREEN
    assert res_lstm_active.reason == "Seated-Active"
    assert res_lstm_active.ai_source == "LSTM"
    assert res_lstm_active.ai_confidence == 0.86

    # 3. Uncertain confidence (< 0.55) falls back to Rules (single frame smoothed cleanly)
    stub.next_output = ("Leaning / Head Down", 0.48)
    res_low_conf = clf.update(True, kps, timestamp=2.1)
    assert res_low_conf.state == ActivityState.GREEN
    assert res_low_conf.ai_source == "Rules"
    assert res_low_conf.ai_confidence is None

    # 4. Distracted LSTM prediction (>= 0.55) clears 7-frame majority smoother, then YELLOW (3s) -> RED (10s)
    stub.next_output = ("Looking Away / Turned", 0.78)
    for step in range(4):
        clf.update(True, kps, timestamp=3.0 + 0.1 * step)
    res_y = clf.update(True, kps, timestamp=6.5)
    assert res_y.state == ActivityState.YELLOW
    assert res_y.reason == "Looking Away / Turned"
    assert res_y.ai_source == "LSTM"
    res_r = clf.update(True, kps, timestamp=13.5)
    assert res_r.state == ActivityState.RED
    assert res_r.reason == "Looking Away / Turned"

    # Return to Seated-Active across majority window (> 0.35s timer grace) -> resets distraction timer
    stub.next_output = ("Seated-Active", 0.95)
    for step in range(5):
        clf.update(True, kps, timestamp=14.0 + 0.1 * step)
    res_back_green = clf.update(True, kps, timestamp=14.8)
    assert res_back_green.state == ActivityState.GREEN

    # 5. YOLOv8n mobile phone priority overrides LSTM Seated-Active immediately
    clf.update(True, kps, timestamp=15.0, phone_detected=True)
    res_phone_y = clf.update(True, kps, timestamp=18.2, phone_detected=True)
    assert res_phone_y.state == ActivityState.YELLOW
    assert res_phone_y.reason == "Using Mobile Phone"
    assert res_phone_y.ai_source == "Rules"

    # 6. No person resets LSTM buffer and triggers Away from Desk immediately (RED after 3s)
    clf.update(False, None, timestamp=19.0)
    assert stub.reset_calls >= 1
    assert len(stub.buffer) == 0
    res_away = clf.update(False, None, timestamp=22.2)
    assert res_away.state == ActivityState.RED
    assert res_away.reason == "Away from Desk"


def test_from_config_and_preview_overlay_with_ai_tag() -> None:
    clf = ActivityClassifier.from_config({"demo_mode": True})
    assert isinstance(clf.lstm_predictor, LSTMPosturePredictor)

    kps = _make_upright_kps()
    kps[0] = [0.50, 0.375, 0.99]  # (160, 90) below 74px top banner
    res_rules = clf.update(True, kps, timestamp=0.0, monitor_detected=True, monitor_dx=-0.35)
    assert res_rules.ai_source == "Rules"

    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    overlay_rules = draw_preview_overlay(
        blank,
        seat_id="Seat-01",
        secret_id="a" * 64,
        result=res_rules,
        person_box=None,
        ram_count=0,
        latency_ms=18.0,
    )
    assert overlay_rules.shape == blank.shape
    # Face dot must remain dark (privacy rule)
    assert np.all(overlay_rules[90, 160] == 0)

    # Also test overlay with active LSTM result (after 20 frames or explicit LSTM result)
    from camera.activity_classifier import ActivityResult

    res_lstm = ActivityResult(
        state=ActivityState.GREEN,
        reason="Seated-Active",
        idle_seconds=0.0,
        away_seconds=0.0,
        keypoints=kps,
        position="Seated-Active",
        debug_hint="LSTM: Seated-Active (88%)",
        ai_source="LSTM",
        ai_confidence=0.88,
    )
    overlay_lstm = draw_preview_overlay(
        blank,
        seat_id="Seat-01",
        secret_id="a" * 64,
        result=res_lstm,
        person_box=None,
        ram_count=0,
        latency_ms=18.0,
    )
    assert overlay_lstm.shape == blank.shape
    assert np.all(overlay_lstm[90, 160] == 0)
    assert format_ai_source_label(res_rules) == "AI: Rules"
    assert format_ai_source_label(res_lstm) == "AI: LSTM (88%)"

    res_headdown = ActivityResult(
        state=ActivityState.YELLOW,
        reason="Leaning / Head Down",
        idle_seconds=3.4,
        away_seconds=0.0,
        keypoints=kps,
        position="Leaning / Head Down",
        debug_hint="Head dropped",
        ai_source="HeadDown",
        ai_confidence=None,
    )
    assert format_ai_source_label(res_headdown) == "AI: HeadDown"
    overlay_hd = draw_preview_overlay(
        blank,
        seat_id="Seat-01",
        secret_id="a" * 64,
        result=res_headdown,
        person_box=None,
        ram_count=0,
        latency_ms=18.0,
    )
    assert overlay_hd.shape == blank.shape
    assert np.all(overlay_hd[90, 160] == 0)


def test_low_conf_phone_near_lap_and_hold_timer_triggers_using_mobile_phone() -> None:
    assert YOLO_IMGSZ == 640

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
            self.last_imgsz = None

        def predict(self, frame, classes=None, conf=0.22, imgsz=640, verbose=False):
            self.last_imgsz = imgsz
            filtered = [
                it
                for it in self._items
                if (classes is None or it[0] in classes) and it[1] >= conf
            ]
            return [SimpleNamespace(boxes=_FakeBoxes(filtered))]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Upper-body person box seated at desk (py2=300), phone held lower near lap/desk (350..405)
    fake = _FakeYolo(
        [
            (PERSON_CLASS_ID, 0.42, [180, 60, 420, 300]),
            (CELL_PHONE_CLASS_ID, 0.25, [260, 350, 310, 405]),
            (TV_CLASS_ID, 0.27, [450, 80, 600, 220]),  # < 0.30 must be rejected
            (LAPTOP_CLASS_ID, 0.33, [460, 200, 610, 320]),
        ]
    )
    det = detect_scene_objects(fake, frame)
    assert fake.last_imgsz == 640
    assert det.person_box is not None
    assert len(det.objects) == 1
    assert det.objects[0].class_id == CELL_PHONE_CLASS_ID
    assert abs(det.objects[0].conf - 0.25) < 1e-5
    assert len(det.monitors) == 1 and det.monitors[0].class_id == LAPTOP_CLASS_ID

    kps = _make_upright_kps()
    phone_near, _, highlighted = classify_near_objects(
        det, kps, frame.shape, frame=frame
    )
    assert phone_near is True
    assert len(highlighted) == 1

    # 2-second grace/hold timer keeps phone alert active through brief flicker
    stub = _StubLSTMPredictor(seq_len=20)
    stub.next_output = ("Seated-Active", 0.94)
    clf = ActivityClassifier(demo_mode=True, lstm_predictor=stub)
    phone_hold = PhoneHoldTracker(hold_seconds=2.0)

    for i in range(20):
        clf.update(
            True,
            kps,
            timestamp=i * 0.05,
            phone_detected=phone_hold.update(False, True, now=i * 0.05),
        )

    t0 = 1.0
    assert phone_hold.update(True, True, now=t0) is True
    clf.update(True, kps, timestamp=t0, phone_detected=True)

    # Phone temporarily occluded by hand at t=2.5s (1.5s <= 2.0s hold)
    held_active = phone_hold.update(False, True, now=2.5)
    assert held_active is True
    clf.update(True, kps, timestamp=2.5, phone_detected=held_active)

    # Phone seen again at t=4.2s -> YELLOW: Using Mobile Phone
    seen_again = phone_hold.update(True, True, now=4.2)
    res_phone = clf.update(True, kps, timestamp=4.2, phone_detected=seen_again)
    assert res_phone.state == ActivityState.YELLOW
    assert res_phone.reason == "Using Mobile Phone"

    # Once unseen for > 2.0s, hold expires cleanly
    assert phone_hold.update(False, True, now=6.3) is False
    # Leaving desk immediately clears hold
    assert phone_hold.update(True, True, now=7.0) is True
    assert phone_hold.update(False, False, now=7.1) is False


def test_head_down_overrides_lstm_seated_active() -> None:
    # Case A: Nose drops close to shoulder midpoint line across >= 6 consecutive frames
    stub = _StubLSTMPredictor(seq_len=20)
    stub.next_output = ("Seated-Active", 0.95)
    clf = ActivityClassifier(demo_mode=True, lstm_predictor=stub)
    upright = _make_upright_kps()

    for i in range(20):
        res = clf.update(True, upright, timestamp=i * 0.1)
    assert res.ai_source == "LSTM"
    assert res.state == ActivityState.GREEN

    head_down_close = _make_upright_kps()
    head_down_close[0, 1] = 0.45  # sh_mid_y=0.48, gap=0.03 < 0.18 * 0.24 = 0.0432
    head_down_close[1, 1] = 0.43
    head_down_close[2, 1] = 0.43

    # Keypoint smoother takes 4 frames to bring smoothed nose down, then 6 consecutive
    # head-down frames are required before overriding LSTM (frames 1..9 stay LSTM)
    for step in range(9):
        res_pre = clf.update(True, head_down_close, timestamp=2.0 + 0.1 * step)
        assert res_pre.state == ActivityState.GREEN
        assert res_pre.ai_source == "LSTM"

    # Once 6 consecutive smoothed head-down frames complete, HeadDown override activates
    res_frame_override = clf.update(True, head_down_close, timestamp=2.9)
    assert res_frame_override.ai_source == "HeadDown"
    res_hd_close = clf.update(True, head_down_close, timestamp=6.1)
    assert res_hd_close.state == ActivityState.YELLOW
    assert res_hd_close.reason == "Leaning / Head Down"
    assert res_hd_close.ai_source == "HeadDown"

    # Case B: Both shoulders clearly visible while all face points are low-visibility (< 0.35)
    stub_b = _StubLSTMPredictor(seq_len=20)
    stub_b.next_output = ("Seated-Active", 0.96)
    clf_b = ActivityClassifier(demo_mode=True, lstm_predictor=stub_b)
    for i in range(20):
        clf_b.update(True, upright, timestamp=i * 0.1)

    buried_head = _make_upright_kps()
    buried_head[0, 2] = 0.08  # nose hidden
    buried_head[1, 2] = 0.10  # L_ear hidden
    buried_head[2, 2] = 0.10  # R_ear hidden

    for step in range(6):
        clf_b.update(True, buried_head, timestamp=2.0 + 0.1 * step)
    res_hd_buried = clf_b.update(True, buried_head, timestamp=5.7)
    assert res_hd_buried.state == ActivityState.YELLOW
    assert res_hd_buried.reason == "Leaning / Head Down"
    assert res_hd_buried.ai_source == "HeadDown"

    # Case C: Looking Away / Turned still works smoothly with uncertain LSTM (< 0.55)
    stub_c = _StubLSTMPredictor(seq_len=20)
    stub_c.next_output = ("Seated-Active", 0.48)  # < 0.55 falls back to geometric rules
    clf_c = ActivityClassifier(demo_mode=True, lstm_predictor=stub_c)
    for i in range(20):
        clf_c.update(True, upright, timestamp=i * 0.1, monitor_detected=False)

    turned = _make_upright_kps()
    turned[0, 0] = 0.60  # nose shifted horizontally toward R_shoulder
    for step in range(7):
        clf_c.update(True, turned, timestamp=2.0 + 0.1 * step, monitor_detected=False)
    res_away = clf_c.update(True, turned, timestamp=5.8, monitor_detected=False)
    assert res_away.state == ActivityState.YELLOW
    assert res_away.reason == "Looking Away / Turned"
    assert res_away.ai_source == "Rules"


def _make_full_landmarks_from_side_profile(
    nose_x: float = 0.77,
    nose_y: float = 0.57,
    nose_vis: float = 0.95,
    l_eye_vis: float = 0.90,
    r_eye_vis: float = 0.18,
    l_ear_x: float = 0.80,
    l_ear_vis: float = 0.92,
    r_ear_x: float = 0.75,
    r_ear_vis: float = 0.15,
    l_sh_x: float = 0.84,
    l_sh_y: float = 0.62,
    l_sh_vis: float = 0.95,
    r_sh_x: float = 0.76,
    r_sh_y: float = 0.62,
    r_sh_vis: float = 0.90,
) -> list[SimpleNamespace]:
    """Build a 33-landmark MediaPipe Pose list for side-profile monitor tests."""
    lms = [SimpleNamespace(x=0.5, y=0.5, visibility=0.95) for _ in range(33)]
    lms[0] = SimpleNamespace(x=nose_x, y=nose_y, visibility=nose_vis)
    lms[2] = SimpleNamespace(x=nose_x + 0.01, y=nose_y - 0.03, visibility=l_eye_vis)
    lms[5] = SimpleNamespace(x=nose_x - 0.01, y=nose_y - 0.03, visibility=r_eye_vis)
    lms[7] = SimpleNamespace(x=l_ear_x, y=nose_y - 0.02, visibility=l_ear_vis)
    lms[8] = SimpleNamespace(x=r_ear_x, y=nose_y - 0.02, visibility=r_ear_vis)
    lms[11] = SimpleNamespace(x=l_sh_x, y=l_sh_y, visibility=l_sh_vis)
    lms[12] = SimpleNamespace(x=r_sh_x, y=r_sh_y, visibility=r_sh_vis)
    return lms


def test_side_profile_monitor_viewing_stays_seated_active() -> None:
    # Side-profile viewing of a left-side monitor (monitor_dx=-0.38):
    # Far right eye & far right ear are occluded (< 0.30) while near eye/ear are clear.
    clf_rules = ActivityClassifier(demo_mode=True, use_lstm=False)
    for step, nose_x in enumerate([0.77, 0.78, 0.81, 0.76, 0.79, 0.82, 0.77]):
        lms = _make_full_landmarks_from_side_profile(
            nose_x=nose_x,
            nose_y=0.57,
            l_eye_vis=0.92,
            r_eye_vis=0.12,
            l_ear_x=0.80,
            l_ear_vis=0.90,
            r_ear_x=0.73,
            r_ear_vis=0.22,
        )
        res = clf_rules.update(
            True,
            lms,
            timestamp=step * 2.0,
            monitor_detected=True,
            monitor_dx=-0.38,
            monitor_dy=0.10,
        )
        assert res.state == ActivityState.GREEN
        assert res.reason == "Seated-Active"

    # Also verify slight forward lean toward monitor stays Seated-Active
    lean_lms = _make_full_landmarks_from_side_profile(
        nose_x=0.77,
        nose_y=0.595,  # sh_mid_y=0.62 -> gap=0.025 >= 0.015
        l_eye_vis=0.90,
        r_eye_vis=0.15,
        l_ear_vis=0.88,
        r_ear_vis=0.18,
    )
    res_lean = clf_rules.update(
        True,
        lean_lms,
        timestamp=20.0,
        monitor_detected=True,
        monitor_dx=-0.38,
    )
    assert res_lean.state == ActivityState.GREEN
    assert res_lean.reason == "Seated-Active"

    # Right-side monitor (monitor_dx=+0.38) with far left eye/ear occluded (< 0.30)
    clf_right = ActivityClassifier(demo_mode=True, use_lstm=False)
    for t in (0.0, 2.0, 5.0, 10.0):
        lms_r = _make_full_landmarks_from_side_profile(
            nose_x=0.35,
            nose_y=0.56,
            l_eye_vis=0.18,
            r_eye_vis=0.91,
            l_ear_x=0.39,
            l_ear_vis=0.20,
            r_ear_x=0.30,
            r_ear_vis=0.90,
            l_sh_x=0.27,
            r_sh_x=0.35,
        )
        res_r = clf_right.update(
            True,
            lms_r,
            timestamp=t,
            monitor_detected=True,
            monitor_dx=0.38,
        )
        assert res_r.state == ActivityState.GREEN
        assert res_r.reason == "Seated-Active"


def test_noisy_frame_filtering_and_sustained_head_drop() -> None:
    stub = _StubLSTMPredictor(seq_len=20)
    stub.next_output = ("Seated-Active", 0.92)
    clf = ActivityClassifier(demo_mode=True, lstm_predictor=stub)

    upright_lms = _make_full_landmarks_from_side_profile()
    for i in range(20):
        res = clf.update(
            True, upright_lms, timestamp=i * 0.1, monitor_detected=True, monitor_dx=-0.38
        )
    assert res.state == ActivityState.GREEN
    assert res.ai_source == "LSTM"

    # 1. Single noisy Head-Down frame (dropped nose) must NOT override LSTM
    noisy_drop = _make_full_landmarks_from_side_profile(nose_y=0.65)
    res_noisy_hd = clf.update(
        True, noisy_drop, timestamp=2.0, monitor_detected=True, monitor_dx=-0.38
    )
    assert res_noisy_hd.state == ActivityState.GREEN
    assert res_noisy_hd.reason == "Seated-Active"
    assert res_noisy_hd.ai_source == "LSTM"

    # 2. Single noisy Looking Away frame from LSTM must be smoothed out (stay Seated-Active)
    stub.next_output = ("Looking Away / Turned", 0.85)
    res_noisy_away = clf.update(
        True, upright_lms, timestamp=2.1, monitor_detected=True, monitor_dx=-0.38
    )
    assert res_noisy_away.state == ActivityState.GREEN
    assert res_noisy_away.reason == "Seated-Active"

    # 3. Real sustained head drop (nose AND BOTH eyes < 0.35 while shoulders >= 0.50)
    #    held for >= 6 consecutive frames & >= 3.0s triggers Leaning / Head Down
    stub.next_output = ("Seated-Active", 0.92)
    hidden_face_lms = _make_full_landmarks_from_side_profile(
        nose_vis=0.15,
        l_eye_vis=0.20,
        r_eye_vis=0.10,
        l_sh_vis=0.92,
        r_sh_vis=0.88,
    )
    for step in range(5):
        res_wait = clf.update(
            True,
            hidden_face_lms,
            timestamp=3.0 + 0.1 * step,
            monitor_detected=True,
            monitor_dx=-0.38,
        )
        assert res_wait.state == ActivityState.GREEN
        assert res_wait.ai_source == "LSTM"

    res_override = clf.update(
        True, hidden_face_lms, timestamp=3.5, monitor_detected=True, monitor_dx=-0.38
    )
    assert res_override.ai_source == "HeadDown"
    res_yellow = clf.update(
        True, hidden_face_lms, timestamp=6.7, monitor_detected=True, monitor_dx=-0.38
    )
    assert res_yellow.state == ActivityState.YELLOW
    assert res_yellow.reason == "Leaning / Head Down"
    assert res_yellow.ai_source == "HeadDown"

    # 4. Return upright past 0.35s timer grace, then Phone and Away remain immediate
    for step in range(5):
        clf.update(
            True,
            upright_lms,
            timestamp=6.8 + 0.1 * step,
            monitor_detected=True,
            monitor_dx=-0.38,
        )
    res_recovered = clf.update(
        True,
        upright_lms,
        timestamp=7.6,
        monitor_detected=True,
        monitor_dx=-0.38,
    )
    assert res_recovered.state == ActivityState.GREEN
    assert res_recovered.reason == "Seated-Active"

    res_phone = clf.update(
        True,
        upright_lms,
        timestamp=7.8,
        phone_detected=True,
        monitor_detected=True,
        monitor_dx=-0.38,
    )
    assert res_phone.state == ActivityState.GREEN
    assert res_phone.reason == "Seated-Active"
    res_phone_y = clf.update(
        True,
        upright_lms,
        timestamp=11.0,
        phone_detected=True,
        monitor_detected=True,
        monitor_dx=-0.38,
    )
    assert res_phone_y.state == ActivityState.YELLOW
    assert res_phone_y.reason == "Using Mobile Phone"

    clf.update(False, None, timestamp=11.5)
    res_away_y = clf.update(False, None, timestamp=13.0)
    assert res_away_y.state == ActivityState.YELLOW
    assert res_away_y.reason == "Briefly away"
    res_away_r = clf.update(False, None, timestamp=14.7)
    assert res_away_r.state == ActivityState.RED
    assert res_away_r.reason == "Away from Desk"


def test_person_crop_phone_pass_detects_low_conf_phone_and_3s_hold() -> None:
    assert PERSON_CROP_PHONE_CONFIDENCE == 0.15
    assert PHONE_HOLD_SECONDS == 3.0

    class _FakeBoxes:
        def __init__(self, items: list[tuple[int, float, list[float]]]) -> None:
            self.cls = np.array([it[0] for it in items], dtype=np.float32)
            self.conf = np.array([it[1] for it in items], dtype=np.float32)
            self.xyxy = np.array([it[2] for it in items], dtype=np.float32)

        def __len__(self) -> int:
            return len(self.cls)

    class _CropAwareYolo:
        def __init__(self, full_items, crop_items) -> None:
            self._full_items = full_items
            self._crop_items = crop_items
            self.calls: list[dict[str, object]] = []

        def predict(self, frame, classes=None, conf=0.22, imgsz=640, verbose=False):
            self.calls.append(
                {
                    "shape": frame.shape,
                    "classes": list(classes) if classes is not None else None,
                    "conf": float(conf),
                    "imgsz": int(imgsz),
                }
            )
            # Full-frame is 480x640; person crop is smaller
            items = (
                self._full_items
                if frame.shape[0] == 480 and frame.shape[1] == 640
                else self._crop_items
            )
            filtered = [
                it
                for it in items
                if (classes is None or it[0] in classes) and it[1] >= conf
            ]
            return [SimpleNamespace(boxes=_FakeBoxes(filtered))]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Person box [180, 60, 380, 300] (pw=200, ph=240):
    # crop origin is cx1 = 180 - round(0.25*200) = 130, cy1 = 60 - round(0.10*240) = 36
    # Phone inside crop at [130, 290, 175, 345] -> full frame [260, 326, 305, 381] (hands/lap)
    yolo_crop = _CropAwareYolo(
        full_items=[
            (PERSON_CLASS_ID, 0.88, [180, 60, 380, 300]),
            (TV_CLASS_ID, 0.72, [450, 70, 610, 220]),
        ],
        crop_items=[
            (CELL_PHONE_CLASS_ID, 0.16, [130, 290, 175, 345]),
            (PERSON_CLASS_ID, 0.90, [50, 24, 250, 264]),  # non-67 ignored in crop pass
        ],
    )
    det = detect_scene_objects(yolo_crop, frame, enable_person_crop=True)
    assert len(yolo_crop.calls) == 2
    crop_call = yolo_crop.calls[1]
    assert crop_call["classes"] == [CELL_PHONE_CLASS_ID]
    assert crop_call["conf"] == PERSON_CROP_PHONE_CONFIDENCE
    assert crop_call["imgsz"] == YOLO_IMGSZ
    assert det.person_box is not None
    assert len(det.objects) == 1
    assert det.objects[0].class_id == CELL_PHONE_CLASS_ID
    assert abs(det.objects[0].conf - 0.16) < 1e-5
    assert det.objects[0].box == (260, 326, 305, 381)

    kps = _make_upright_kps()
    phone_near, _, highlighted = classify_near_objects(
        det, kps, frame.shape, frame=frame
    )
    assert phone_near is True
    assert len(highlighted) == 1

    # When full frame already found a phone, person-crop pass is skipped
    yolo_full_found = _CropAwareYolo(
        full_items=[
            (PERSON_CLASS_ID, 0.88, [180, 60, 380, 300]),
            (CELL_PHONE_CLASS_ID, 0.31, [260, 320, 305, 375]),
        ],
        crop_items=[(CELL_PHONE_CLASS_ID, 0.16, [130, 290, 175, 345])],
    )
    det_full = detect_scene_objects(yolo_full_found, frame, enable_person_crop=True)
    assert len(yolo_full_found.calls) == 1
    assert len(det_full.objects) == 1

    # Default PhoneHoldTracker holds for 3.0s across brief finger/hand occlusions
    hold = PhoneHoldTracker()
    assert hold.hold_seconds == 3.0
    assert hold.update(True, True, now=1.0) is True
    assert hold.update(False, True, now=3.8) is True  # 2.8s <= 3.0s
    assert hold.update(False, True, now=4.1) is False  # 3.1s > 3.0s


def _make_rich_33_head_landmarks(
    *,
    nose: tuple[float, float, float] = (0.73, 0.42, 0.95),
    l_eye: tuple[float, float, float] = (0.74, 0.39, 0.92),
    r_eye: tuple[float, float, float] = (0.72, 0.39, 0.15),
    l_ear: tuple[float, float, float] = (0.80, 0.40, 0.93),
    r_ear: tuple[float, float, float] = (0.74, 0.40, 0.18),
    mouth_l: tuple[float, float, float] = (0.74, 0.45, 0.90),
    mouth_r: tuple[float, float, float] = (0.73, 0.45, 0.25),
    l_sh: tuple[float, float, float] = (0.83, 0.58, 0.95),
    r_sh: tuple[float, float, float] = (0.74, 0.58, 0.92),
) -> list[SimpleNamespace]:
    """Build 33 MediaPipe landmarks with realistic nose, eyes, ears, mouth, and shoulders."""
    lms = [SimpleNamespace(x=0.50, y=0.50, visibility=0.95) for _ in range(33)]
    lms[0] = SimpleNamespace(x=nose[0], y=nose[1], visibility=nose[2])
    lms[2] = SimpleNamespace(x=l_eye[0], y=l_eye[1], visibility=l_eye[2])
    lms[5] = SimpleNamespace(x=r_eye[0], y=r_eye[1], visibility=r_eye[2])
    lms[7] = SimpleNamespace(x=l_ear[0], y=l_ear[1], visibility=l_ear[2])
    lms[8] = SimpleNamespace(x=r_ear[0], y=r_ear[1], visibility=r_ear[2])
    lms[9] = SimpleNamespace(x=mouth_l[0], y=mouth_l[1], visibility=mouth_l[2])
    lms[10] = SimpleNamespace(x=mouth_r[0], y=mouth_r[1], visibility=mouth_r[2])
    lms[11] = SimpleNamespace(x=l_sh[0], y=l_sh[1], visibility=l_sh[2])
    lms[12] = SimpleNamespace(x=r_sh[0], y=r_sh[1], visibility=r_sh[2])
    return lms


def test_upright_side_profile_head_locks_green_over_lstm() -> None:
    stub = _StubLSTMPredictor(seq_len=20)
    stub.next_output = ("Seated-Active", 0.92)
    clf = ActivityClassifier(demo_mode=True, lstm_predictor=stub)

    facing_left_mon = _make_rich_33_head_landmarks()
    for i in range(20):
        res = clf.update(
            True,
            facing_left_mon,
            timestamp=i * 0.1,
            monitor_detected=True,
            monitor_dx=-0.38,
        )
    assert res.state == ActivityState.GREEN
    assert res.reason == "Seated-Active"

    # Noisy LSTM flips to Looking Away / Turned or Leaning / Head Down while head stays upright & facing monitor
    for bad_label in ("Looking Away / Turned", "Leaning / Head Down"):
        stub.next_output = (bad_label, 0.88)
        for step in range(10):
            res_locked = clf.update(
                True,
                facing_left_mon,
                timestamp=3.0 + step * 0.5,
                monitor_detected=True,
                monitor_dx=-0.38,
            )
            assert res_locked.state == ActivityState.GREEN
            assert res_locked.reason == "Seated-Active"


def test_head_down_vs_looking_away_separation_and_lstm_disambiguation() -> None:
    # 1. Upright head turned horizontally away (facing straight into side camera):
    #    must output Looking Away / Turned even if LSTM predicts Leaning / Head Down
    stub_turn = _StubLSTMPredictor(seq_len=20)
    stub_turn.next_output = ("Seated-Active", 0.90)
    clf_turn = ActivityClassifier(demo_mode=True, lstm_predictor=stub_turn)
    facing_left_mon = _make_rich_33_head_landmarks()
    for i in range(20):
        clf_turn.update(
            True,
            facing_left_mon,
            timestamp=i * 0.1,
            monitor_detected=True,
            monitor_dx=-0.38,
        )

    turned_to_camera = _make_rich_33_head_landmarks(
        nose=(0.78, 0.42, 0.95),
        l_eye=(0.80, 0.39, 0.94),
        r_eye=(0.76, 0.39, 0.93),
        l_ear=(0.84, 0.40, 0.92),
        r_ear=(0.72, 0.40, 0.91),
        mouth_l=(0.79, 0.45, 0.92),
        mouth_r=(0.77, 0.45, 0.92),
    )
    stub_turn.next_output = ("Leaning / Head Down", 0.84)
    for step in range(8):
        clf_turn.update(
            True,
            turned_to_camera,
            timestamp=2.0 + 0.1 * step,
            monitor_detected=True,
            monitor_dx=-0.38,
        )
    res_turn = clf_turn.update(
        True,
        turned_to_camera,
        timestamp=6.0,
        monitor_detected=True,
        monitor_dx=-0.38,
    )
    assert res_turn.state == ActivityState.YELLOW
    assert res_turn.reason == "Looking Away / Turned"

    # 2. Head pitched steeply downward (pitch_down >= 0.065):
    #    must output Leaning / Head Down even if LSTM predicts Looking Away / Turned
    stub_down = _StubLSTMPredictor(seq_len=20)
    stub_down.next_output = ("Seated-Active", 0.90)
    clf_down = ActivityClassifier(demo_mode=True, lstm_predictor=stub_down)
    for i in range(20):
        clf_down.update(
            True,
            facing_left_mon,
            timestamp=i * 0.1,
            monitor_detected=True,
            monitor_dx=-0.38,
        )

    pitched_down = _make_rich_33_head_landmarks(
        nose=(0.74, 0.48, 0.95),
        l_eye=(0.75, 0.45, 0.92),
        r_eye=(0.73, 0.45, 0.15),
        l_ear=(0.80, 0.39, 0.93),
        r_ear=(0.74, 0.39, 0.18),
        mouth_l=(0.75, 0.51, 0.90),
        mouth_r=(0.74, 0.51, 0.25),
    )
    stub_down.next_output = ("Looking Away / Turned", 0.85)
    for step in range(10):
        clf_down.update(
            True,
            pitched_down,
            timestamp=2.0 + 0.1 * step,
            monitor_detected=True,
            monitor_dx=-0.38,
        )
    res_down = clf_down.update(
        True,
        pitched_down,
        timestamp=6.2,
        monitor_detected=True,
        monitor_dx=-0.38,
    )
    assert res_down.state == ActivityState.YELLOW
    assert res_down.reason == "Leaning / Head Down"
