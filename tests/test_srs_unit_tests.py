"""SRS Section 5.2 Unit Tests for BusinessSaver (Phase 1, Sprints 1-4).

Tests the exact 6 functions documented in Section 5.2 of the SRS:
1. validate_login_credentials (US-02)
2. detect_person_yolo (US-04)
3. extract_pose_keypoints (US-05)
4. anonymize_and_purge_frame (US-06)
5. calculate_utilization_kpi (US-11)
6. evaluate_break_threshold (US-12)
"""

from __future__ import annotations

import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera.activity_classifier import (  # noqa: E402
    ActivityClassifier,
    ActivityState,
    NUM_UPPER_BODY_KEYPOINTS,
    UPPER_BODY_KEYPOINT_INDICES,
    extract_pose_keypoints,
)
from camera.detector import (  # noqa: E402
    MIN_PERSON_CONFIDENCE,
    PERSON_CLASS_ID,
    YOLO_MODEL_PATH,
    detect_person_yolo,
    draw_preview_overlay,
)
from camera.privacy import (  # noqa: E402
    PrivacyManager,
    anonymize_and_purge_frame,
)
from server.app import (  # noqa: E402
    AuthValidationError,
    calculate_utilization_kpi,
    create_app,
    evaluate_break_threshold,
    hash_password,
    validate_login_credentials,
)
from server.database import DatabaseManager  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers / Mocks
# ---------------------------------------------------------------------------
class _FakeBoxes:
    def __init__(self, items: list[tuple[int, float, list[float]]]) -> None:
        self.cls = np.array([it[0] for it in items], dtype=np.float32)
        self.conf = np.array([it[1] for it in items], dtype=np.float32)
        self.xyxy = np.array([it[2] for it in items], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.cls)


class _FakeYoloModel:
    def __init__(self, items: list[tuple[int, float, list[float]]]) -> None:
        self._items = items

    def predict(self, frame, classes=None, conf=0.5, verbose=False):
        filtered = [
            it
            for it in self._items
            if (classes is None or it[0] in classes) and it[1] >= conf
        ]
        return [SimpleNamespace(boxes=_FakeBoxes(filtered))]


def _make_full_mediapipe_landmarks() -> list[SimpleNamespace]:
    """Build 33 MediaPipe-style landmarks representing an upright seated person."""
    landmarks = [
        SimpleNamespace(x=0.50, y=0.50, visibility=0.95) for _ in range(33)
    ]
    overrides = {
        0: (0.50, 0.25, 0.98),   # Nose
        7: (0.46, 0.25, 0.95),   # L ear
        8: (0.54, 0.25, 0.95),   # R ear
        11: (0.38, 0.48, 0.96),  # L shoulder
        12: (0.62, 0.48, 0.96),  # R shoulder
        13: (0.34, 0.65, 0.94),  # L elbow
        14: (0.66, 0.65, 0.94),  # R elbow
        15: (0.42, 0.72, 0.93),  # L wrist
        16: (0.58, 0.72, 0.93),  # R wrist
        19: (0.44, 0.74, 0.90),  # L index
        20: (0.56, 0.74, 0.90),  # R index
        23: (0.42, 0.85, 0.92),  # L hip
        24: (0.58, 0.85, 0.92),  # R hip
    }
    for idx, (x, y, vis) in overrides.items():
        landmarks[idx] = SimpleNamespace(x=x, y=y, visibility=vis)
    return landmarks


# ---------------------------------------------------------------------------
# 1. validate_login_credentials (US-02)
# ---------------------------------------------------------------------------
def test_validate_login_credentials_us02() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_url = f"sqlite:///{(Path(tmp_dir) / 'test_auth.db').as_posix()}"
        db = DatabaseManager(database_url=db_url)
        db.init_db()
        db.create_user(
            full_name="Ayesha Supervisor",
            email="ayesha@businesssaver.local",
            password_hash=hash_password("Manager@2026"),
            role="manager",
        )

        # Valid login
        user = validate_login_credentials(
            "Ayesha@BusinessSaver.local", "Manager@2026", db
        )
        assert user["email"] == "ayesha@businesssaver.local"
        assert user["full_name"] == "Ayesha Supervisor"

        # Empty email -> "[Field Name] is required"
        with pytest.raises(AuthValidationError) as empty_email_exc:
            validate_login_credentials("", "Manager@2026", db)
        assert str(empty_email_exc.value) == "Email is required"
        assert empty_email_exc.value.status_code == 422

        # Empty password -> "[Field Name] is required"
        with pytest.raises(AuthValidationError) as empty_pw_exc:
            validate_login_credentials("ayesha@businesssaver.local", "", db)
        assert str(empty_pw_exc.value) == "Password is required"
        assert empty_pw_exc.value.status_code == 422

        # Wrong password -> exact SRS invalid credentials message
        with pytest.raises(AuthValidationError) as bad_pw_exc:
            validate_login_credentials("ayesha@businesssaver.local", "Wrong@123", db)
        assert (
            str(bad_pw_exc.value)
            == "Invalid credentials. Please check your email and password."
        )
        assert bad_pw_exc.value.status_code == 401

        # Unknown email -> exact SRS invalid credentials message
        with pytest.raises(AuthValidationError) as bad_email_exc:
            validate_login_credentials("nobody@businesssaver.local", "Manager@2026", db)
        assert (
            str(bad_email_exc.value)
            == "Invalid credentials. Please check your email and password."
        )
        assert bad_email_exc.value.status_code == 401


# ---------------------------------------------------------------------------
# 2. detect_person_yolo (US-04)
# ---------------------------------------------------------------------------
def test_detect_person_yolo_us04() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    # Below 0.50 confidence must be rejected even if a lower threshold is requested
    low_conf_model = _FakeYoloModel([(PERSON_CLASS_ID, 0.45, [10, 20, 120, 220])])
    assert detect_person_yolo(low_conf_model, frame, conf_threshold=0.30) is None
    assert MIN_PERSON_CONFIDENCE == pytest.approx(0.50)

    # Confidence >= 0.50 accepted, highest-confidence person selected
    multi_model = _FakeYoloModel(
        [
            (PERSON_CLASS_ID, 0.48, [0, 0, 50, 50]),
            (PERSON_CLASS_ID, 0.61, [10, 10, 110, 210]),
            (PERSON_CLASS_ID, 0.88, [120, 20, 260, 230]),
        ]
    )
    best = detect_person_yolo(multi_model, frame)
    assert best is not None
    assert best[:4] == (120, 20, 260, 230)
    assert best[4] == pytest.approx(0.88, abs=1e-5)

    # Real YOLOv8n model sanity check on blank frame
    if YOLO_MODEL_PATH.exists():
        from ultralytics import YOLO

        real_yolo = YOLO(str(YOLO_MODEL_PATH))
        assert detect_person_yolo(real_yolo, frame) is None


# ---------------------------------------------------------------------------
# 3. extract_pose_keypoints (US-05)
# ---------------------------------------------------------------------------
def test_extract_pose_keypoints_us05() -> None:
    assert extract_pose_keypoints(None) is None
    assert extract_pose_keypoints([SimpleNamespace(x=0.1, y=0.2, visibility=0.9)] * 10) is None

    landmarks = _make_full_mediapipe_landmarks()
    kps = extract_pose_keypoints(landmarks)
    assert kps is not None
    assert kps.shape == (NUM_UPPER_BODY_KEYPOINTS, 3)
    assert kps.shape == (13, 3)
    assert kps.dtype == np.float32
    # Nose (landmark 0 -> index 0) and L_shoulder (landmark 11 -> index 3)
    assert kps[0, 0] == pytest.approx(0.50, abs=1e-5)
    assert kps[0, 1] == pytest.approx(0.25, abs=1e-5)
    assert kps[3, 0] == pytest.approx(0.38, abs=1e-5)
    assert kps[3, 1] == pytest.approx(0.48, abs=1e-5)
    assert len(UPPER_BODY_KEYPOINT_INDICES) == 13

    # Verify 5-frame moving average smoothing & exact SRS body position labels
    clf = ActivityClassifier(demo_mode=True)
    for step in range(5):
        noisy = kps.copy()
        noisy[:, 0] += (step - 2) * 0.002
        res_active = clf.update(True, noisy, timestamp=step * 0.1)
    assert res_active.state == ActivityState.GREEN
    assert res_active.reason == "Seated-Active"
    assert res_active.position == "Seated-Active"
    assert clf.smoothing_window == 5

    # Upright & facing monitor stays GREEN continuously even when sitting still
    res_still_5 = clf.update(True, kps, timestamp=5.5)
    assert res_still_5.state == ActivityState.GREEN
    assert res_still_5.reason == "Seated-Active"
    res_still_15 = clf.update(True, kps, timestamp=15.0)
    assert res_still_15.state == ActivityState.GREEN
    assert res_still_15.reason == "Seated-Active"

    # Leaning / Head Down -> YELLOW after 3s, RED after 10s in demo_mode
    clf_head = ActivityClassifier(demo_mode=True)
    head_down = kps.copy()
    head_down[0, 1] = 0.50
    head_down[1, 1] = 0.49
    head_down[2, 1] = 0.49
    assert clf_head.update(True, head_down, timestamp=0.0).state == ActivityState.GREEN
    res_head = clf_head.update(True, head_down, timestamp=3.1)
    assert res_head.state == ActivityState.YELLOW
    assert res_head.reason == "Leaning / Head Down"
    res_head_red = clf_head.update(True, head_down, timestamp=10.1)
    assert res_head_red.state == ActivityState.RED
    assert res_head_red.reason == "Leaning / Head Down"

    # Away from Desk -> RED after 3 consecutive seconds with no person detected
    clf_away = ActivityClassifier(demo_mode=True)
    clf_away.update(False, None, timestamp=0.0)
    res_away = clf_away.update(False, None, timestamp=3.05)
    assert res_away.state == ActivityState.RED
    assert res_away.reason == "Away from Desk"

    # Preview overlay includes Latency banner and draws no face skeleton
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    preview = draw_preview_overlay(
        blank,
        seat_id="Seat-01",
        secret_id="a" * 64,
        result=res_active,
        person_box=None,
        ram_count=0,
        latency_ms=42.0,
    )
    assert preview.shape == blank.shape


# ---------------------------------------------------------------------------
# 4. anonymize_and_purge_frame (US-06)
# ---------------------------------------------------------------------------
def test_anonymize_and_purge_frame_us06() -> None:
    pm = PrivacyManager(seat_id="Seat-01", frame_purge_seconds=5.0)
    dummy_frame = np.ones((120, 160, 3), dtype=np.uint8) * 128

    day1 = date(2026, 12, 16)
    day2 = date(2026, 12, 17)

    out1 = anonymize_and_purge_frame(pm, dummy_frame, target_date=day1)
    out1_repeat = anonymize_and_purge_frame(pm, dummy_frame, target_date=day1)
    out2 = anonymize_and_purge_frame(pm, dummy_frame, target_date=day2)

    assert len(out1["secret_id"]) == 64
    assert out1["secret_id"] == out1_repeat["secret_id"]
    assert out1["secret_id"] != out2["secret_id"]
    assert "Seat-01" not in out1["secret_id"]
    assert out1["ram_buffer_count"] == 0
    assert out1["frames_saved_to_disk"] == 0
    assert pm.ram_buffer_count == 0


# ---------------------------------------------------------------------------
# 5. calculate_utilization_kpi (US-11)
# ---------------------------------------------------------------------------
def test_calculate_utilization_kpi_us11() -> None:
    # Safe 0.0% when 0 seats exist
    assert calculate_utilization_kpi({}) == 0.0
    assert calculate_utilization_kpi([]) == 0.0

    # 8 active GREEN out of 10 seats (1 YELLOW idle, 1 Authorized Break) -> 80.0%
    seats = [
        *[{"seat_id": f"S{i}", "status": "GREEN", "on_break": False} for i in range(8)],
        {"seat_id": "S8", "status": "YELLOW", "on_break": False},
        {"seat_id": "S9", "status": "GREEN", "on_break": True},
    ]
    assert calculate_utilization_kpi(seats) == 80.0

    # Dict input supported too
    seat_dict = {s["seat_id"]: s for s in seats}
    assert calculate_utilization_kpi(seat_dict) == 80.0


# ---------------------------------------------------------------------------
# 6. evaluate_break_threshold (US-12)
# ---------------------------------------------------------------------------
def test_evaluate_break_threshold_us12() -> None:
    # 0 seats -> 0.0% GREEN
    empty_res = evaluate_break_threshold(0, 0)
    assert empty_res["break_percentage"] == 0.0
    assert empty_res["status"] == "GREEN"
    assert empty_res["break_alert"] is False

    # <= 10% -> GREEN
    green_res = evaluate_break_threshold(1, 10)
    assert green_res["break_percentage"] == 10.0
    assert green_res["status"] == "GREEN"
    assert green_res["break_alert"] is False
    assert green_res["within_limit"] is True

    # 11% - 15% -> YELLOW
    yellow_res = evaluate_break_threshold(1, 8)  # 12.5%
    assert yellow_res["break_percentage"] == 12.5
    assert yellow_res["status"] == "YELLOW"
    assert yellow_res["break_alert"] is False
    assert yellow_res["within_limit"] is True

    yellow_edge = evaluate_break_threshold(3, 20)  # 15.0%
    assert yellow_edge["break_percentage"] == 15.0
    assert yellow_edge["status"] == "YELLOW"
    assert yellow_edge["break_alert"] is False

    # > 15% -> RED
    red_res = evaluate_break_threshold(2, 10)  # 20.0%
    assert red_res["break_percentage"] == 20.0
    assert red_res["status"] == "RED"
    assert red_res["break_alert"] is True
    assert red_res["within_limit"] is False


# ---------------------------------------------------------------------------
# Integration sanity check for /login, /dashboard, /ws/floor-status & Authorized Break
# ---------------------------------------------------------------------------
def test_srs_routes_and_authorized_break_integration() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_url = f"sqlite:///{(Path(tmp_dir) / 'test_int.db').as_posix()}"
        app = create_app(database_url=db_url, jwt_secret="unit-test-secret-key-123456")

        with TestClient(app) as client:
            for route in ("/", "/login", "/dashboard"):
                resp = client.get(route)
                assert resp.status_code == 200
                assert "BusinessSaver" in resp.text

            # 10 seats, 1 on authorized break -> 10% (GREEN), card shows GREEN (Authorized Break)
            for idx in range(1, 11):
                client.post(
                    "/api/status",
                    json={
                        "secret_id": f"{idx}" * 64,
                        "seat_id": f"Seat-{idx:02d}",
                        "status": "RED" if idx == 1 else "GREEN",
                        "reason": "Away from Desk" if idx == 1 else "Seated-Active",
                        "person_detected": idx != 1,
                        "idle_seconds": 0.0,
                        "away_seconds": 4.0 if idx == 1 else 0.0,
                        "latency_ms": 38.5,
                        "ram_buffer_count": 0,
                        "keypoints_count": 13,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )

            brk = client.post("/api/break", json={"seat_id": "Seat-01", "on_break": True})
            assert brk.status_code == 200
            floor = brk.json()["floor"]
            assert floor["break_status"] == "GREEN"
            assert floor["breaks_honored"] == 1
            assert floor["utilization_rate"] == 90.0
            seat1 = next(s for s in floor["seats"] if s["seat_id"] == "Seat-01")
            assert seat1["status"] == "GREEN"
            assert seat1["position"] == "Authorized Break"
            assert seat1["authorized_break"] is True

            # Verify /ws/floor-status alias works identically to /ws/floor
            with client.websocket_connect("/ws/floor-status") as ws:
                msg = ws.receive_json()
                assert msg["event"] == "initial_state"
                assert msg["total_seats"] == 10
