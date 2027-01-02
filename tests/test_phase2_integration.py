"""Phase 2 (US-11) End-to-End Integration Tests for BusinessSaver.

Tests the complete pipeline end-to-end using FastAPI ``TestClient``, an isolated
temporary SQLite database (via ``tmp_path`` so ``server/businessesaver.db`` is
never modified), and the real ``ActivityClassifier`` + ``LSTMPosturePredictor``
(``models/posture_lstm.pt`` & ``models/posture_lstm_meta.json``):

1. Auth & Dashboard Security Flow (register, login, JWT validation, 401/200)
2. Full Camera-to-Database-to-Dashboard Pipeline (Seated-Active, distraction
   escalations for Using Mobile Phone / Looking Away / Leaning-Head Down,
   Away from Desk, recovery, SQLite persistence, and dashboard API/WS sync)
3. Privacy-by-Design Verification (zero media files written to disk, RAM-only
   purge, daily rotating SHA-256 worker hashes, no raw PII or frames in SQLite)
4. USB Portability Verification (relative path resolution from project root
   and zero hardcoded absolute user paths)
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera.activity_classifier import (  # noqa: E402
    ActivityClassifier,
    ActivityResult,
    ActivityState,
    NUM_UPPER_BODY_KEYPOINTS,
)
from camera.camera_source import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from camera.detector import (  # noqa: E402
    POSE_MODEL_PATH,
    build_status_payload,
    draw_preview_overlay,
)
from camera.lstm_model import (  # noqa: E402
    DEFAULT_LSTM_META_REL_PATH,
    DEFAULT_LSTM_MODEL_REL_PATH,
    LSTMPosturePredictor,
)
from camera.privacy import PrivacyManager, anonymize_and_purge_frame  # noqa: E402
from server.app import create_app  # noqa: E402
from server.database import RETENTION_DAYS, resolve_sqlite_path  # noqa: E402

MEDIA_EXTENSIONS = {".jpg", ".jpeg", ".png", ".mp4", ".avi"}
HARDCODED_USER_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]Users[\\/]|/Users/|/home/)",
    re.IGNORECASE,
)
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
DATASET_CSV_PATH = PROJECT_ROOT / "data" / "pose_dataset.csv"


# ---------------------------------------------------------------------------
# Helpers for realistic multi-frame pose sequences & pipeline assertions
# ---------------------------------------------------------------------------
def _load_dataset_window(start_idx: int, length: int = 20) -> list[tuple[bool, float, float, np.ndarray]]:
    """Load a contiguous window of real MediaPipe pose samples from data/pose_dataset.csv."""
    with DATASET_CSV_PATH.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [row for idx, row in enumerate(reader) if start_idx <= idx < start_idx + length]

    assert len(rows) == length, f"Expected {length} rows starting at {start_idx}, got {len(rows)}"
    samples: list[tuple[bool, float, float, np.ndarray]] = []
    for row in rows:
        mon_det = bool(int(float(row["monitor_detected"])))
        mon_dx = float(row["monitor_dx"])
        mon_dy = float(row["monitor_dy"])
        kps = np.array(
            [
                [
                    float(row[f"kp{kp_idx}_x"]),
                    float(row[f"kp{kp_idx}_y"]),
                    float(row[f"kp{kp_idx}_vis"]),
                ]
                for kp_idx in range(NUM_UPPER_BODY_KEYPOINTS)
            ],
            dtype=np.float32,
        )
        samples.append((mon_det, mon_dx, mon_dy, kps))
    return samples


def _make_turned_away_sequence() -> list[tuple[bool, float, float, np.ndarray]]:
    """Construct realistic multi-frame keypoints turned away from a left-side monitor."""
    base = np.array(
        [
            [0.83, 0.57, 0.95],  # 0: nose turned right (away from monitor_dx=-0.38)
            [0.78, 0.56, 0.92],  # 1: L_ear
            [0.86, 0.56, 0.88],  # 2: R_ear
            [0.84, 0.62, 0.95],  # 3: L_shoulder
            [0.76, 0.62, 0.92],  # 4: R_shoulder
            [0.85, 0.72, 0.80],  # 5: L_elbow
            [0.75, 0.72, 0.80],  # 6: R_elbow
            [0.80, 0.75, 0.75],  # 7: L_wrist
            [0.70, 0.75, 0.75],  # 8: R_wrist
            [0.78, 0.76, 0.70],  # 9: L_index
            [0.68, 0.76, 0.70],  # 10: R_index
            [0.86, 0.85, 0.90],  # 11: L_hip
            [0.78, 0.85, 0.90],  # 12: R_hip
        ],
        dtype=np.float32,
    )
    sequence: list[tuple[bool, float, float, np.ndarray]] = []
    for step in range(20):
        frame_kps = base.copy()
        frame_kps[:, 0] += np.float32(0.001 * ((step % 3) - 1))
        sequence.append((True, -0.38, 0.10, frame_kps))
    return sequence


def _feed_sequence_and_track_transitions(
    classifier: ActivityClassifier,
    privacy: PrivacyManager,
    sequence: list[tuple[bool, float, float, np.ndarray]],
    steps: int,
    start_time: float,
    dt: float = 0.2,
    phone_detected: bool = False,
) -> tuple[list[ActivityResult], float]:
    """Feed multi-frame sequence through PrivacyManager + ActivityClassifier."""
    results: list[ActivityResult] = []
    t = start_time
    dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)

    for step in range(steps):
        mon_det, mon_dx, mon_dy, kps = sequence[step % len(sequence)]
        privacy.hold_frame_in_ram(dummy_frame)
        res = classifier.update(
            person_detected=True,
            landmarks=kps,
            timestamp=t,
            phone_detected=phone_detected,
            monitor_detected=mon_det,
            monitor_dx=mon_dx,
            monitor_dy=mon_dy,
        )
        privacy.clear_ram_buffer()
        assert privacy.ram_buffer_count == 0
        results.append(res)
        t += dt

    return results, t


def _post_camera_event(
    client: TestClient,
    seat_id: str,
    secret_id: str,
    result: ActivityResult,
    person_detected: bool,
    ram_count: int = 0,
    latency_ms: float = 24.5,
) -> dict[str, Any]:
    """Build exact detector.py JSON payload and post to /api/status."""
    payload = build_status_payload(
        seat_id=seat_id,
        secret_id=secret_id,
        result=result,
        person_detected=person_detected,
        ram_count=ram_count,
        latency_ms=latency_ms,
    )
    resp = client.post("/api/status", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _collect_media_files(root: Path, skip_dirs: set[str] | None = None) -> set[Path]:
    """Return any image/video files beneath ``root`` (excluding skipped dirs)."""
    found: set[Path] = set()
    if not root.exists():
        return found
    excluded = skip_dirs or set()
    for path in root.rglob("*"):
        if any(part in excluded for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS:
            found.add(path.resolve())
    return found


@pytest.fixture()
def isolated_env(tmp_path: Path) -> Iterator[tuple[TestClient, Path, Any]]:
    """Create an isolated FastAPI TestClient backed by a temporary SQLite DB."""
    db_path = tmp_path / "phase2_integration.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    real_db_path = (PROJECT_ROOT / "server" / "businessesaver.db").resolve()
    real_db_mtime_before = real_db_path.stat().st_mtime_ns if real_db_path.exists() else None

    app = create_app(
        database_url=db_url,
        jwt_secret="phase2-us11-integration-test-jwt-secret-key",
    )
    with TestClient(app) as client:
        yield client, db_path, app

    if real_db_mtime_before is not None:
        assert real_db_path.stat().st_mtime_ns == real_db_mtime_before


# ---------------------------------------------------------------------------
# 1. Auth & Dashboard Security Flow
# ---------------------------------------------------------------------------
def test_auth_and_dashboard_security_flow(isolated_env: tuple[TestClient, Path, Any]) -> None:
    client, _, _ = isolated_env

    # Protected auth profile endpoint rejects unauthenticated / invalid requests
    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"}).status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Token not-bearer"}).status_code == 401

    # Register manager account
    reg_payload = {
        "full_name": "Phase2 Manager",
        "email": "manager.phase2@businesssaver.local",
        "password": "Manager@2027",
        "role": "manager",
    }
    reg_resp = client.post("/auth/register", json=reg_payload)
    assert reg_resp.status_code == 201, reg_resp.text
    reg_data = reg_resp.json()
    assert reg_data["token_type"] == "bearer"
    assert reg_data["access_token"]
    assert reg_data["user"]["email"] == "manager.phase2@businesssaver.local"
    assert "password_hash" not in reg_data["user"]

    # Duplicate registration rejected
    dup_resp = client.post("/auth/register", json=reg_payload)
    assert dup_resp.status_code == 409

    # Bad password fails login
    bad_login = client.post(
        "/auth/login",
        json={"email": "manager.phase2@businesssaver.local", "password": "WrongPassword!9"},
    )
    assert bad_login.status_code == 401

    # Valid sign-in returns fresh JWT token
    login_resp = client.post(
        "/auth/login",
        json={"email": "manager.phase2@businesssaver.local", "password": "Manager@2027"},
    )
    assert login_resp.status_code == 200, login_resp.text
    token = login_resp.json()["access_token"]
    auth_headers = {"Authorization": f"Bearer {token}"}

    # Authenticated requests succeed (200 OK)
    me_resp = client.get("/auth/me", headers=auth_headers)
    assert me_resp.status_code == 200, me_resp.text
    assert me_resp.json()["user"]["email"] == "manager.phase2@businesssaver.local"
    assert me_resp.json()["user"]["role"] == "manager"

    for route in ("/health", "/", "/login", "/dashboard", "/style.css", "/app.js", "/api/floor"):
        resp = client.get(route, headers=auth_headers)
        assert resp.status_code == 200, f"Expected 200 for {route}, got {resp.status_code}"


# ---------------------------------------------------------------------------
# 2. Full Camera-to-Database-to-Dashboard Pipeline
# ---------------------------------------------------------------------------
def test_full_camera_to_database_to_dashboard_pipeline(
    isolated_env: tuple[TestClient, Path, Any],
) -> None:
    client, db_path, app = isolated_env

    # Authenticate manager session first
    reg_resp = client.post(
        "/auth/register",
        json={
            "full_name": "Floor Supervisor",
            "email": "supervisor@businesssaver.local",
            "password": "Manager@2027",
        },
    )
    assert reg_resp.status_code == 201
    auth_headers = {"Authorization": f"Bearer {reg_resp.json()['access_token']}"}

    # Load real ActivityClassifier + LSTMPosturePredictor (models/posture_lstm.pt)
    classifier = ActivityClassifier.from_config({"demo_mode": True, "use_lstm": True})
    assert isinstance(classifier.lstm_predictor, LSTMPosturePredictor)
    assert classifier.lstm_predictor.is_available is True
    assert classifier.lstm_predictor.model is not None
    assert next(classifier.lstm_predictor.model.parameters()).device == torch.device("cpu")

    seat_id = "Seat-01"
    privacy = PrivacyManager(seat_id=seat_id, frame_purge_seconds=5.0)
    secret_id = privacy.get_secret_id()

    seated_active_seq = _load_dataset_window(296, 20)
    phone_seq = _load_dataset_window(4655, 20)
    head_down_seq = _load_dataset_window(3689, 20)
    looking_away_seq = _make_turned_away_sequence()

    posted_events: list[tuple[str, str]] = []
    t = 0.0

    with client.websocket_connect("/ws/floor") as ws:
        initial_ws = ws.receive_json()
        assert initial_ws["event"] == "initial_state"
        assert initial_ws["total_seats"] == 0

        # A. Normal working posture: Seated-Active -> GREEN (real LSTM active after 20 frames)
        active_results, t = _feed_sequence_and_track_transitions(
            classifier, privacy, seated_active_seq, steps=25, start_time=t
        )
        res_green = active_results[-1]
        assert res_green.state == ActivityState.GREEN
        assert res_green.reason == "Seated-Active"
        assert res_green.ai_source == "LSTM"
        assert res_green.ai_confidence is not None and res_green.ai_confidence >= 0.55

        _post_camera_event(client, seat_id, secret_id, res_green, person_detected=True)
        posted_events.append(("GREEN", "Seated-Active"))
        ws_green = ws.receive_json()
        assert ws_green["event"] == "floor_update"
        assert ws_green["status_counts"] == {"GREEN": 1, "YELLOW": 0, "RED": 0}

        floor = client.get("/api/floor", headers=auth_headers).json()
        assert floor["total_seats"] == 1
        assert floor["utilization_rate"] == 100.0
        assert floor["seats"][0]["status"] == "GREEN"
        assert floor["seats"][0]["position"] == "Seated-Active"
        assert floor["seats"][0]["check_in_message"] is None

        # B1. Using Mobile Phone -> YELLOW -> RED via real LSTM sequence
        phone_results, t = _feed_sequence_and_track_transitions(
            classifier, privacy, phone_seq, steps=80, start_time=t
        )
        phone_yellow = next(
            r for r in phone_results
            if r.state == ActivityState.YELLOW and r.reason == "Using Mobile Phone"
        )
        assert phone_yellow.ai_source == "LSTM"
        phone_red = phone_results[-1]
        assert phone_red.state == ActivityState.RED
        assert phone_red.reason == "Using Mobile Phone"
        assert phone_red.ai_source == "LSTM"

        _post_camera_event(client, seat_id, secret_id, phone_yellow, person_detected=True)
        posted_events.append(("YELLOW", "Using Mobile Phone"))
        assert ws.receive_json()["status_counts"] == {"GREEN": 0, "YELLOW": 1, "RED": 0}

        floor_py = client.get("/api/floor", headers=auth_headers).json()
        assert floor_py["seats"][0]["status"] == "YELLOW"
        assert floor_py["seats"][0]["activity_label"] == "Using Mobile Phone"
        assert floor_py["seats"][0]["check_in_message"] is not None

        _post_camera_event(client, seat_id, secret_id, phone_red, person_detected=True)
        posted_events.append(("RED", "Using Mobile Phone"))
        assert ws.receive_json()["status_counts"] == {"GREEN": 0, "YELLOW": 0, "RED": 1}

        # Recover briefly to Seated-Active (GREEN)
        rec1_results, t = _feed_sequence_and_track_transitions(
            classifier, privacy, seated_active_seq, steps=15, start_time=t
        )
        assert rec1_results[-1].state == ActivityState.GREEN

        # B2. Looking Away / Turned -> YELLOW -> RED
        away_look_results, t = _feed_sequence_and_track_transitions(
            classifier, privacy, looking_away_seq, steps=60, start_time=t
        )
        look_yellow = next(
            r for r in away_look_results
            if r.state == ActivityState.YELLOW and r.reason == "Looking Away / Turned"
        )
        look_red = away_look_results[-1]
        assert look_red.state == ActivityState.RED
        assert look_red.reason == "Looking Away / Turned"

        _post_camera_event(client, seat_id, secret_id, look_yellow, person_detected=True)
        posted_events.append(("YELLOW", "Looking Away / Turned"))
        ws.receive_json()

        _post_camera_event(client, seat_id, secret_id, look_red, person_detected=True)
        posted_events.append(("RED", "Looking Away / Turned"))
        ws.receive_json()

        floor_lr = client.get("/api/floor", headers=auth_headers).json()
        assert floor_lr["seats"][0]["status"] == "RED"
        assert floor_lr["seats"][0]["activity_label"] == "Looking Away / Turned"

        # Recover briefly to Seated-Active (GREEN)
        rec2_results, t = _feed_sequence_and_track_transitions(
            classifier, privacy, seated_active_seq, steps=15, start_time=t
        )
        assert rec2_results[-1].state == ActivityState.GREEN

        # B3. Leaning / Head Down -> YELLOW -> RED
        hd_results, t = _feed_sequence_and_track_transitions(
            classifier, privacy, head_down_seq, steps=60, start_time=t
        )
        hd_yellow = next(
            r for r in hd_results
            if r.state == ActivityState.YELLOW and r.reason == "Leaning / Head Down"
        )
        hd_red = hd_results[-1]
        assert hd_red.state == ActivityState.RED
        assert hd_red.reason == "Leaning / Head Down"

        _post_camera_event(client, seat_id, secret_id, hd_yellow, person_detected=True)
        posted_events.append(("YELLOW", "Leaning / Head Down"))
        ws.receive_json()

        _post_camera_event(client, seat_id, secret_id, hd_red, person_detected=True)
        posted_events.append(("RED", "Leaning / Head Down"))
        ws.receive_json()

        floor_hd = client.get("/api/floor", headers=auth_headers).json()
        assert floor_hd["seats"][0]["status"] == "RED"
        assert floor_hd["seats"][0]["position"] == "Leaning / Head Down"

        # C. Absence: Away from Desk (>= 3s no person) -> RED, clearing LSTM buffer
        away_results: list[ActivityResult] = []
        for _ in range(20):
            away_results.append(classifier.update(False, None, timestamp=t))
            t += 0.2
        assert len(classifier.lstm_predictor.buffer) == 0
        res_away = away_results[-1]
        assert res_away.state == ActivityState.RED
        assert res_away.reason == "Away from Desk"
        assert res_away.away_seconds >= 3.0

        _post_camera_event(client, seat_id, secret_id, res_away, person_detected=False)
        posted_events.append(("RED", "Away from Desk"))
        ws.receive_json()

        floor_away = client.get("/api/floor", headers=auth_headers).json()
        assert floor_away["seats"][0]["status"] == "RED"
        assert floor_away["seats"][0]["person_detected"] is False
        assert floor_away["seats"][0]["position"] == "Away from Desk"
        assert floor_away["utilization_rate"] == 0.0

        # D. Recovery back to Seated-Active -> GREEN
        recovery_results, t = _feed_sequence_and_track_transitions(
            classifier, privacy, seated_active_seq, steps=25, start_time=t
        )
        res_recovered = recovery_results[-1]
        assert res_recovered.state == ActivityState.GREEN
        assert res_recovered.reason == "Seated-Active"
        assert res_recovered.ai_source == "LSTM"

        _post_camera_event(client, seat_id, secret_id, res_recovered, person_detected=True)
        posted_events.append(("GREEN", "Seated-Active"))
        ws_rec = ws.receive_json()
        assert ws_rec["status_counts"] == {"GREEN": 1, "YELLOW": 0, "RED": 0}

        final_floor = client.get("/api/floor", headers=auth_headers).json()
        assert final_floor["total_seats"] == 1
        assert final_floor["status_counts"] == {"GREEN": 1, "YELLOW": 0, "RED": 0}
        assert final_floor["utilization_rate"] == 100.0
        assert final_floor["seats"][0]["status"] == "GREEN"
        assert final_floor["seats"][0]["activity_label"] == "Seated-Active"
        assert final_floor["seats"][0]["position"] == "Seated-Active"
        assert final_floor["seats"][0]["daily_agent_hash"] == secret_id

    # Verify stored events and counts directly in the isolated SQLite database
    assert app.state.db.count_activity_logs() == len(posted_events)
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT seat_id, daily_agent_hash, status, activity_label FROM activity_logs ORDER BY id ASC;"
        ).fetchall()

    assert len(rows) == len(posted_events)
    assert [(r[2], r[3]) for r in rows] == posted_events
    assert all(r[0] == seat_id and r[1] == secret_id for r in rows)


# ---------------------------------------------------------------------------
# 3. Privacy-by-Design Verification
# ---------------------------------------------------------------------------
def test_privacy_by_design_zero_media_files_and_hashed_ids(
    isolated_env: tuple[TestClient, Path, Any],
    tmp_path: Path,
) -> None:
    client, db_path, _ = isolated_env

    skip_dirs = {".venv", ".git", "__pycache__", ".pytest_cache"}
    project_media_before = _collect_media_files(PROJECT_ROOT, skip_dirs=skip_dirs)
    tmp_media_before = _collect_media_files(tmp_path)

    seat_id = "Seat-Privacy-01"
    privacy = PrivacyManager(seat_id=seat_id, frame_purge_seconds=5.0)
    classifier = ActivityClassifier.from_config({"demo_mode": True, "use_lstm": True})

    # Exercise full RAM-only frame handling, preview overlay rendering, classifier, and API ingestion
    dummy_frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    today = date.today()
    tomorrow = today + timedelta(days=1)

    today_hash = privacy.get_secret_id(target_date=today)
    tomorrow_hash = privacy.get_secret_id(target_date=tomorrow)
    assert SHA256_HEX_RE.match(today_hash)
    assert SHA256_HEX_RE.match(tomorrow_hash)
    assert today_hash != tomorrow_hash
    assert seat_id not in today_hash

    anon_meta = anonymize_and_purge_frame(privacy, dummy_frame, target_date=today)
    assert anon_meta["secret_id"] == today_hash
    assert anon_meta["ram_buffer_count"] == 0
    assert anon_meta["frames_saved_to_disk"] == 0

    seated_seq = _load_dataset_window(296, 20)
    results, _ = _feed_sequence_and_track_transitions(
        classifier, privacy, seated_seq, steps=20, start_time=0.0
    )
    preview = draw_preview_overlay(
        dummy_frame,
        seat_id=seat_id,
        secret_id=today_hash,
        result=results[-1],
        person_box=(80, 40, 220, 230, 0.91),
        ram_count=privacy.ram_buffer_count,
        latency_ms=19.4,
    )
    assert preview.shape == dummy_frame.shape
    assert privacy.ram_buffer_count == 0

    _post_camera_event(client, seat_id, today_hash, results[-1], person_detected=True)

    # Zero image or video files written to workspace or temp directories
    project_media_after = _collect_media_files(PROJECT_ROOT, skip_dirs=skip_dirs)
    tmp_media_after = _collect_media_files(tmp_path)
    assert project_media_after == project_media_before
    assert tmp_media_after == tmp_media_before

    # Inspect SQLite schema & rows to ensure no raw PII or frame data is persisted
    with sqlite3.connect(str(db_path)) as conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(activity_logs);").fetchall()]
        assert cols == [
            "id",
            "seat_id",
            "daily_agent_hash",
            "status",
            "activity_label",
            "on_break",
            "recorded_at",
            "expires_at",
        ]
        log_rows = conn.execute(
            "SELECT daily_agent_hash, recorded_at, expires_at FROM activity_logs;"
        ).fetchall()

    assert len(log_rows) == 1
    stored_hash, recorded_iso, expires_iso = log_rows[0]
    assert stored_hash == today_hash
    assert SHA256_HEX_RE.match(stored_hash)
    assert (datetime.fromisoformat(expires_iso) - datetime.fromisoformat(recorded_iso)) == timedelta(
        days=RETENTION_DAYS
    )


# ---------------------------------------------------------------------------
# 4. USB Portability Verification
# ---------------------------------------------------------------------------
def test_usb_portability_relative_paths_and_no_hardcoded_user_paths() -> None:
    required_rel_paths = (
        Path("config.json"),
        DEFAULT_LSTM_MODEL_REL_PATH,
        DEFAULT_LSTM_META_REL_PATH,
        Path("models") / "pose_landmarker_lite.task",
    )

    for rel_path in required_rel_paths:
        assert not rel_path.is_absolute(), f"{rel_path} must remain relative"
        resolved = (PROJECT_ROOT / rel_path).resolve()
        assert resolved.exists(), f"Missing portable project asset: {resolved}"
        assert resolved.is_relative_to(PROJECT_ROOT.resolve())

    # Module path constants resolve relative to PROJECT_ROOT
    assert DEFAULT_CONFIG_PATH.resolve() == (PROJECT_ROOT / "config.json").resolve()
    assert POSE_MODEL_PATH.resolve() == (PROJECT_ROOT / "models" / "pose_landmarker_lite.task").resolve()
    assert resolve_sqlite_path("sqlite:///server/businessesaver.db").resolve() == (
        PROJECT_ROOT / "server" / "businessesaver.db"
    ).resolve()

    predictor = LSTMPosturePredictor()
    assert predictor.is_available is True
    assert predictor.model_path.resolve() == (PROJECT_ROOT / "models" / "posture_lstm.pt").resolve()
    assert predictor.meta_path.resolve() == (PROJECT_ROOT / "models" / "posture_lstm_meta.json").resolve()

    # Check config.json & LSTM metadata JSON text for hardcoded user paths
    config_text = (PROJECT_ROOT / "config.json").read_text(encoding="utf-8")
    meta_text = (PROJECT_ROOT / "models" / "posture_lstm_meta.json").read_text(encoding="utf-8")
    assert not HARDCODED_USER_PATH_RE.search(config_text), "Hardcoded user path found in config.json"
    assert not HARDCODED_USER_PATH_RE.search(meta_text), "Hardcoded user path found in posture_lstm_meta.json"

    cfg = load_config()
    for val in cfg.values():
        if isinstance(val, str):
            assert not HARDCODED_USER_PATH_RE.search(val)

    meta = json.loads(meta_text)
    assert meta["seq_len"] == 20
    assert len(meta["feature_columns"]) == 42

    # Verify PyTorch checkpoint contains only tensors and numeric hyperparameters (no user paths)
    ckpt = torch.load(predictor.model_path, map_location="cpu", weights_only=False)
    assert isinstance(ckpt, dict)
    for key, val in ckpt.items():
        if isinstance(val, str):
            assert not HARDCODED_USER_PATH_RE.search(val), f"Hardcoded user path in checkpoint key {key}"
