"""Automated self-test suite for BusinessSaver Phase 1 Part 2 Backend Server."""

from __future__ import annotations

import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.app import create_app  # noqa: E402
from server.database import DatabaseManager, RETENTION_DAYS  # noqa: E402


def run_all_tests() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_businessesaver.db"
        db_url = f"sqlite:///{db_path.as_posix()}"

        # 1. Test 30-day retention expiry directly and via app startup lifespan
        db = DatabaseManager(database_url=db_url)
        db.init_db()

        old_time = datetime.now(timezone.utc) - timedelta(days=31)
        old_row = db.log_activity(
            seat_id="Seat-Expired",
            daily_agent_hash="hash-expired",
            status="RED",
            activity_label="Old log",
            on_break=False,
            recorded_at=old_time,
        )
        recorded_dt = datetime.fromisoformat(old_row["recorded_at"])
        expires_dt = datetime.fromisoformat(old_row["expires_at"])
        assert (expires_dt - recorded_dt) == timedelta(days=RETENTION_DAYS), (
            "expires_at must be exactly 30 days after recorded_at"
        )

        fresh_row = db.log_activity(
            seat_id="Seat-Fresh",
            daily_agent_hash="hash-fresh",
            status="GREEN",
            activity_label="Active",
            on_break=False,
        )
        assert db.count_activity_logs() == 2

        # Boot app and confirm lifespan auto-deletes expired row on startup
        app = create_app(database_url=db_url, jwt_secret="test-secret-key-for-selftest-only-12345")

        with TestClient(app) as client:
            assert db.count_activity_logs() == 1, (
                "Startup cleanup should delete the 31-day-old row"
            )
            remaining = db.get_latest_seat_logs()
            assert len(remaining) == 1 and remaining[0]["id"] == fresh_row["id"]
            print("[PASS] 30-day retention expiry & startup cleanup verified.")

            # 2. Health & Dashboard static routes
            health_resp = client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["status"] == "ok"
            assert health_resp.json()["database_backend"] == "sqlite"

            index_resp = client.get("/")
            assert index_resp.status_code == 200, index_resp.text
            assert "text/html" in index_resp.headers.get("content-type", "")
            assert "BusinessSaver" in index_resp.text

            css_resp = client.get("/style.css")
            assert css_resp.status_code == 200, css_resp.text
            assert "text/css" in css_resp.headers.get("content-type", "")

            js_resp = client.get("/app.js")
            assert js_resp.status_code == 200, js_resp.text
            assert "javascript" in js_resp.headers.get("content-type", "")
            print("[PASS] Dashboard HTML, CSS, and JS routes (200 OK) verified.")

            # 3. Password validation checks
            bad_passwords = [
                "Ab1!",                     # < 8 chars
                "Ab1!Ab1!Ab1!Ab1!Ab1!A",    # > 20 chars
                "manager123!",              # no uppercase
                "MANAGER123!",              # no lowercase
                "ManagerPass!",             # no number
                "ManagerPass123",           # no special char
            ]
            for bad_pw in bad_passwords:
                resp = client.post(
                    "/auth/register",
                    json={
                        "full_name": "Test Manager",
                        "email": "manager@example.com",
                        "password": bad_pw,
                    },
                )
                assert resp.status_code == 422, f"Expected 422 for weak password {bad_pw!r}"

            # 4. Manager registration & duplicate rejection
            valid_pw = "Manager@2026"
            reg_resp = client.post(
                "/auth/register",
                json={
                    "full_name": "Alex Manager",
                    "email": "Alex.Manager@BusinessSaver.local",
                    "password": valid_pw,
                },
            )
            assert reg_resp.status_code == 201, reg_resp.text
            reg_data = reg_resp.json()
            assert "access_token" in reg_data
            assert reg_data["token_type"] == "bearer"
            assert reg_data["user"]["email"] == "alex.manager@businesssaver.local"
            assert "password_hash" not in reg_data["user"]

            dup_resp = client.post(
                "/auth/register",
                json={
                    "full_name": "Alex Manager",
                    "email": "alex.manager@businesssaver.local",
                    "password": valid_pw,
                },
            )
            assert dup_resp.status_code == 409

            # 5. Login (JSON + form) & /auth/me
            login_resp = client.post(
                "/auth/login",
                json={
                    "email": "alex.manager@businesssaver.local",
                    "password": valid_pw,
                },
            )
            assert login_resp.status_code == 200, login_resp.text
            token = login_resp.json()["access_token"]

            form_login = client.post(
                "/auth/login",
                data={
                    "username": "alex.manager@businesssaver.local",
                    "password": valid_pw,
                },
            )
            assert form_login.status_code == 200, form_login.text

            bad_login = client.post(
                "/auth/login",
                json={
                    "email": "alex.manager@businesssaver.local",
                    "password": "WrongPassword1!",
                },
            )
            assert bad_login.status_code == 401

            me_resp = client.get(
                "/auth/me", headers={"Authorization": f"Bearer {token}"}
            )
            assert me_resp.status_code == 200
            assert me_resp.json()["user"]["email"] == "alex.manager@businesssaver.local"
            print("[PASS] Manager registration, password validation, login & JWT verified.")

            # 6. Exact camera/detector.py payload + WebSocket broadcast + YELLOW/RED check-ins
            with client.websocket_connect("/ws/floor") as ws:
                initial_ws = ws.receive_json()
                assert initial_ws["event"] == "initial_state"

                detector_payload_seat1 = {
                    "secret_id": "a" * 64,
                    "seat_id": "Seat-01",
                    "status": "GREEN",
                    "reason": "Active",
                    "person_detected": True,
                    "idle_seconds": 0.0,
                    "away_seconds": 0.0,
                    "ram_buffer_count": 0,
                    "keypoints_count": 13,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                s1_resp = client.post("/api/status", json=detector_payload_seat1)
                assert s1_resp.status_code == 200, s1_resp.text
                ws_msg = ws.receive_json()
                assert ws_msg["event"] == "floor_update"

                s2_resp = client.post(
                    "/api/status",
                    json={
                        "secret_id": "b" * 64,
                        "seat_id": "Seat-02",
                        "status": "YELLOW",
                        "reason": "Idle > 5s",
                        "person_detected": True,
                        "idle_seconds": 6.4,
                        "away_seconds": 0.0,
                        "ram_buffer_count": 0,
                        "keypoints_count": 13,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
                assert s2_resp.status_code == 200
                ws_msg2 = ws.receive_json()
                assert ws_msg2["event"] == "floor_update"

                s3_resp = client.post(
                    "/api/status",
                    json={
                        "secret_id": "c" * 64,
                        "seat_id": "Seat-03",
                        "status": "RED",
                        "reason": "Away > 10s",
                        "person_detected": False,
                        "idle_seconds": 0.0,
                        "away_seconds": 12.1,
                        "ram_buffer_count": 0,
                        "keypoints_count": 13,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )
                assert s3_resp.status_code == 200
                ws_msg3 = ws.receive_json()
                assert ws_msg3["event"] == "floor_update"

                # Add 5 more GREEN seats (total 9 seats including Seat-Fresh) -> test <=15% vs >15%
                for idx in range(4, 9):
                    client.post(
                        "/api/status",
                        json={
                            "secret_id": f"{idx}" * 64,
                            "seat_id": f"Seat-0{idx}",
                            "status": "GREEN",
                            "reason": "Active",
                            "person_detected": True,
                            "idle_seconds": 0.0,
                            "away_seconds": 0.0,
                            "ram_buffer_count": 0,
                            "keypoints_count": 13,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    ws.receive_json()

                # 7. Break toggle & 15% alert threshold
                # 1 of 9 seats on break = 11.11% -> break_alert must be False
                b1 = client.post("/api/break", json={"seat_id": "Seat-01"})
                assert b1.status_code == 200
                b1_data = b1.json()
                assert b1_data["seat"]["on_break"] is True
                assert b1_data["floor"]["seats_on_break"] == 1
                assert b1_data["floor"]["break_percentage"] < 15.0
                assert b1_data["floor"]["break_alert"] is False
                ws_b1 = ws.receive_json()
                assert ws_b1["event"] == "break_update"

                # 2 of 9 seats on break = 22.22% (> 15%) -> break_alert must be True
                b2 = client.post("/api/break", json={"seat_id": "Seat-04"})
                assert b2.status_code == 200
                b2_data = b2.json()
                assert b2_data["seat"]["on_break"] is True
                assert b2_data["floor"]["seats_on_break"] == 2
                assert b2_data["floor"]["break_percentage"] > 15.0
                assert b2_data["floor"]["break_alert"] is True
                assert b2_data["floor"]["break_alert_message"] is not None
                ws.receive_json()

                # Toggle Seat-01 back from break -> 1 of 9 = 11.11% -> alert clears
                b1_back = client.post("/api/break", json={"seat_id": "Seat-01"})
                assert b1_back.status_code == 200
                assert b1_back.json()["seat"]["on_break"] is False
                assert b1_back.json()["floor"]["break_alert"] is False
                ws.receive_json()

            # 8. GET /api/floor check-in messages for GREEN, YELLOW, RED
            floor_resp = client.get("/api/floor")
            assert floor_resp.status_code == 200
            floor_data = floor_resp.json()
            seats_by_id = {s["seat_id"]: s for s in floor_data["seats"]}
            assert seats_by_id["Seat-01"]["check_in_message"] is None
            assert isinstance(seats_by_id["Seat-02"]["check_in_message"], str)
            assert len(seats_by_id["Seat-02"]["check_in_message"]) > 10
            assert isinstance(seats_by_id["Seat-03"]["check_in_message"], str)
            assert len(seats_by_id["Seat-03"]["check_in_message"]) > 10
            print("[PASS] Camera status, break toggling, >15% alert, check-in messages & WebSocket verified.")

            # 8b. Demo simulator status + POST /api/demo/reset
            demo_resp = client.post(
                "/api/status",
                json={
                    "secret_id": "d" * 64,
                    "seat_id": "Demo-Seat-01",
                    "status": "YELLOW",
                    "reason": "Idle > 5s",
                    "person_detected": True,
                    "idle_seconds": 12.5,
                    "away_seconds": 0.0,
                    "ram_buffer_count": 0,
                    "keypoints_count": 13,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
            assert demo_resp.status_code == 200
            reset_resp = client.post("/api/demo/reset")
            assert reset_resp.status_code == 200
            reset_data = reset_resp.json()
            assert reset_data["ok"] is True
            assert "Demo-Seat-01" in reset_data["removed_seats"]
            assert all(
                not s["seat_id"].startswith("Demo-")
                for s in reset_data["floor"]["seats"]
            )
            print("[PASS] Demo simulator & /api/demo/reset verified.")

            # 9. Test direct cleanup_expired_logs() helper
            db.log_activity(
                seat_id="Seat-Old-2",
                daily_agent_hash="hash-old-2",
                status="YELLOW",
                activity_label="Idle",
                recorded_at=datetime.now(timezone.utc) - timedelta(days=30, seconds=5),
            )
            deleted = db.cleanup_expired_logs()
            assert deleted == 1, f"Expected 1 deleted row, got {deleted}"
            print("[PASS] Periodic 30-day retention cleanup helper verified.")

    print("\nALL SELF-TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    run_all_tests()
