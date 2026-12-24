"""FastAPI Backend Server for BusinessSaver (Phase 1, Part 2).

Provides:
- Manager authentication (/auth/register, /auth/login, /auth/me) with JWT & bcrypt
- Live camera status ingestion (POST /api/status) matching camera/detector.py
- Seat break toggling (POST /api/break)
- Real-time floor state & >15% break alert calculation (GET /api/floor & WS /ws/floor)
- Automatic 30-day activity log retention cleanup on startup and periodically
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence

import jwt
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from passlib.context import CryptContext
from pydantic import BaseModel, Field, field_validator, model_validator

from server.database import DatabaseManager, parse_utc_datetime, utc_now

SERVER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SERVER_DIR.parent
SCREEN_DIR = PROJECT_ROOT / "screen"
DEFAULT_JWT_SECRET_PATH = SERVER_DIR / ".jwt_secret"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = 60 * 12  # 12 hours
BREAK_CAUTION_THRESHOLD_PERCENT = 10.0
BREAK_ALERT_THRESHOLD_PERCENT = 15.0
RETENTION_CLEANUP_INTERVAL_SECONDS = 3600  # 1 hour

VALID_HUMAN_POSITIONS = (
    "Seated-Active",
    "Leaning / Head Down",
    "Seated-Still",
    "Away from Desk",
    "Authorized Break",
)

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer_scheme = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------------------
# Configuration & security helpers
# ---------------------------------------------------------------------------
def load_jwt_secret() -> str:
    """Resolve JWT signing secret portably without hardcoding secrets."""
    env_secret = os.getenv("BUSINESSSAVER_JWT_SECRET", "").strip()
    if env_secret:
        return env_secret

    if DEFAULT_CONFIG_PATH.exists():
        try:
            data = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg_secret = str(data.get("jwt_secret", "")).strip()
                if cfg_secret:
                    return cfg_secret
        except (OSError, json.JSONDecodeError):
            pass

    if DEFAULT_JWT_SECRET_PATH.exists():
        stored = DEFAULT_JWT_SECRET_PATH.read_text(encoding="utf-8").strip()
        if stored:
            return stored

    generated = secrets.token_urlsafe(48)
    DEFAULT_JWT_SECRET_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_JWT_SECRET_PATH.write_text(generated, encoding="utf-8")
    return generated


def validate_password_strength(password: str) -> str:
    """Validate 8-20 char password with upper, lower, digit, and special char."""
    if not (8 <= len(password) <= 20):
        raise ValueError("Password must be between 8 and 20 characters long.")
    if not any(ch.isupper() for ch in password):
        raise ValueError("Password must contain at least one uppercase letter.")
    if not any(ch.islower() for ch in password):
        raise ValueError("Password must contain at least one lowercase letter.")
    if not any(ch.isdigit() for ch in password):
        raise ValueError("Password must contain at least one number.")
    if not any(not ch.isalnum() and not ch.isspace() for ch in password):
        raise ValueError("Password must contain at least one special character.")
    return password


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return pwd_context.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    return pwd_context.verify(plain_password, password_hash)


class AuthValidationError(ValueError):
    """Authentication validation error carrying an HTTP status code."""

    def __init__(self, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.status_code = status_code


def validate_login_credentials(
    email: Optional[str],
    password: Optional[str],
    db: DatabaseManager,
) -> dict[str, Any]:
    """Validate login fields and verify credentials against the database (SRS US-02)."""
    email_clean = (email or "").strip()
    password_clean = password or ""

    if not email_clean:
        raise AuthValidationError(
            "Email is required", status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
        )
    if not password_clean:
        raise AuthValidationError(
            "Password is required", status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
        )

    user = db.get_user_by_email(email_clean)
    if user is None or not verify_password(password_clean, user["password_hash"]):
        raise AuthValidationError(
            "Invalid credentials. Please check your email and password.",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    return user


def create_access_token(
    user: dict[str, Any], secret_key: str, expires_minutes: int = JWT_EXPIRE_MINUTES
) -> tuple[str, int]:
    """Create a signed JWT token for an authenticated user."""
    now = utc_now()
    expires_delta = timedelta(minutes=expires_minutes)
    payload = {
        "sub": str(user["id"]),
        "email": user["email"],
        "role": user["role"],
        "full_name": user["full_name"],
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    token = jwt.encode(payload, secret_key, algorithm=JWT_ALGORITHM)
    return token, int(expires_delta.total_seconds())


def serialize_user(user: dict[str, Any]) -> dict[str, Any]:
    """Strip password_hash before returning user details in API responses."""
    return {
        "id": user["id"],
        "full_name": user["full_name"],
        "email": user["email"],
        "role": user["role"],
        "created_at": user["created_at"],
    }


def build_check_in_message(
    seat_id: str, status_value: str, on_break: bool
) -> Optional[str]:
    """Return a polite, supportive check-in message for YELLOW or RED seats."""
    if status_value == "YELLOW":
        if on_break:
            return (
                f"{seat_id} is currently on break and marked YELLOW. "
                "Please give them space to finish their break, and check in kindly if needed."
            )
        return (
            f"Gentle check-in: {seat_id} has been idle for a bit. "
            "Consider sending a friendly message to see if they need support or a quick breather."
        )

    if status_value == "RED":
        if on_break:
            return (
                f"{seat_id} is marked on break and showing extended away/idle time. "
                "Check in warmly once they are expected back to ensure everything is okay."
            )
        return (
            f"Supportive check-in needed: {seat_id} has been away or inactive for an extended period. "
            "Please reach out kindly to verify they are alright or offer assistance."
        )

    return None


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=8, max_length=20)
    role: str = Field(default="manager", min_length=2, max_length=50)

    @field_validator("email")
    @classmethod
    def check_email(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not EMAIL_REGEX.match(normalized):
            raise ValueError("Please provide a valid email address.")
        return normalized

    @field_validator("password")
    @classmethod
    def check_password(cls, value: str) -> str:
        return validate_password_strength(value)


class LoginRequest(BaseModel):
    email: str
    password: str


class CameraStatusPayload(BaseModel):
    """Matches exact JSON fields sent by camera/detector.py (plus optional aliases)."""

    seat_id: str = Field(..., min_length=1, max_length=64)
    secret_id: Optional[str] = None
    daily_agent_hash: Optional[str] = None
    status: Literal["GREEN", "YELLOW", "RED"]
    reason: Optional[str] = None
    activity_label: Optional[str] = None
    position: Optional[str] = None
    person_detected: bool = True
    idle_seconds: float = 0.0
    away_seconds: float = 0.0
    latency_ms: float = 0.0
    ram_buffer_count: int = 0
    keypoints_count: int = 13
    timestamp: Optional[str] = None
    on_break: Optional[bool] = None

    @model_validator(mode="after")
    def ensure_hash_and_label(self) -> "CameraStatusPayload":
        resolved_hash = (self.secret_id or self.daily_agent_hash or "").strip()
        if not resolved_hash:
            raise ValueError("Either 'secret_id' or 'daily_agent_hash' must be provided.")
        self.secret_id = resolved_hash
        self.daily_agent_hash = resolved_hash

        resolved_label = (self.reason or self.activity_label or self.status).strip()
        self.reason = resolved_label
        self.activity_label = resolved_label
        if self.position is not None:
            self.position = self.position.strip()
        self.seat_id = self.seat_id.strip()
        return self


class BreakToggleRequest(BaseModel):
    seat_id: str = Field(..., min_length=1, max_length=64)
    on_break: Optional[bool] = None
    secret_id: Optional[str] = None
    note: Optional[str] = None

    @field_validator("seat_id")
    @classmethod
    def clean_seat_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("seat_id cannot be empty.")
        return cleaned


# ---------------------------------------------------------------------------
# WebSocket & Floor State Manager
# ---------------------------------------------------------------------------
class FloorConnectionManager:
    """Manages active /ws/floor WebSocket clients and live broadcasts."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._connections)

        stale: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)

        if stale:
            async with self._lock:
                for ws in stale:
                    self._connections.discard(ws)

    @property
    def active_count(self) -> int:
        return len(self._connections)


def calculate_utilization_kpi(
    seat_states: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
) -> float:
    """Compute live Agent Utilization Rate % safely returning 0.0 when 0 seats exist (SRS US-11)."""
    seats = (
        list(seat_states.values())
        if isinstance(seat_states, Mapping)
        else list(seat_states)
    )
    total_seats = len(seats)
    if total_seats <= 0:
        return 0.0

    productive_seats = sum(
        1
        for seat in seats
        if str(seat.get("status", "")).upper() == "GREEN"
        and not bool(seat.get("on_break", False))
    )
    return round((productive_seats / total_seats) * 100.0, 1)


def evaluate_break_threshold(
    seats_on_break: int,
    total_seats: int,
) -> dict[str, Any]:
    """Evaluate simultaneous break threshold: <=10% GREEN, 11-15% YELLOW, >15% RED (SRS US-12)."""
    if total_seats <= 0:
        break_percentage = 0.0
    else:
        break_percentage = round((seats_on_break / total_seats) * 100.0, 2)

    if break_percentage > BREAK_ALERT_THRESHOLD_PERCENT:
        break_status = "RED"
        break_alert = True
    elif break_percentage > BREAK_CAUTION_THRESHOLD_PERCENT:
        break_status = "YELLOW"
        break_alert = False
    else:
        break_status = "GREEN"
        break_alert = False

    return {
        "seats_on_break": int(seats_on_break),
        "total_seats": int(total_seats),
        "break_percentage": break_percentage,
        "status": break_status,
        "break_status": break_status,
        "break_alert": break_alert,
        "within_limit": not break_alert,
    }


def resolve_human_position(
    seat: Mapping[str, Any], authorized_break: bool = False
) -> str:
    """Map raw seat telemetry into one of the exact SRS human body position labels."""
    if authorized_break:
        return "Authorized Break"

    explicit_pos = str(seat.get("position") or "").strip()
    if explicit_pos in VALID_HUMAN_POSITIONS and explicit_pos != "Authorized Break":
        return explicit_pos

    label = str(seat.get("activity_label") or "").strip()
    if label in VALID_HUMAN_POSITIONS and label != "Authorized Break":
        return label

    lower = label.lower()
    status_val = str(seat.get("status", "")).upper()
    person_detected = bool(seat.get("person_detected", True))

    if "head" in lower or "leaning" in lower:
        return "Leaning / Head Down"
    if "away" in lower or (status_val == "RED" and not person_detected):
        return "Away from Desk"
    if "idle" in lower or "still" in lower or status_val in ("YELLOW", "RED"):
        return "Seated-Still"
    return "Seated-Active"


def build_floor_snapshot(
    seat_states: dict[str, dict[str, Any]],
    breaks_honored: Optional[int] = None,
) -> dict[str, Any]:
    """Compute full floor payload with utilization KPI, break thresholds, and check-ins."""
    ordered_seats = [seat_states[sid] for sid in sorted(seat_states.keys())]
    total_seats = len(ordered_seats)
    seats_on_break = sum(
        1 for seat in ordered_seats if bool(seat.get("on_break", False))
    )

    break_eval = evaluate_break_threshold(seats_on_break, total_seats)
    break_percentage = break_eval["break_percentage"]
    break_status = break_eval["break_status"]
    break_alert = break_eval["break_alert"]
    utilization_rate = calculate_utilization_kpi(ordered_seats)

    status_counts = {"GREEN": 0, "YELLOW": 0, "RED": 0}
    enriched_seats: list[dict[str, Any]] = []

    for seat in ordered_seats:
        raw_status = seat["status"]
        on_break = bool(seat.get("on_break", False))
        authorized_break = on_break and not break_alert
        display_status = "GREEN" if authorized_break else raw_status
        position = resolve_human_position(seat, authorized_break=authorized_break)

        if display_status in status_counts:
            status_counts[display_status] += 1

        seat_copy = dict(seat)
        seat_copy["raw_status"] = raw_status
        seat_copy["status"] = display_status
        seat_copy["authorized_break"] = authorized_break
        seat_copy["position"] = position
        seat_copy["check_in_message"] = (
            None
            if authorized_break
            else build_check_in_message(seat["seat_id"], display_status, on_break)
        )
        enriched_seats.append(seat_copy)

    honored_count = (
        int(breaks_honored)
        if breaks_honored is not None
        else sum(1 for seat in enriched_seats if seat["authorized_break"])
    )

    break_alert_message = (
        f"Alert: {break_percentage:.1f}% of seats ({seats_on_break}/{total_seats}) "
        f"are simultaneously on break (exceeds {BREAK_ALERT_THRESHOLD_PERCENT:.0f}% threshold)."
        if break_alert
        else None
    )

    return {
        "total_seats": total_seats,
        "utilization_rate": utilization_rate,
        "status_counts": status_counts,
        "seats_on_break": seats_on_break,
        "breaks_honored": honored_count,
        "break_percentage": break_percentage,
        "break_status": break_status,
        "break_threshold_percentage": BREAK_ALERT_THRESHOLD_PERCENT,
        "break_alert": break_alert,
        "break_alert_message": break_alert_message,
        "seats": enriched_seats,
        "updated_at": utc_now().isoformat(),
    }


def create_app(
    database_url: Optional[str] = None,
    jwt_secret: Optional[str] = None,
    cleanup_interval_seconds: int = RETENTION_CLEANUP_INTERVAL_SECONDS,
) -> FastAPI:
    """Create and configure the BusinessSaver FastAPI application."""
    db = DatabaseManager(database_url=database_url)
    secret_key = jwt_secret or load_jwt_secret()
    ws_manager = FloorConnectionManager()
    seat_states: dict[str, dict[str, Any]] = {}
    floor_metrics: dict[str, int] = {"breaks_honored": 0}

    async def periodic_retention_cleanup() -> None:
        while True:
            await asyncio.sleep(cleanup_interval_seconds)
            db.cleanup_expired_logs()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        db.init_db()
        deleted = db.cleanup_expired_logs()
        if deleted > 0:
            print(f"[Retention] Cleaned up {deleted} expired activity log(s) on startup.")

        # Hydrate latest in-memory seat state from non-expired DB logs
        for row in db.get_latest_seat_logs():
            seat_states[row["seat_id"]] = {
                "seat_id": row["seat_id"],
                "daily_agent_hash": row["daily_agent_hash"],
                "status": row["status"],
                "activity_label": row["activity_label"],
                "position": None,
                "on_break": bool(row["on_break"]),
                "person_detected": row["status"] != "RED",
                "idle_seconds": 0.0,
                "away_seconds": 0.0,
                "latency_ms": 0.0,
                "ram_buffer_count": 0,
                "keypoints_count": 13,
                "recorded_at": row["recorded_at"],
            }

        cleanup_task = asyncio.create_task(periodic_retention_cleanup())
        application.state.cleanup_task = cleanup_task
        try:
            yield
        finally:
            cleanup_task.cancel()
            try:
                await cleanup_task
            except asyncio.CancelledError:
                pass

    app = FastAPI(
        title="BusinessSaver Backend Server",
        version="1.0.0",
        description="Phase 1 Part 2 API for floor activity monitoring, breaks, and auth.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.db = db
    app.state.ws_manager = ws_manager
    app.state.seat_states = seat_states
    app.state.floor_metrics = floor_metrics
    app.state.jwt_secret = secret_key

    # ------------------------------------------------------------------
    # Auth dependency
    # ------------------------------------------------------------------
    def get_current_user(
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    ) -> dict[str, Any]:
        if credentials is None or not credentials.credentials:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication token required.",
            )
        try:
            payload = jwt.decode(
                credentials.credentials, secret_key, algorithms=[JWT_ALGORITHM]
            )
        except jwt.ExpiredSignatureError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token has expired.",
            ) from exc
        except jwt.InvalidTokenError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication token.",
            ) from exc

        email = str(payload.get("email", "")).strip().lower()
        user = db.get_user_by_email(email)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account not found.",
            )
        return serialize_user(user)

    # ------------------------------------------------------------------
    # Routes: Health & Auth
    # ------------------------------------------------------------------
    @app.get("/health")
    def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "database_backend": "postgresql" if db.is_postgres else "sqlite",
            "active_seats": len(seat_states),
            "ws_clients": ws_manager.active_count,
        }

    @app.post("/auth/register", status_code=status.HTTP_201_CREATED)
    def register_manager(body: RegisterRequest) -> dict[str, Any]:
        existing = db.get_user_by_email(body.email)
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )

        pw_hash = hash_password(body.password)
        user = db.create_user(
            full_name=body.full_name,
            email=body.email,
            password_hash=pw_hash,
            role=body.role,
        )
        token, expires_in = create_access_token(user, secret_key)
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": expires_in,
            "user": serialize_user(user),
        }

    @app.post("/auth/login")
    async def login_manager(request: Request) -> dict[str, Any]:
        content_type = request.headers.get("content-type", "").lower()
        email_raw: Optional[str] = None
        password_raw: Optional[str] = None

        if "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
            form = await request.form()
            email_val = form.get("email") or form.get("username")
            password_val = form.get("password")
            email_raw = str(email_val) if email_val is not None else None
            password_raw = str(password_val) if password_val is not None else None
        else:
            try:
                raw_json = await request.json()
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Invalid JSON login payload.",
                ) from exc
            if not isinstance(raw_json, dict):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Login payload must be a JSON object.",
                )
            email_val = raw_json.get("email") or raw_json.get("username")
            password_val = raw_json.get("password")
            email_raw = str(email_val) if email_val is not None else None
            password_raw = str(password_val) if password_val is not None else None

        try:
            user = validate_login_credentials(email_raw, password_raw, db)
        except AuthValidationError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail=str(exc),
            ) from exc

        token, expires_in = create_access_token(user, secret_key)
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": expires_in,
            "user": serialize_user(user),
        }

    @app.get("/auth/me")
    def get_profile(current_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        return {"user": current_user}

    # ------------------------------------------------------------------
    # Routes: Camera Status, Breaks, Floor & WebSocket
    # ------------------------------------------------------------------
    async def handle_status_update(payload: CameraStatusPayload) -> dict[str, Any]:
        previous = seat_states.get(payload.seat_id, {})
        current_on_break = (
            payload.on_break
            if payload.on_break is not None
            else bool(previous.get("on_break", False))
        )
        recorded_dt = parse_utc_datetime(payload.timestamp)

        logged = db.log_activity(
            seat_id=payload.seat_id,
            daily_agent_hash=payload.daily_agent_hash or "",
            status=payload.status,
            activity_label=payload.activity_label or payload.status,
            on_break=current_on_break,
            recorded_at=recorded_dt,
        )

        seat_states[payload.seat_id] = {
            "seat_id": payload.seat_id,
            "daily_agent_hash": logged["daily_agent_hash"],
            "status": logged["status"],
            "activity_label": logged["activity_label"],
            "position": payload.position,
            "on_break": logged["on_break"],
            "person_detected": payload.person_detected,
            "idle_seconds": round(float(payload.idle_seconds), 2),
            "away_seconds": round(float(payload.away_seconds), 2),
            "latency_ms": round(float(payload.latency_ms), 2),
            "ram_buffer_count": int(payload.ram_buffer_count),
            "keypoints_count": int(payload.keypoints_count),
            "recorded_at": logged["recorded_at"],
        }

        floor_snapshot = build_floor_snapshot(
            seat_states, breaks_honored=floor_metrics["breaks_honored"]
        )
        await ws_manager.broadcast({"event": "floor_update", **floor_snapshot})

        updated_seat = next(
            s for s in floor_snapshot["seats"] if s["seat_id"] == payload.seat_id
        )
        return {
            "ok": True,
            "log_id": logged["id"],
            "expires_at": logged["expires_at"],
            "seat": updated_seat,
            "floor": floor_snapshot,
        }

    @app.post("/api/status")
    async def post_api_status(payload: CameraStatusPayload) -> dict[str, Any]:
        return await handle_status_update(payload)

    @app.post("/status", include_in_schema=False)
    async def post_legacy_status(payload: CameraStatusPayload) -> dict[str, Any]:
        return await handle_status_update(payload)

    @app.post("/api/break")
    async def toggle_break(body: BreakToggleRequest) -> dict[str, Any]:
        existing = seat_states.get(body.seat_id)
        was_on_break = bool(existing.get("on_break", False)) if existing else False
        if existing is None:
            new_on_break = True if body.on_break is None else bool(body.on_break)
            seat_status = "YELLOW" if new_on_break else "GREEN"
            agent_hash = (body.secret_id or f"manual-{body.seat_id}").strip()
            default_label = "Authorized Break" if new_on_break else "Seated-Active"
        else:
            new_on_break = (
                (not bool(existing["on_break"]))
                if body.on_break is None
                else bool(body.on_break)
            )
            seat_status = existing["status"]
            agent_hash = (body.secret_id or existing["daily_agent_hash"]).strip()
            default_label = (
                "Authorized Break"
                if new_on_break
                else (
                    existing["activity_label"]
                    if existing["activity_label"] not in ("On break", "Authorized Break")
                    else "Seated-Active"
                )
            )

        activity_label = (body.note or default_label).strip()

        logged = db.log_activity(
            seat_id=body.seat_id,
            daily_agent_hash=agent_hash,
            status=seat_status,
            activity_label=activity_label,
            on_break=new_on_break,
        )

        seat_states[body.seat_id] = {
            "seat_id": body.seat_id,
            "daily_agent_hash": logged["daily_agent_hash"],
            "status": logged["status"],
            "activity_label": logged["activity_label"],
            "position": existing.get("position") if existing and not new_on_break else None,
            "on_break": logged["on_break"],
            "person_detected": existing.get("person_detected", not new_on_break)
            if existing
            else (not new_on_break),
            "idle_seconds": existing.get("idle_seconds", 0.0) if existing else 0.0,
            "away_seconds": existing.get("away_seconds", 0.0) if existing else 0.0,
            "latency_ms": existing.get("latency_ms", 0.0) if existing else 0.0,
            "ram_buffer_count": 0,
            "keypoints_count": existing.get("keypoints_count", 13) if existing else 13,
            "recorded_at": logged["recorded_at"],
        }

        if new_on_break and not was_on_break:
            total_now = len(seat_states)
            on_break_now = sum(
                1 for s in seat_states.values() if bool(s.get("on_break", False))
            )
            if evaluate_break_threshold(on_break_now, total_now)["within_limit"]:
                floor_metrics["breaks_honored"] += 1

        floor_snapshot = build_floor_snapshot(
            seat_states, breaks_honored=floor_metrics["breaks_honored"]
        )
        await ws_manager.broadcast({"event": "break_update", **floor_snapshot})

        updated_seat = next(
            s for s in floor_snapshot["seats"] if s["seat_id"] == body.seat_id
        )
        return {
            "ok": True,
            "seat": updated_seat,
            "floor": floor_snapshot,
        }

    @app.get("/api/floor")
    def get_floor_status() -> dict[str, Any]:
        return build_floor_snapshot(
            seat_states, breaks_honored=floor_metrics["breaks_honored"]
        )

    @app.post("/api/demo/reset")
    async def reset_demo_seats() -> dict[str, Any]:
        demo_ids = [sid for sid in list(seat_states.keys()) if sid.startswith("Demo-")]
        for sid in demo_ids:
            seat_states.pop(sid, None)
        db.delete_logs_by_seat_prefix("Demo-")
        if not seat_states:
            floor_metrics["breaks_honored"] = 0

        floor_snapshot = build_floor_snapshot(
            seat_states, breaks_honored=floor_metrics["breaks_honored"]
        )
        await ws_manager.broadcast({"event": "floor_update", **floor_snapshot})
        return {
            "ok": True,
            "removed_seats": demo_ids,
            "floor": floor_snapshot,
        }

    async def handle_floor_websocket(websocket: WebSocket) -> None:
        await ws_manager.connect(websocket)
        try:
            initial_snapshot = build_floor_snapshot(
                seat_states, breaks_honored=floor_metrics["breaks_honored"]
            )
            await websocket.send_json({"event": "initial_state", **initial_snapshot})
            while True:
                # Keep socket open; allow client pings or refresh requests
                text = await websocket.receive_text()
                if text.strip().lower() in ("ping", "refresh"):
                    snapshot = build_floor_snapshot(
                        seat_states, breaks_honored=floor_metrics["breaks_honored"]
                    )
                    await websocket.send_json({"event": "floor_update", **snapshot})
        except WebSocketDisconnect:
            await ws_manager.disconnect(websocket)
        except Exception:
            await ws_manager.disconnect(websocket)

    @app.websocket("/ws/floor")
    async def floor_websocket(websocket: WebSocket) -> None:
        await handle_floor_websocket(websocket)

    @app.websocket("/ws/floor-status")
    async def floor_status_websocket(websocket: WebSocket) -> None:
        await handle_floor_websocket(websocket)

    # ------------------------------------------------------------------
    # Routes: Dashboard Frontend (served directly from screen/)
    # ------------------------------------------------------------------
    def serve_screen_file(filename: str, media_type: str) -> FileResponse:
        file_path = SCREEN_DIR / filename
        if not file_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dashboard asset '{filename}' not found in screen/.",
            )
        return FileResponse(path=file_path, media_type=media_type)

    @app.get("/", include_in_schema=False)
    def serve_dashboard_index() -> FileResponse:
        return serve_screen_file("index.html", "text/html")

    @app.get("/login", include_in_schema=False)
    def serve_login_page() -> FileResponse:
        return serve_screen_file("index.html", "text/html")

    @app.get("/dashboard", include_in_schema=False)
    def serve_dashboard_page() -> FileResponse:
        return serve_screen_file("index.html", "text/html")

    @app.get("/style.css", include_in_schema=False)
    def serve_dashboard_css() -> FileResponse:
        return serve_screen_file("style.css", "text/css")

    @app.get("/app.js", include_in_schema=False)
    def serve_dashboard_js() -> FileResponse:
        return serve_screen_file("app.js", "application/javascript")

    if SCREEN_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(SCREEN_DIR)), name="screen-static")

    return app


app = create_app()
