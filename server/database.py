"""Portable database layer for BusinessSaver (SQLite default, PostgreSQL-ready).

Uses relative paths via pathlib so the entire project stays portable on a USB
drive with zero database installation required. Switching to PostgreSQL later
requires only setting ``database_url`` in config.json or the
``BUSINESSSAVER_DATABASE_URL`` environment variable.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

SERVER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SERVER_DIR.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
DEFAULT_SQLITE_PATH = SERVER_DIR / "businessesaver.db"
DEFAULT_DATABASE_URL = "sqlite:///server/businessesaver.db"
RETENTION_DAYS = 30
VALID_STATUSES = ("GREEN", "YELLOW", "RED")


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def parse_utc_datetime(value: Optional[str | datetime]) -> datetime:
    """Parse an ISO-8601 timestamp (or return current UTC time if None)."""
    if value is None:
        return utc_now()
    if isinstance(value, datetime):
        dt = value
    else:
        normalized = str(value).strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        dt = datetime.fromisoformat(normalized)

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def resolve_database_url(config_path: Optional[Path] = None) -> str:
    """Resolve database_url from env var, config.json, or default SQLite path."""
    env_url = os.getenv("BUSINESSSAVER_DATABASE_URL", "").strip()
    if env_url:
        return env_url

    cfg_path = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    if cfg_path.exists():
        try:
            with cfg_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                configured = str(data.get("database_url", "")).strip()
                if configured:
                    return configured
        except (OSError, json.JSONDecodeError):
            pass

    return DEFAULT_DATABASE_URL


def resolve_sqlite_path(database_url: str) -> Path:
    """Convert a sqlite:/// URL into a resolved Path relative to PROJECT_ROOT."""
    if database_url == ":memory:" or database_url == "sqlite:///:memory:":
        return Path(":memory:")

    if database_url.startswith("sqlite:///"):
        raw_path = database_url[len("sqlite:///"):]
    elif database_url.startswith("sqlite://"):
        raw_path = database_url[len("sqlite://"):]
    else:
        raw_path = database_url

    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


class DatabaseManager:
    """Database manager supporting zero-setup SQLite and one-config PostgreSQL."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = database_url or resolve_database_url()
        lower_url = self.database_url.lower()
        self.is_postgres = lower_url.startswith(("postgresql://", "postgres://"))
        self.placeholder = "%s" if self.is_postgres else "?"
        self.sqlite_path: Optional[Path] = (
            None if self.is_postgres else resolve_sqlite_path(self.database_url)
        )
        if self.sqlite_path is not None and str(self.sqlite_path) != ":memory:":
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connection(self) -> Iterator[Any]:
        """Yield a transactional database connection."""
        if self.is_postgres:
            try:
                import psycopg  # type: ignore
                from psycopg.rows import dict_row  # type: ignore

                conn = psycopg.connect(self.database_url, row_factory=dict_row)
            except ImportError:
                try:
                    import psycopg2  # type: ignore
                    from psycopg2.extras import RealDictCursor  # type: ignore

                    conn = psycopg2.connect(
                        self.database_url, cursor_factory=RealDictCursor
                    )
                except ImportError as exc:
                    raise RuntimeError(
                        "PostgreSQL database_url configured, but neither 'psycopg' "
                        "nor 'psycopg2' is installed."
                    ) from exc
        else:
            assert self.sqlite_path is not None
            conn = sqlite3.connect(
                str(self.sqlite_path),
                detect_types=sqlite3.PARSE_DECLTYPES,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")

        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create required tables and indexes if they do not exist."""
        id_col = (
            "SERIAL PRIMARY KEY"
            if self.is_postgres
            else "INTEGER PRIMARY KEY AUTOINCREMENT"
        )
        bool_default = "FALSE" if self.is_postgres else "0"
        bool_type = "BOOLEAN" if self.is_postgres else "INTEGER"

        users_sql = f"""
        CREATE TABLE IF NOT EXISTS users (
            id {id_col},
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'manager',
            created_at TEXT NOT NULL
        );
        """

        logs_sql = f"""
        CREATE TABLE IF NOT EXISTS activity_logs (
            id {id_col},
            seat_id TEXT NOT NULL,
            daily_agent_hash TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('GREEN', 'YELLOW', 'RED')),
            activity_label TEXT NOT NULL,
            on_break {bool_type} NOT NULL DEFAULT {bool_default},
            recorded_at TEXT NOT NULL,
            expires_at TEXT NOT NULL
        );
        """

        idx_seat = (
            "CREATE INDEX IF NOT EXISTS idx_activity_logs_seat_id "
            "ON activity_logs (seat_id);"
        )
        idx_expires = (
            "CREATE INDEX IF NOT EXISTS idx_activity_logs_expires_at "
            "ON activity_logs (expires_at);"
        )
        idx_recorded = (
            "CREATE INDEX IF NOT EXISTS idx_activity_logs_recorded_at "
            "ON activity_logs (recorded_at);"
        )

        with self.connection() as conn:
            cur = conn.cursor()
            cur.execute(users_sql)
            cur.execute(logs_sql)
            cur.execute(idx_seat)
            cur.execute(idx_expires)
            cur.execute(idx_recorded)

    # ------------------------------------------------------------------
    # Users CRUD
    # ------------------------------------------------------------------
    def create_user(
        self,
        full_name: str,
        email: str,
        password_hash: str,
        role: str = "manager",
    ) -> dict[str, Any]:
        """Insert a new user and return the persisted user record."""
        normalized_email = email.strip().lower()
        created_at = utc_now().isoformat()
        ph = self.placeholder

        with self.connection() as conn:
            cur = conn.cursor()
            if self.is_postgres:
                cur.execute(
                    f"""
                    INSERT INTO users (full_name, email, password_hash, role, created_at)
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
                    RETURNING id, full_name, email, password_hash, role, created_at;
                    """,
                    (full_name.strip(), normalized_email, password_hash, role, created_at),
                )
                row = dict(cur.fetchone())
            else:
                cur.execute(
                    f"""
                    INSERT INTO users (full_name, email, password_hash, role, created_at)
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph});
                    """,
                    (full_name.strip(), normalized_email, password_hash, role, created_at),
                )
                user_id = cur.lastrowid
                cur.execute(
                    f"""
                    SELECT id, full_name, email, password_hash, role, created_at
                    FROM users WHERE id = {ph};
                    """,
                    (user_id,),
                )
                row = dict(cur.fetchone())

        return row

    def get_user_by_email(self, email: str) -> Optional[dict[str, Any]]:
        """Fetch a user record by case-insensitive email."""
        normalized_email = email.strip().lower()
        ph = self.placeholder
        with self.connection() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                SELECT id, full_name, email, password_hash, role, created_at
                FROM users
                WHERE email = {ph};
                """,
                (normalized_email,),
            )
            row = cur.fetchone()
            return dict(row) if row is not None else None

    # ------------------------------------------------------------------
    # Activity logs & 30-day retention
    # ------------------------------------------------------------------
    def log_activity(
        self,
        seat_id: str,
        daily_agent_hash: str,
        status: str,
        activity_label: str,
        on_break: bool = False,
        recorded_at: Optional[str | datetime] = None,
    ) -> dict[str, Any]:
        """Store an activity log entry with automatic 30-day expiry."""
        normalized_status = status.strip().upper()
        if normalized_status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Must be one of {VALID_STATUSES}."
            )

        recorded_dt = parse_utc_datetime(recorded_at)
        expires_dt = recorded_dt + timedelta(days=RETENTION_DAYS)
        recorded_iso = recorded_dt.isoformat()
        expires_iso = expires_dt.isoformat()
        break_value: Any = bool(on_break) if self.is_postgres else (1 if on_break else 0)
        ph = self.placeholder

        with self.connection() as conn:
            cur = conn.cursor()
            if self.is_postgres:
                cur.execute(
                    f"""
                    INSERT INTO activity_logs (
                        seat_id, daily_agent_hash, status, activity_label,
                        on_break, recorded_at, expires_at
                    )
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                    RETURNING id, seat_id, daily_agent_hash, status, activity_label,
                              on_break, recorded_at, expires_at;
                    """,
                    (
                        seat_id.strip(),
                        daily_agent_hash.strip(),
                        normalized_status,
                        activity_label.strip(),
                        break_value,
                        recorded_iso,
                        expires_iso,
                    ),
                )
                row = dict(cur.fetchone())
            else:
                cur.execute(
                    f"""
                    INSERT INTO activity_logs (
                        seat_id, daily_agent_hash, status, activity_label,
                        on_break, recorded_at, expires_at
                    )
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph});
                    """,
                    (
                        seat_id.strip(),
                        daily_agent_hash.strip(),
                        normalized_status,
                        activity_label.strip(),
                        break_value,
                        recorded_iso,
                        expires_iso,
                    ),
                )
                log_id = cur.lastrowid
                cur.execute(
                    f"""
                    SELECT id, seat_id, daily_agent_hash, status, activity_label,
                           on_break, recorded_at, expires_at
                    FROM activity_logs WHERE id = {ph};
                    """,
                    (log_id,),
                )
                row = dict(cur.fetchone())

        row["on_break"] = bool(row["on_break"])
        return row

    def get_latest_seat_logs(self) -> list[dict[str, Any]]:
        """Return the latest non-expired activity log row for each seat_id."""
        now_iso = utc_now().isoformat()
        ph = self.placeholder
        with self.connection() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                SELECT a.id, a.seat_id, a.daily_agent_hash, a.status,
                       a.activity_label, a.on_break, a.recorded_at, a.expires_at
                FROM activity_logs a
                INNER JOIN (
                    SELECT seat_id, MAX(id) AS max_id
                    FROM activity_logs
                    WHERE expires_at > {ph}
                    GROUP BY seat_id
                ) latest ON a.id = latest.max_id
                ORDER BY a.seat_id ASC;
                """,
                (now_iso,),
            )
            rows = [dict(r) for r in cur.fetchall()]

        for row in rows:
            row["on_break"] = bool(row["on_break"])
        return rows

    def count_activity_logs(self) -> int:
        """Return total number of rows in activity_logs."""
        with self.connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) AS cnt FROM activity_logs;")
            row = cur.fetchone()
            if row is None:
                return 0
            return int(row["cnt"] if isinstance(row, dict) or hasattr(row, "keys") else row[0])

    def cleanup_expired_logs(
        self, reference_time: Optional[datetime] = None
    ) -> int:
        """Delete activity_logs rows older than 30 days or past expires_at."""
        now_dt = (
            reference_time.astimezone(timezone.utc)
            if reference_time is not None
            else utc_now()
        )
        now_iso = now_dt.isoformat()
        cutoff_iso = (now_dt - timedelta(days=RETENTION_DAYS)).isoformat()
        ph = self.placeholder

        with self.connection() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                DELETE FROM activity_logs
                WHERE expires_at <= {ph} OR recorded_at <= {ph};
                """,
                (now_iso, cutoff_iso),
            )
            return int(cur.rowcount or 0)

    def delete_logs_by_seat_prefix(self, prefix: str) -> int:
        """Delete activity logs whose seat_id starts with the given prefix."""
        ph = self.placeholder
        pattern = f"{prefix}%"
        with self.connection() as conn:
            cur = conn.cursor()
            cur.execute(
                f"DELETE FROM activity_logs WHERE seat_id LIKE {ph};",
                (pattern,),
            )
            return int(cur.rowcount or 0)
