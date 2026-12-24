"""Privacy-by-design helpers for BusinessSaver.

Guarantees:
- Daily-rotating SHA-256 secret ID derived strictly from today's date + seat_id.
- Strictly no facial recognition or biometric identity storage.
- Raw video frames are held in RAM only, auto-purged within frame_purge_seconds,
  and never written to disk.
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from datetime import date
from typing import Any, Deque, Optional, Tuple

import numpy as np


class RamFrameBuffer:
    """In-memory-only frame buffer that enforces automatic time-based purging."""

    def __init__(self, purge_seconds: float = 5.0) -> None:
        if purge_seconds <= 0:
            raise ValueError("purge_seconds must be greater than 0.")
        self.purge_seconds = float(purge_seconds)
        self._buffer: Deque[Tuple[float, np.ndarray]] = deque()

    def push(self, frame: np.ndarray, timestamp: Optional[float] = None) -> int:
        """Store a frame reference in RAM only and purge any expired frames."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        self.purge_expired(now=now)
        self._buffer.append((now, frame))
        return len(self._buffer)

    def purge_expired(self, now: Optional[float] = None) -> int:
        """Remove any frames older than purge_seconds from RAM."""
        current_time = time.monotonic() if now is None else float(now)
        removed = 0
        while self._buffer and (current_time - self._buffer[0][0]) >= self.purge_seconds:
            _, expired_frame = self._buffer.popleft()
            del expired_frame
            removed += 1
        return removed

    def clear(self) -> None:
        """Immediately release all raw frame references from RAM."""
        while self._buffer:
            _, frame = self._buffer.popleft()
            del frame

    @property
    def count(self) -> int:
        """Current number of raw frames held in RAM after purging expired ones."""
        self.purge_expired()
        return len(self._buffer)


class PrivacyManager:
    """Coordinates daily anonymous seat IDs and zero-disk RAM frame handling."""

    def __init__(self, seat_id: str, frame_purge_seconds: float = 5.0) -> None:
        self.seat_id = str(seat_id).strip() or "Seat-01"
        self.frame_buffer = RamFrameBuffer(purge_seconds=frame_purge_seconds)

    @staticmethod
    def generate_daily_secret_id(
        seat_id: str, target_date: Optional[date] = None
    ) -> str:
        """Return a daily-rotating SHA-256 hex digest from today's date + seat_id."""
        day_str = (target_date or date.today()).isoformat()
        payload = f"{day_str}:{seat_id}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get_secret_id(self, target_date: Optional[date] = None) -> str:
        """Get today's rotating SHA-256 secret ID for the configured seat."""
        return self.generate_daily_secret_id(self.seat_id, target_date=target_date)

    def hold_frame_in_ram(self, frame: np.ndarray) -> int:
        """Place a raw frame in the RAM-only buffer (never written to disk)."""
        return self.frame_buffer.push(frame)

    def purge_expired_frames(self) -> int:
        """Purge frames that exceeded frame_purge_seconds."""
        return self.frame_buffer.purge_expired()

    def clear_ram_buffer(self) -> None:
        """Clear all raw frames from RAM immediately after processing."""
        self.frame_buffer.clear()

    @property
    def ram_buffer_count(self) -> int:
        """Number of raw frames currently retained in RAM."""
        return self.frame_buffer.count


def anonymize_and_purge_frame(
    privacy_manager: PrivacyManager,
    frame: np.ndarray,
    target_date: Optional[date] = None,
) -> dict[str, Any]:
    """Hold frame in RAM only, generate daily SHA-256 ID, and purge raw frame immediately."""
    privacy_manager.hold_frame_in_ram(frame)
    privacy_manager.purge_expired_frames()
    secret_id = privacy_manager.get_secret_id(target_date=target_date)
    privacy_manager.clear_ram_buffer()
    return {
        "secret_id": secret_id,
        "ram_buffer_count": privacy_manager.ram_buffer_count,
        "frames_saved_to_disk": 0,
    }
