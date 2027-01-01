"""Portable camera and video source loader for BusinessSaver."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Load configuration from config.json using portable relative paths."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}. "
            "Ensure config.json exists in the BusinessSaver root folder."
        )

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("config.json must contain a JSON object at the top level.")

    return data


def _resolve_config_path(
    config_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve config.json path using portable relative pathlib paths."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def parse_monitor_roi(
    raw_roi: Any,
) -> Optional[Tuple[float, float, float, float]]:
    """Validate and normalize a [x1, y1, x2, y2] monitor ROI in 0.0-1.0 range."""
    if raw_roi is None:
        return None
    if not isinstance(raw_roi, (list, tuple)) or len(raw_roi) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in raw_roi)
    except (TypeError, ValueError):
        return None

    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))

    if (x2 - x1) < 0.01 or (y2 - y1) < 0.01:
        return None

    return (
        round(x1, 4),
        round(y1, 4),
        round(x2, 4),
        round(y2, 4),
    )


def save_monitor_roi(
    monitor_roi: Optional[Tuple[float, float, float, float]],
    config_path: Optional[Union[str, Path]] = None,
) -> Optional[Tuple[float, float, float, float]]:
    """Persist normalized monitor_roi (or null) cleanly into config.json."""
    path = _resolve_config_path(config_path)
    config = load_config(path)
    parsed = parse_monitor_roi(monitor_roi) if monitor_roi is not None else None
    config["monitor_roi"] = list(parsed) if parsed is not None else None

    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    return parsed


def resolve_camera_source(raw_source: Any) -> Tuple[Union[int, str], bool]:
    """Normalize config camera_source into an OpenCV source and file-loop flag.

    Returns:
        (opencv_source, is_video_file)
    """
    source_str = str(raw_source).strip()
    if not source_str:
        raise ValueError("camera_source in config.json cannot be empty.")

    # Numeric index for local/USB webcams ("0", "1", etc.)
    if source_str.isdigit():
        return int(source_str), False

    # Network streams (phone IP camera, RTSP CCTV, etc.)
    lower = source_str.lower()
    if lower.startswith(("http://", "https://", "rtsp://", "rtsps://")):
        return source_str, False

    # Local video file (e.g., .mp4) resolved cleanly via pathlib
    video_path = Path(source_str)
    if not video_path.is_absolute():
        candidate = PROJECT_ROOT / video_path
        if candidate.exists():
            video_path = candidate

    return str(video_path), True


class CameraSource:
    """Unified camera / stream / looping video reader for BusinessSaver."""

    def __init__(
        self,
        source: Optional[Union[int, str]] = None,
        config_path: Optional[Union[str, Path]] = None,
        read_timeout: float = 5.0,
    ) -> None:
        if source is None:
            config = load_config(config_path)
            raw_source = config.get("camera_source", "0")
        else:
            raw_source = source

        self.raw_source = str(raw_source)
        self.cv_source, self.is_video_file = resolve_camera_source(raw_source)
        self.read_timeout = max(0.1, float(read_timeout))
        self.cap: Optional[cv2.VideoCapture] = None

        # Background latest-frame grabber state (used only for live streams/webcams)
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._grab_thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ok: bool = False
        self._stream_ended: bool = False
        self._frame_seq: int = 0
        self._last_read_seq: int = 0

    def open(self) -> bool:
        """Open the configured camera, stream, or video file."""
        if self.is_video_file and not Path(str(self.cv_source)).exists():
            self._print_friendly_error(
                f"Video file not found: {self.cv_source}"
            )
            return False

        self.cap = self._create_capture()
        if self.cap is None or not self.cap.isOpened():
            self._print_friendly_error(
                f"Could not connect to camera_source '{self.raw_source}'."
            )
            self.release()
            return False

        if not self.is_video_file:
            # Minimize internal OpenCV capture buffer and grab continuously in background
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._start_grabber()

        return True

    def _start_grabber(self) -> None:
        """Start background thread that keeps only the newest frame for live sources."""
        self._stop_event.clear()
        with self._cond:
            self._latest_frame = None
            self._latest_ok = False
            self._stream_ended = False
            self._frame_seq = 0
            self._last_read_seq = 0

        self._grab_thread = threading.Thread(
            target=self._grab_loop,
            name="BusinessSaverFrameGrabber",
            daemon=True,
        )
        self._grab_thread.start()

    def _grab_loop(self) -> None:
        """Continuously drain live capture buffer and keep only the single latest frame."""
        cap = self.cap
        consecutive_failures = 0
        try:
            while not self._stop_event.is_set() and cap is not None:
                ok, frame = cap.read()
                if self._stop_event.is_set():
                    break
                if ok and frame is not None:
                    consecutive_failures = 0
                    with self._cond:
                        self._latest_frame = frame
                        self._latest_ok = True
                        self._frame_seq += 1
                        self._cond.notify_all()
                else:
                    consecutive_failures += 1
                    if consecutive_failures >= 60:
                        with self._cond:
                            self._latest_ok = False
                            self._latest_frame = None
                            self._stream_ended = True
                            self._cond.notify_all()
                        break
                    self._stop_event.wait(0.01)
        finally:
            with self._cond:
                self._stream_ended = True
                self._cond.notify_all()
            if cap is not None:
                cap.release()

    def _create_capture(self) -> cv2.VideoCapture:
        """Create cv2.VideoCapture, using Windows DirectShow fallback for webcams."""
        if isinstance(self.cv_source, int) and os.name == "nt":
            cap = cv2.VideoCapture(self.cv_source, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()
        cap = cv2.VideoCapture(self.cv_source)
        if cap.isOpened() and not self.is_video_file:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the latest live frame (dropping stale ones) or next video frame."""
        if not self.is_video_file and self._grab_thread is not None:
            with self._cond:
                if (
                    self._frame_seq == self._last_read_seq
                    and not self._stream_ended
                    and not self._stop_event.is_set()
                ):
                    self._cond.wait(timeout=self.read_timeout)

                if self._stop_event.is_set():
                    return False, None

                if (
                    self._frame_seq > self._last_read_seq
                    and self._latest_ok
                    and self._latest_frame is not None
                ):
                    self._last_read_seq = self._frame_seq
                    frame = self._latest_frame
                    # Release reference immediately so at most one unconsumed frame sits in RAM
                    self._latest_frame = None
                    return True, frame

                return False, None

        if self.cap is None or not self.cap.isOpened():
            return False, None

        ok, frame = self.cap.read()
        if ok and frame is not None:
            return True, frame

        # Loop .mp4 / video files automatically when reaching the end
        if self.is_video_file:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if ok and frame is not None:
                return True, frame

            # Fallback: reopen the video file cleanly if seek failed
            self.cap.release()
            self.cap = self._create_capture()
            if self.cap.isOpened():
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    return True, frame

        return False, None

    def release(self) -> None:
        """Stop grabber thread if running and release the OpenCV capture resource."""
        self._stop_event.set()
        with self._cond:
            self._latest_frame = None
            self._cond.notify_all()

        if self._grab_thread is not None:
            self._grab_thread.join(timeout=1.5)
            # _grab_loop releases self.cap in its finally block once it exits
            self._grab_thread = None
            self.cap = None
            return

        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _print_friendly_error(self, detail: str) -> None:
        print("\n[CameraSource] No camera connected or source unavailable.")
        print(f"[CameraSource] Detail: {detail}")
        print("[CameraSource] How to fix:")
        print("  1. Check that your webcam is plugged in and not used by another app.")
        print("  2. Or update 'camera_source' in config.json to '1', a phone 'http://...' URL,")
        print("     an 'rtsp://...' CCTV URL, or a local '.mp4' file path (see HOW_TO_USE.txt).")

    def __enter__(self) -> "CameraSource":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()
