"""Activity classifier using MediaPipe 13 upper-body keypoints + YOLO context.

Outputs:
- GREEN ("Seated-Active"): Person sitting upright and facing the monitor
  (even if hands stay still on keyboard or reading the screen).
- YELLOW (3s demo / 15s prod): Distracted posture or object detected:
  "Leaning / Head Down", "Looking Away / Turned", or "Using Mobile Phone".
- RED: No person detected for 3 consecutive seconds ("Away from Desk"), or
  continuously in any distracted YELLOW state for 10s (demo) / 480s (prod).

Structured around BaseActivityClassifier so a Phase 2 LSTM sequence model can
be plugged in without modifying detector.py, camera_source.py, or privacy.py.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Deque, Mapping, Optional, Sequence, Tuple

import numpy as np

from .lstm_model import DEFAULT_LSTM_CONFIDENCE_THRESHOLD, LSTMPosturePredictor

# 13 upper-body MediaPipe Pose landmark indices:
# 0: Nose (0), 1-2: Ears (7, 8), 3-4: Shoulders (11, 12), 5-6: Elbows (13, 14),
# 7-8: Wrists (15, 16), 9-10: Index fingers (19, 20), 11-12: Hips (23, 24).
UPPER_BODY_KEYPOINT_INDICES: Tuple[int, ...] = (
    0,
    7,
    8,
    11,
    12,
    13,
    14,
    15,
    16,
    19,
    20,
    23,
    24,
)
NUM_UPPER_BODY_KEYPOINTS = len(UPPER_BODY_KEYPOINT_INDICES)

# Facial landmarks extracted from full 33-landmark MediaPipe output for head geometry:
# 2: L_eye, 5: R_eye, 9: Mouth_L, 10: Mouth_R
_EXTRA_FACE_LANDMARK_INDICES: Tuple[int, ...] = (2, 5, 9, 10)
_FACING_MONITOR_YAW_MARGIN = 0.015
_HEAD_PITCH_DOWN_THRESHOLD = 0.065
_HEAD_PITCH_STEEP_THRESHOLD = 0.050


@dataclass(frozen=True)
class _HeadGeometry:
    """Head-orientation and shoulder-clearance geometry derived from landmarks."""

    face_x: Optional[float]
    face_y: Optional[float]
    face_vis: float
    nose_vis: float
    l_eye_x: Optional[float]
    l_eye_vis: float
    r_eye_x: Optional[float]
    r_eye_vis: float
    has_eye_info: bool
    ear_x: Optional[float]
    ear_y: Optional[float]
    ear_vis: float
    l_ear_x: float
    l_ear_vis: float
    r_ear_x: float
    r_ear_vis: float
    yaw_vec: Optional[float]
    pitch_down: Optional[float]
    l_sh_x: float
    l_sh_y: float
    l_sh_vis: float
    r_sh_x: float
    r_sh_y: float
    r_sh_vis: float
    sh_mid_x: Optional[float]
    sh_mid_y: Optional[float]
    sh_horiz: Optional[float]
    sh_width: Optional[float]
    sh_clearance: Optional[float]


class ActivityState(str, Enum):
    """Traffic-light activity status values."""

    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"


@dataclass(frozen=True)
class ActivityResult:
    """Structured prediction returned by an activity classifier."""

    state: ActivityState
    reason: str
    idle_seconds: float
    away_seconds: float
    keypoints: Optional[np.ndarray] = None
    position: str = "Seated-Active"
    debug_hint: str = "Facing monitor"
    ai_source: str = "Rules"
    ai_confidence: Optional[float] = None


@dataclass
class _ContinuousConditionTimer:
    """Tracks how long a condition remains active with tiny flicker tolerance."""

    grace_seconds: float = 0.35
    active_since: Optional[float] = None
    last_seen_at: Optional[float] = None

    def update(self, active: bool, now: float) -> float:
        if active:
            if self.active_since is None:
                self.active_since = now
            self.last_seen_at = now
            return max(0.0, now - self.active_since)

        if self.active_since is not None and self.last_seen_at is not None:
            if (now - self.last_seen_at) <= self.grace_seconds:
                return max(0.0, now - self.active_since)

        self.reset()
        return 0.0

    def reset(self) -> None:
        self.active_since = None
        self.last_seen_at = None


def extract_pose_keypoints(
    landmarks: Any,
    indices: Sequence[int] = UPPER_BODY_KEYPOINT_INDICES,
) -> Optional[np.ndarray]:
    """Convert MediaPipe pose landmarks into a (13, 3) float32 array (x, y, vis)."""
    if landmarks is None:
        return None

    # Already converted numpy array / sequence of coordinates
    if isinstance(landmarks, np.ndarray):
        if landmarks.shape == (len(indices), 3):
            return landmarks.astype(np.float32, copy=False)
        if landmarks.ndim == 2 and landmarks.shape[0] > max(indices) and landmarks.shape[1] >= 2:
            arr = np.zeros((len(indices), 3), dtype=np.float32)
            for out_idx, lm_idx in enumerate(indices):
                arr[out_idx, :2] = landmarks[lm_idx, :2]
                arr[out_idx, 2] = landmarks[lm_idx, 2] if landmarks.shape[1] > 2 else 1.0
            return arr
        return None

    if len(landmarks) <= max(indices):
        return None

    coords = np.zeros((len(indices), 3), dtype=np.float32)
    for out_idx, lm_idx in enumerate(indices):
        lm = landmarks[lm_idx]
        vis = getattr(lm, "visibility", None)
        if vis is None:
            vis = getattr(lm, "presence", 1.0)
        coords[out_idx, 0] = float(lm.x)
        coords[out_idx, 1] = float(lm.y)
        coords[out_idx, 2] = float(vis if vis is not None else 1.0)

    return coords


extract_upper_body_keypoints = extract_pose_keypoints


class BaseActivityClassifier(ABC):
    """Abstract base class so Phase 2 LSTM classifiers drop in seamlessly."""

    @abstractmethod
    def update(
        self,
        person_detected: bool,
        landmarks: Any = None,
        timestamp: Optional[float] = None,
    ) -> ActivityResult:
        """Process one frame's detection/landmarks and return an ActivityResult."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal timers and temporal sequence buffers."""


class ActivityClassifier(BaseActivityClassifier):
    """Phase 1 facing-monitor vs distracted-posture classifier with Phase 2 LSTM hook."""

    REASON_SEATED_ACTIVE = "Seated-Active"
    REASON_HEAD_DOWN = "Leaning / Head Down"
    REASON_LOOKING_AWAY = "Looking Away / Turned"
    REASON_USING_PHONE = "Using Mobile Phone"
    REASON_BRIEFLY_AWAY = "Briefly away"
    REASON_AWAY = "Away from Desk"

    def __init__(
        self,
        demo_mode: bool = True,
        movement_threshold: float = 0.018,
        min_visibility: float = 0.4,
        smoothing_window: int = 5,
        jitter_deadzone: float = 0.004,
        sequence_length: int = 30,
        lstm_predictor: Optional[Any] = None,
        use_lstm: bool = False,
        lstm_confidence_threshold: float = DEFAULT_LSTM_CONFIDENCE_THRESHOLD,
        head_down_persistence_frames: int = 6,
        posture_smoothing_window: int = 7,
    ) -> None:
        self.demo_mode = bool(demo_mode)
        self.yellow_seconds = 3.0 if self.demo_mode else 15.0
        self.red_seconds = 10.0 if self.demo_mode else 480.0
        self.behavior_yellow_seconds = 3.0 if self.demo_mode else 15.0
        self.away_red_seconds = 3.0

        self.movement_threshold = float(movement_threshold)
        self.min_visibility = float(min_visibility)
        self.smoothing_window = max(1, int(smoothing_window))
        self.jitter_deadzone = max(0.0, float(jitter_deadzone))
        self.sequence_length = max(1, int(sequence_length))
        self.lstm_confidence_threshold = float(lstm_confidence_threshold)
        self.head_down_persistence_frames = max(1, int(head_down_persistence_frames))
        self.posture_smoothing_window = max(1, int(posture_smoothing_window))

        if lstm_predictor is None and use_lstm:
            self.lstm_predictor: Optional[Any] = LSTMPosturePredictor()
        else:
            self.lstm_predictor = lstm_predictor

        self._sequence_buffer: Deque[np.ndarray] = deque(maxlen=self.sequence_length)
        self._keypoint_history: Deque[np.ndarray] = deque(maxlen=self.smoothing_window)
        self._extra_face_history: Deque[Optional[np.ndarray]] = deque(
            maxlen=self.smoothing_window
        )
        self._posture_history: Deque[
            Tuple[str, str, Optional[float], str]
        ] = deque(maxlen=self.posture_smoothing_window)
        self._last_smoothed_posture: Optional[str] = None
        self._head_down_streak: int = 0
        self._smoothed_keypoints: Optional[np.ndarray] = None
        self._prev_keypoints: Optional[np.ndarray] = None
        self._baseline_shoulder_width: Optional[float] = None
        self._away_since: Optional[float] = None

        self._phone_timer = _ContinuousConditionTimer()
        self._head_down_timer = _ContinuousConditionTimer()
        self._looking_away_timer = _ContinuousConditionTimer()
        self._distracted_timer = _ContinuousConditionTimer()

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ActivityClassifier":
        """Construct classifier directly from parsed config.json dictionary."""
        return cls(
            demo_mode=bool(config.get("demo_mode", True)),
            use_lstm=bool(config.get("use_lstm", True)),
            lstm_confidence_threshold=float(
                config.get(
                    "lstm_confidence_threshold",
                    DEFAULT_LSTM_CONFIDENCE_THRESHOLD,
                )
            ),
        )

    def reset(self) -> None:
        """Clear timers and sequence history."""
        self._sequence_buffer.clear()
        self._keypoint_history.clear()
        self._extra_face_history.clear()
        self._posture_history.clear()
        self._last_smoothed_posture = None
        self._head_down_streak = 0
        self._smoothed_keypoints = None
        self._prev_keypoints = None
        self._baseline_shoulder_width = None
        self._away_since = None
        self._phone_timer.reset()
        self._head_down_timer.reset()
        self._looking_away_timer.reset()
        self._distracted_timer.reset()
        if self.lstm_predictor is not None and hasattr(self.lstm_predictor, "reset"):
            self.lstm_predictor.reset()

    def get_sequence_tensor(self) -> np.ndarray:
        """Return buffered (T, 13, 3) keypoint sequence ready for an LSTM model."""
        if not self._sequence_buffer:
            return np.zeros((0, NUM_UPPER_BODY_KEYPOINTS, 3), dtype=np.float32)
        return np.stack(list(self._sequence_buffer), axis=0)

    def _smooth_keypoints(self, raw: np.ndarray) -> np.ndarray:
        """Apply 5-frame moving average smoothing to damp webcam and Wi-Fi jitter."""
        raw_copy = raw.astype(np.float32, copy=True)
        self._keypoint_history.append(raw_copy)

        smoothed = raw_copy.copy()
        history = list(self._keypoint_history)

        for idx in range(raw_copy.shape[0]):
            valid_xy = [
                frame_kps[idx, :2]
                for frame_kps in history
                if float(frame_kps[idx, 2]) >= self.min_visibility
            ]
            if valid_xy:
                smoothed[idx, :2] = np.mean(valid_xy, axis=0, dtype=np.float32)
            smoothed[idx, 2] = float(raw_copy[idx, 2])

        self._smoothed_keypoints = smoothed
        return smoothed

    def _extract_raw_extra_face(self, landmarks: Any) -> Optional[np.ndarray]:
        """Extract (4, 3) array for MediaPipe 33-landmark indices (2, 5, 9, 10) when available."""
        if landmarks is None:
            return None
        if isinstance(landmarks, np.ndarray):
            if landmarks.ndim != 2 or landmarks.shape[0] < 33:
                return None
            arr = np.zeros((len(_EXTRA_FACE_LANDMARK_INDICES), 3), dtype=np.float32)
            for out_idx, lm_idx in enumerate(_EXTRA_FACE_LANDMARK_INDICES):
                arr[out_idx, :2] = landmarks[lm_idx, :2]
                arr[out_idx, 2] = (
                    float(landmarks[lm_idx, 2]) if landmarks.shape[1] > 2 else 1.0
                )
            return arr

        try:
            if len(landmarks) < 33:
                return None
        except TypeError:
            return None

        coords = np.zeros((len(_EXTRA_FACE_LANDMARK_INDICES), 3), dtype=np.float32)
        for out_idx, lm_idx in enumerate(_EXTRA_FACE_LANDMARK_INDICES):
            lm = landmarks[lm_idx]
            vis = getattr(lm, "visibility", None)
            if vis is None:
                vis = getattr(lm, "presence", 1.0)
            coords[out_idx, 0] = float(lm.x)
            coords[out_idx, 1] = float(lm.y)
            coords[out_idx, 2] = float(vis if vis is not None else 1.0)
        return coords

    def _smooth_extra_face(
        self, raw_extra: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        """Smooth (2, 5, 9, 10) facial landmarks over the same moving-average window."""
        if raw_extra is None:
            self._extra_face_history.append(None)
            return None

        raw_copy = raw_extra.astype(np.float32, copy=True)
        self._extra_face_history.append(raw_copy)
        smoothed = raw_copy.copy()
        history = [item for item in self._extra_face_history if item is not None]
        for idx in range(raw_copy.shape[0]):
            valid_xy = [
                frame_pts[idx, :2]
                for frame_pts in history
                if float(frame_pts[idx, 2]) >= 0.35
            ]
            if valid_xy:
                smoothed[idx, :2] = np.mean(valid_xy, axis=0, dtype=np.float32)
            smoothed[idx, 2] = float(raw_copy[idx, 2])
        return smoothed

    def _build_head_geometry(
        self,
        keypoints: np.ndarray,
        extra_face: Optional[np.ndarray] = None,
    ) -> _HeadGeometry:
        """Compute visibility-weighted face_front, ref_ear, yaw_vec, pitch_down, and shoulder clearance."""
        nose = keypoints[0]
        l_ear = keypoints[1]
        r_ear = keypoints[2]
        l_sh = keypoints[3]
        r_sh = keypoints[4]

        nose_x, nose_y, nose_vis = float(nose[0]), float(nose[1]), float(nose[2])
        l_ear_x, l_ear_y, l_ear_vis = float(l_ear[0]), float(l_ear[1]), float(l_ear[2])
        r_ear_x, r_ear_y, r_ear_vis = float(r_ear[0]), float(r_ear[1]), float(r_ear[2])
        l_sh_x, l_sh_y, l_sh_vis = float(l_sh[0]), float(l_sh[1]), float(l_sh[2])
        r_sh_x, r_sh_y, r_sh_vis = float(r_sh[0]), float(r_sh[1]), float(r_sh[2])

        l_eye_x: Optional[float] = None
        r_eye_x: Optional[float] = None
        l_eye_vis = 0.0
        r_eye_vis = 0.0
        has_eye_info = False

        face_pts: list[Tuple[float, float, float]] = []
        if nose_vis >= 0.35:
            face_pts.append((nose_x, nose_y, nose_vis))

        if extra_face is not None and extra_face.shape == (4, 3):
            le, re, lm_pt, rm_pt = extra_face
            # Ignore uninitialized placeholder pairs (e.g. identical (0.5, 0.5) defaults)
            eyes_distinct = float(np.hypot(le[0] - re[0], le[1] - re[1])) > 1e-4
            if eyes_distinct:
                has_eye_info = True
                l_eye_x, l_eye_vis = float(le[0]), float(le[2])
                r_eye_x, r_eye_vis = float(re[0]), float(re[2])
                for ex, ey, ev in (
                    (float(le[0]), float(le[1]), float(le[2])),
                    (float(re[0]), float(re[1]), float(re[2])),
                ):
                    if ev >= 0.35:
                        if nose_vis >= 0.35 and (
                            ey > nose_y + 0.06
                            or float(np.hypot(ex - nose_x, ey - nose_y)) > 0.18
                        ):
                            continue
                        face_pts.append((ex, ey, ev))

            mouth_distinct = float(np.hypot(lm_pt[0] - rm_pt[0], lm_pt[1] - rm_pt[1])) > 1e-4
            if mouth_distinct:
                for mx, my, mv in (
                    (float(lm_pt[0]), float(lm_pt[1]), float(lm_pt[2])),
                    (float(rm_pt[0]), float(rm_pt[1]), float(rm_pt[2])),
                ):
                    if mv >= 0.35:
                        if nose_vis >= 0.35 and (
                            my < nose_y - 0.04
                            or float(np.hypot(mx - nose_x, my - nose_y)) > 0.16
                        ):
                            continue
                        face_pts.append((mx, my, mv))

        face_x: Optional[float] = None
        face_y: Optional[float] = None
        face_vis = 0.0
        if face_pts:
            total_w = sum(w for _, _, w in face_pts)
            if total_w > 0.0:
                face_x = sum(x * w for x, _, w in face_pts) / total_w
                face_y = sum(y * w for _, y, w in face_pts) / total_w
                face_vis = max(w for _, _, w in face_pts)

        # Pick the higher-visibility ear as ref_ear so occluded far ear never corrupts yaw/pitch
        ear_x: Optional[float] = None
        ear_y: Optional[float] = None
        ear_vis = 0.0
        if max(l_ear_vis, r_ear_vis) >= 0.35:
            if l_ear_vis >= r_ear_vis:
                ear_x, ear_y, ear_vis = l_ear_x, l_ear_y, l_ear_vis
            else:
                ear_x, ear_y, ear_vis = r_ear_x, r_ear_y, r_ear_vis

        yaw_vec = (
            (face_x - ear_x)
            if (face_x is not None and ear_x is not None)
            else None
        )
        pitch_down = (
            (face_y - ear_y)
            if (face_y is not None and ear_y is not None)
            else None
        )

        vis = self.min_visibility
        sh_mid_x: Optional[float] = None
        sh_mid_y: Optional[float] = None
        sh_horiz: Optional[float] = None
        sh_width: Optional[float] = None
        sh_clearance: Optional[float] = None
        if l_sh_vis >= vis and r_sh_vis >= vis:
            sh_mid_x = 0.5 * (l_sh_x + r_sh_x)
            sh_mid_y = 0.5 * (l_sh_y + r_sh_y)
            sh_horiz = abs(r_sh_x - l_sh_x)
            sh_width = float(np.hypot(r_sh_x - l_sh_x, r_sh_y - l_sh_y))
            if face_y is not None:
                sh_clearance = sh_mid_y - face_y
        elif l_sh_vis >= vis or r_sh_vis >= vis:
            sh_mid_x = l_sh_x if l_sh_vis >= vis else r_sh_x
            sh_mid_y = l_sh_y if l_sh_vis >= vis else r_sh_y
            if face_y is not None:
                sh_clearance = sh_mid_y - face_y

        return _HeadGeometry(
            face_x=face_x,
            face_y=face_y,
            face_vis=face_vis,
            nose_vis=nose_vis,
            l_eye_x=l_eye_x,
            l_eye_vis=l_eye_vis,
            r_eye_x=r_eye_x,
            r_eye_vis=r_eye_vis,
            has_eye_info=has_eye_info,
            ear_x=ear_x,
            ear_y=ear_y,
            ear_vis=ear_vis,
            l_ear_x=l_ear_x,
            l_ear_vis=l_ear_vis,
            r_ear_x=r_ear_x,
            r_ear_vis=r_ear_vis,
            yaw_vec=yaw_vec,
            pitch_down=pitch_down,
            l_sh_x=l_sh_x,
            l_sh_y=l_sh_y,
            l_sh_vis=l_sh_vis,
            r_sh_x=r_sh_x,
            r_sh_y=r_sh_y,
            r_sh_vis=r_sh_vis,
            sh_mid_x=sh_mid_x,
            sh_mid_y=sh_mid_y,
            sh_horiz=sh_horiz,
            sh_width=sh_width,
            sh_clearance=sh_clearance,
        )

    def _check_head_down_geom(self, geom: _HeadGeometry) -> Tuple[bool, str]:
        """Vertical Y-axis Head-Down check using face_front, ref_ear pitch_down, and shoulder line."""
        # 1. Hidden-face rule: nose + both eyes (or both ears on 13-kp) < 0.35 while >=1 shoulder >= 0.50
        shoulder_clear = (geom.l_sh_vis >= 0.50) or (geom.r_sh_vis >= 0.50)
        if shoulder_clear and geom.nose_vis < 0.35:
            if geom.has_eye_info:
                if geom.l_eye_vis < 0.35 and geom.r_eye_vis < 0.35:
                    return True, "Face landmarks hidden (<0.35)"
            elif geom.l_ear_vis < 0.35 and geom.r_ear_vis < 0.35:
                return True, "Face landmarks hidden (<0.35)"

        if geom.face_y is None:
            return False, ""

        # 2. Dropped-head rule: face_y drops close to or below the shoulder midpoint line
        vis = self.min_visibility
        if geom.l_sh_vis >= vis and geom.r_sh_vis >= vis:
            assert geom.sh_width is not None and geom.sh_clearance is not None
            drop_thresh = max(0.015, min(0.045, 0.18 * geom.sh_width))
            if geom.sh_clearance < drop_thresh:
                return (
                    True,
                    f"Head dropped (gap={geom.sh_clearance:.3f}<{drop_thresh:.3f})",
                )
        elif geom.l_sh_vis >= vis or geom.r_sh_vis >= vis:
            assert geom.sh_mid_y is not None
            if geom.face_y >= geom.sh_mid_y - 0.015:
                return True, "Head dropped to shoulder line"

        # 3. Downward pitch rule: pitch_down = face_y - ear_y clearly pitched downward
        if geom.pitch_down is not None:
            if geom.pitch_down >= _HEAD_PITCH_DOWN_THRESHOLD:
                return True, f"Head pitched down (pitch={geom.pitch_down:.3f})"
            if (
                geom.pitch_down >= _HEAD_PITCH_STEEP_THRESHOLD
                and geom.yaw_vec is not None
                and geom.pitch_down > 0.85 * abs(geom.yaw_vec)
            ):
                return True, f"Head tilted down (pitch={geom.pitch_down:.3f})"

        return False, ""

    def _is_symmetric_camera_turn(
        self, geom: _HeadGeometry, monitor_dx: float
    ) -> bool:
        """Detect when user in a side-monitor setup turns straight toward the side camera."""
        if abs(monitor_dx) < 0.18 or geom.face_x is None:
            return False

        if geom.l_ear_vis >= 0.50 and geom.r_ear_vis >= 0.50:
            min_ex = min(geom.l_ear_x, geom.r_ear_x)
            max_ex = max(geom.l_ear_x, geom.r_ear_x)
            ear_span = max_ex - min_ex
            if ear_span >= 0.03 and min_ex < geom.face_x < max_ex:
                d_l = abs(geom.face_x - geom.l_ear_x)
                d_r = abs(geom.face_x - geom.r_ear_x)
                asym = min(d_l, d_r) / max(d_l, d_r, 1e-5)
                if asym >= 0.35:
                    return True

        if (
            geom.has_eye_info
            and geom.l_eye_x is not None
            and geom.r_eye_x is not None
            and geom.l_eye_vis >= 0.50
            and geom.r_eye_vis >= 0.50
        ):
            eye_span = abs(geom.r_eye_x - geom.l_eye_x)
            eye_mid_x = 0.5 * (geom.l_eye_x + geom.r_eye_x)
            if eye_span >= 0.025 and abs(geom.face_x - eye_mid_x) <= 0.25 * eye_span:
                return True

        return False

    def _is_head_upright_facing_monitor(
        self,
        geom: _HeadGeometry,
        head_down_geom: bool,
        monitor_detected: bool,
        monitor_dx: float,
    ) -> Tuple[bool, str]:
        """Return True when head is clearly upright and oriented toward the detected monitor."""
        if (
            not monitor_detected
            or head_down_geom
            or geom.face_x is None
            or geom.face_y is None
        ):
            return False, ""

        if geom.pitch_down is not None and geom.pitch_down >= _HEAD_PITCH_STEEP_THRESHOLD:
            return False, ""

        vis = self.min_visibility
        if abs(monitor_dx) >= 0.12:
            if self._is_symmetric_camera_turn(geom, monitor_dx):
                return False, ""
            monitor_dir = 1.0 if monitor_dx > 0.0 else -1.0
            if geom.yaw_vec is None or (geom.yaw_vec * monitor_dir) < _FACING_MONITOR_YAW_MARGIN:
                return False, ""
            if (
                geom.sh_mid_x is not None
                and geom.sh_horiz is not None
                and geom.sh_horiz >= 0.06
                and ((geom.face_x - geom.sh_mid_x) * monitor_dir) / geom.sh_horiz <= -0.25
            ):
                return False, ""
            if geom.sh_width is not None and geom.sh_width < 0.04:
                return False, ""
            return True, "Head upright & facing monitor"

        # Monitor roughly centered with camera: require upright front-facing shoulders & centered face
        if not (geom.l_sh_vis >= vis and geom.r_sh_vis >= vis):
            return False, ""
        assert geom.sh_horiz is not None and geom.sh_width is not None and geom.sh_mid_x is not None
        if geom.sh_width < 0.09:
            return False, ""
        if (
            self._baseline_shoulder_width is not None
            and self._baseline_shoulder_width >= 0.14
            and geom.sh_width < 0.62 * self._baseline_shoulder_width
        ):
            return False, ""
        if geom.sh_horiz >= 0.06:
            if abs(geom.face_x - geom.sh_mid_x) / geom.sh_horiz >= 0.25:
                return False, ""
        l_ear_vis = geom.l_ear_vis >= vis
        r_ear_vis = geom.r_ear_vis >= vis
        if l_ear_vis != r_ear_vis:
            return False, ""
        if l_ear_vis and r_ear_vis:
            min_ex = min(geom.l_ear_x, geom.r_ear_x)
            max_ex = max(geom.l_ear_x, geom.r_ear_x)
            if geom.face_x < min_ex or geom.face_x > max_ex:
                return False, ""
        return True, "Head upright & facing monitor"

    def _check_head_down(
        self,
        keypoints: np.ndarray,
        eye_mid_y: Optional[float] = None,
        eye_visibilities: Optional[Tuple[float, float]] = None,
        extra_face: Optional[np.ndarray] = None,
    ) -> Tuple[bool, str]:
        """Strict geometric Head-Down check using vertical head pitch, drop, and hidden-face rules."""
        del eye_mid_y
        if extra_face is None and eye_visibilities is not None:
            # Preserve direct callers that pass eye_visibilities without extra_face
            extra_face = np.array(
                [
                    [0.0, 0.0, float(eye_visibilities[0])],
                    [1.0, 0.0, float(eye_visibilities[1])],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )
        geom = self._build_head_geometry(keypoints, extra_face=extra_face)
        return self._check_head_down_geom(geom)

    def _analyze_posture(
        self,
        keypoints: np.ndarray,
        eye_mid_y: Optional[float] = None,
        monitor_detected: bool = False,
        monitor_dx: float = 0.0,
        monitor_dy: float = 0.0,
        eye_visibilities: Optional[Tuple[float, float]] = None,
        extra_face: Optional[np.ndarray] = None,
        geom: Optional[_HeadGeometry] = None,
    ) -> Tuple[bool, bool, str]:
        """Evaluate monitor-facing vs head-down or looking-away posture.

        Hierarchy after Away/Phone:
        1. Upright + facing detected monitor -> Seated-Active (GREEN)
        2. Vertical Y-axis drop/pitch/hidden face -> Leaning / Head Down
        3. Upright horizontal X-axis turn away -> Looking Away / Turned

        Returns:
            (head_down_now, looking_away_now, debug_hint)
        """
        del eye_mid_y, eye_visibilities, monitor_dy
        head_geom = (
            geom
            if geom is not None
            else self._build_head_geometry(keypoints, extra_face=extra_face)
        )
        head_down_geom, head_down_hint = self._check_head_down_geom(head_geom)
        if head_down_geom:
            return True, False, head_down_hint

        vis = self.min_visibility
        l_sh_vis = head_geom.l_sh_vis >= vis
        r_sh_vis = head_geom.r_sh_vis >= vis
        l_ear_vis = head_geom.l_ear_vis >= vis
        r_ear_vis = head_geom.r_ear_vis >= vis
        face_vis = head_geom.face_x is not None

        # Case 1: Both shoulders visible (standard seated view)
        if l_sh_vis and r_sh_vis:
            assert (
                head_geom.sh_mid_x is not None
                and head_geom.sh_mid_y is not None
                and head_geom.sh_horiz is not None
                and head_geom.sh_width is not None
            )
            sh_mid_x = head_geom.sh_mid_x
            sh_mid_y = head_geom.sh_mid_y
            sh_horiz = head_geom.sh_horiz
            sh_width = head_geom.sh_width

            hip_ys = [
                float(keypoints[idx, 1])
                for idx in (11, 12)
                if float(keypoints[idx, 2]) >= vis
            ]
            torso_height = (
                (float(np.mean(hip_ys)) - sh_mid_y) if hip_ys else None
            )

            # --- Monitor-facing mode when monitor is laterally offset ---
            if monitor_detected and abs(monitor_dx) >= 0.12:
                if not face_vis and (l_ear_vis or r_ear_vis):
                    return False, True, "Turned backward away from monitor"
                if self._is_symmetric_camera_turn(head_geom, monitor_dx):
                    return False, True, "Turned toward camera (away from monitor)"

                monitor_dir = 1.0 if monitor_dx > 0.0 else -1.0
                if (
                    head_geom.yaw_vec is not None
                    and (head_geom.yaw_vec * monitor_dir) < -0.04
                ):
                    return False, True, "Head turned away from monitor"
                if (
                    face_vis
                    and head_geom.face_x is not None
                    and sh_horiz >= 0.06
                    and (((head_geom.face_x - sh_mid_x) * monitor_dir) / sh_horiz) <= -0.35
                ):
                    return False, True, "Looking away from monitor"
                if sh_width < 0.04:
                    return False, True, f"Far from desk (sw={sh_width:.2f})"

                return False, False, "Facing detected monitor"

            # --- Front-facing check (aligned monitor or no monitor fallback) ---
            if face_vis and head_geom.face_x is not None:
                fx = head_geom.face_x
                if sh_horiz >= 0.06:
                    offset_ratio = abs(fx - sh_mid_x) / sh_horiz
                    if offset_ratio >= 0.36:
                        return False, True, f"Head turned ({offset_ratio:.2f}>=0.36)"

                if l_ear_vis != r_ear_vis:
                    other_vis = (
                        head_geom.r_ear_vis if l_ear_vis else head_geom.l_ear_vis
                    )
                    offset_ratio = abs(fx - sh_mid_x) / max(sh_horiz, 0.08)
                    if other_vis < 0.25 or offset_ratio >= 0.22:
                        return False, True, "Side-profile (1 ear visible)"
                elif l_ear_vis and r_ear_vis:
                    min_ex = min(head_geom.l_ear_x, head_geom.r_ear_x)
                    max_ex = max(head_geom.l_ear_x, head_geom.r_ear_x)
                    ear_span = max_ex - min_ex
                    if fx < min_ex or fx > max_ex:
                        return False, True, "Side-profile (nose past ear)"
                    if ear_span > 0.02:
                        d_l = abs(fx - head_geom.l_ear_x)
                        d_r = abs(fx - head_geom.r_ear_x)
                        asym = min(d_l, d_r) / max(d_l, d_r, 1e-5)
                        if asym < 0.20:
                            return False, True, f"Side-profile (asym {asym:.2f})"
            elif l_ear_vis != r_ear_vis or (l_ear_vis and r_ear_vis):
                return False, True, "Head turned away"

            if torso_height is not None and torso_height > 0.15:
                if sh_horiz < 0.32 * torso_height:
                    return False, True, "Torso turned sideways"
            if sh_width < 0.09:
                return False, True, f"Far from desk (sw={sh_width:.2f})"

            if (
                self._baseline_shoulder_width is not None
                and self._baseline_shoulder_width >= 0.14
                and sh_width < 0.62 * self._baseline_shoulder_width
            ):
                ratio = sh_width / self._baseline_shoulder_width
                return False, True, f"Leaning far back ({ratio:.2f}x)"

            # Upright & facing forward: update upright baseline shoulder width gently
            if self._baseline_shoulder_width is None:
                self._baseline_shoulder_width = sh_width
            elif sh_width >= self._baseline_shoulder_width:
                self._baseline_shoulder_width = (
                    0.90 * self._baseline_shoulder_width + 0.10 * sh_width
                )
            else:
                self._baseline_shoulder_width = (
                    0.99 * self._baseline_shoulder_width + 0.01 * sh_width
                )

            hint = (
                "Facing detected monitor"
                if monitor_detected
                else "Upright & facing monitor"
            )
            return False, False, hint

        # Case 2: Only one shoulder visible (strong side turn or partial view)
        if l_sh_vis or r_sh_vis:
            if monitor_detected and abs(monitor_dx) >= 0.12:
                if not face_vis or head_geom.face_x is None:
                    return False, True, "Turned backward away from monitor"
                if self._is_symmetric_camera_turn(head_geom, monitor_dx):
                    return False, True, "Turned toward camera (away from monitor)"
                monitor_dir = 1.0 if monitor_dx > 0.0 else -1.0
                assert head_geom.sh_mid_x is not None
                side_ear_ref_x = (
                    head_geom.ear_x
                    if head_geom.ear_x is not None
                    else head_geom.sh_mid_x
                )
                if ((head_geom.face_x - side_ear_ref_x) * monitor_dir) >= -0.04:
                    return False, False, "Facing monitor (side view)"
                return False, True, "Turned away from monitor"
            return False, True, "Turned (1 shoulder visible)"

        # Case 3: Neither shoulder visible while YOLO sees person
        return False, True, "Shoulders not facing desk"

    def _smooth_posture_vote(
        self,
        raw_posture: str,
        raw_source: str,
        raw_confidence: Optional[float],
        raw_hint: str,
    ) -> Tuple[str, str, Optional[float], str]:
        """Apply majority vote over the last posture_smoothing_window frames."""
        entry = (raw_posture, raw_source, raw_confidence, raw_hint)
        self._posture_history.append(entry)

        counts: dict[str, int] = {}
        for label, _, _, _ in self._posture_history:
            counts[label] = counts.get(label, 0) + 1

        max_votes = max(counts.values())
        tied = [label for label, cnt in counts.items() if cnt == max_votes]
        if len(tied) == 1:
            chosen_label = tied[0]
        elif self._last_smoothed_posture in tied:
            chosen_label = self._last_smoothed_posture
        elif self.REASON_SEATED_ACTIVE in tied:
            chosen_label = self.REASON_SEATED_ACTIVE
        else:
            chosen_label = raw_posture

        self._last_smoothed_posture = chosen_label
        for label, src, conf, hint in reversed(self._posture_history):
            if label == chosen_label:
                return label, src, conf, hint
        return entry

    def _is_head_down(self, keypoints: np.ndarray) -> bool:
        """Check whether head landmarks indicate leaning/head down."""
        head_down, _, _ = self._analyze_posture(keypoints)
        return head_down

    def _is_looking_away(self, keypoints: np.ndarray) -> bool:
        """Check whether user turned away or leaned far back from monitor."""
        _, looking_away, _ = self._analyze_posture(keypoints)
        return looking_away

    def update(
        self,
        person_detected: bool,
        landmarks: Any = None,
        timestamp: Optional[float] = None,
        phone_detected: bool = False,
        monitor_detected: bool = False,
        monitor_dx: float = 0.0,
        monitor_dy: float = 0.0,
    ) -> ActivityResult:
        """Classify current frame as GREEN, YELLOW, or RED."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        raw_keypoints = extract_upper_body_keypoints(landmarks)

        if not person_detected:
            self._sequence_buffer.clear()
            self._keypoint_history.clear()
            self._extra_face_history.clear()
            self._posture_history.clear()
            self._last_smoothed_posture = None
            self._head_down_streak = 0
            self._smoothed_keypoints = None
            self._prev_keypoints = None
            self._phone_timer.reset()
            self._head_down_timer.reset()
            self._looking_away_timer.reset()
            self._distracted_timer.reset()
            if self.lstm_predictor is not None and hasattr(self.lstm_predictor, "reset"):
                self.lstm_predictor.reset()

            if self._away_since is None:
                self._away_since = now
            away_seconds = max(0.0, now - self._away_since)

            if away_seconds >= self.away_red_seconds:
                self._baseline_shoulder_width = None
                return ActivityResult(
                    state=ActivityState.RED,
                    reason=self.REASON_AWAY,
                    idle_seconds=0.0,
                    away_seconds=away_seconds,
                    keypoints=None,
                    position=self.REASON_AWAY,
                    debug_hint=f"No person >= {self.away_red_seconds:.0f}s",
                    ai_source="Rules",
                    ai_confidence=None,
                )
            if away_seconds >= 1.0:
                return ActivityResult(
                    state=ActivityState.YELLOW,
                    reason=self.REASON_BRIEFLY_AWAY,
                    idle_seconds=0.0,
                    away_seconds=away_seconds,
                    keypoints=None,
                    position=self.REASON_AWAY,
                    debug_hint=f"No person ({away_seconds:.1f}/{self.away_red_seconds:.0f}s)",
                    ai_source="Rules",
                    ai_confidence=None,
                )
            return ActivityResult(
                state=ActivityState.GREEN,
                reason=self.REASON_SEATED_ACTIVE,
                idle_seconds=0.0,
                away_seconds=away_seconds,
                keypoints=None,
                position=self.REASON_SEATED_ACTIVE,
                debug_hint=f"Brief occlusion ({away_seconds:.1f}s)",
                ai_source="Rules",
                ai_confidence=None,
            )

        # Person is present at the workstation
        self._away_since = None
        smoothed_keypoints: Optional[np.ndarray] = None
        head_down_now = False
        looking_away_now = False
        phone_active = bool(phone_detected)
        posture_hint = "Upright & facing monitor"
        ai_source = "Rules"
        ai_confidence: Optional[float] = None
        phone_hint = "Phone detected near person"

        if raw_keypoints is not None:
            smoothed_keypoints = self._smooth_keypoints(raw_keypoints)
            smoothed_extra_face = self._smooth_extra_face(
                self._extract_raw_extra_face(landmarks)
            )
            self._sequence_buffer.append(smoothed_keypoints.copy())

            # Legacy Phase 1 callable LSTM hook (if user injected a callable directly)
            if (
                self.lstm_predictor is not None
                and not hasattr(self.lstm_predictor, "predict")
                and callable(self.lstm_predictor)
                and len(self._sequence_buffer) == self.sequence_length
            ):
                predicted_state = self.lstm_predictor(self.get_sequence_tensor())
                self._prev_keypoints = smoothed_keypoints.copy()
                return ActivityResult(
                    state=predicted_state,
                    reason="LSTM model",
                    idle_seconds=0.0,
                    away_seconds=0.0,
                    keypoints=smoothed_keypoints,
                    position=self.REASON_SEATED_ACTIVE
                    if predicted_state == ActivityState.GREEN
                    else "Seated-Still",
                    debug_hint="Phase 2 LSTM prediction",
                    ai_source="LSTM",
                    ai_confidence=None,
                )

            # Feed Phase 2 PyTorch LSTM rolling buffer when available
            lstm_prediction: Optional[Tuple[str, float]] = None
            if self.lstm_predictor is not None and hasattr(self.lstm_predictor, "predict"):
                lstm_prediction = self.lstm_predictor.predict(
                    monitor_detected=bool(monitor_detected),
                    monitor_dx=float(monitor_dx),
                    monitor_dy=float(monitor_dy),
                    keypoints=raw_keypoints,
                )

            head_geom = self._build_head_geometry(
                smoothed_keypoints, extra_face=smoothed_extra_face
            )
            hd_rule, la_rule, rule_hint = self._analyze_posture(
                smoothed_keypoints,
                monitor_detected=bool(monitor_detected),
                monitor_dx=float(monitor_dx),
                monitor_dy=float(monitor_dy),
                geom=head_geom,
            )
            head_down_geom = hd_rule
            head_down_hint = rule_hint if hd_rule else ""
            head_upright_facing_monitor, facing_hint = (
                self._is_head_upright_facing_monitor(
                    head_geom,
                    head_down_geom=head_down_geom,
                    monitor_detected=bool(monitor_detected),
                    monitor_dx=float(monitor_dx),
                )
            )

            if head_down_geom:
                self._head_down_streak += 1
            else:
                self._head_down_streak = 0

            lstm_confident = (
                lstm_prediction is not None
                and float(lstm_prediction[1]) >= self.lstm_confidence_threshold
            )

            if not phone_active:
                if (
                    lstm_confident
                    and head_down_geom
                    and self._head_down_streak >= self.head_down_persistence_frames
                ):
                    # Sustained geometric Head-Down overrides active LSTM
                    self._posture_history.append(
                        (self.REASON_HEAD_DOWN, "HeadDown", None, head_down_hint)
                    )
                    self._last_smoothed_posture = self.REASON_HEAD_DOWN
                    head_down_now = True
                    looking_away_now = False
                    posture_hint = head_down_hint
                    ai_source = "HeadDown"
                    ai_confidence = None
                elif lstm_confident:
                    assert lstm_prediction is not None
                    pred_label, pred_conf = lstm_prediction
                    if pred_label == self.REASON_USING_PHONE:
                        phone_active = True
                        head_down_now = False
                        looking_away_now = False
                        phone_hint = f"LSTM: {pred_label} ({pred_conf * 100:.0f}%)"
                        ai_source = "LSTM"
                        ai_confidence = float(pred_conf)
                    elif head_upright_facing_monitor:
                        # Rule 1 + 4a: Upright head facing monitor locks GREEN over noisy LSTM
                        raw_src = (
                            "LSTM"
                            if pred_label == self.REASON_SEATED_ACTIVE
                            else "Rules"
                        )
                        raw_conf = (
                            float(pred_conf)
                            if pred_label == self.REASON_SEATED_ACTIVE
                            else None
                        )
                        raw_hint = (
                            f"LSTM: {pred_label} ({pred_conf * 100:.0f}%)"
                            if pred_label == self.REASON_SEATED_ACTIVE
                            else f"{facing_hint} (overrode {pred_label})"
                        )
                        smoothed_posture, ai_source, ai_confidence, posture_hint = (
                            self._smooth_posture_vote(
                                self.REASON_SEATED_ACTIVE,
                                raw_src,
                                raw_conf,
                                raw_hint,
                            )
                        )
                        head_down_now = smoothed_posture == self.REASON_HEAD_DOWN
                        looking_away_now = smoothed_posture == self.REASON_LOOKING_AWAY
                    else:
                        # Rule 4b/4c: Arbitrate LSTM distraction labels against head geometry
                        if (
                            pred_label == self.REASON_LOOKING_AWAY
                            and head_down_geom
                        ):
                            raw_posture = self.REASON_HEAD_DOWN
                            raw_src = "HeadDown"
                            raw_conf = None
                            raw_hint = f"{head_down_hint} (disambiguated)"
                        elif (
                            pred_label == self.REASON_HEAD_DOWN
                            and not head_down_geom
                            and la_rule
                        ):
                            raw_posture = self.REASON_LOOKING_AWAY
                            raw_src = "Rules"
                            raw_conf = None
                            raw_hint = f"{rule_hint} (disambiguated)"
                        else:
                            raw_posture = (
                                pred_label
                                if pred_label
                                in (
                                    self.REASON_SEATED_ACTIVE,
                                    self.REASON_LOOKING_AWAY,
                                    self.REASON_HEAD_DOWN,
                                )
                                else self.REASON_SEATED_ACTIVE
                            )
                            raw_src = "LSTM"
                            raw_conf = float(pred_conf)
                            raw_hint = f"LSTM: {pred_label} ({pred_conf * 100:.0f}%)"

                        smoothed_posture, ai_source, ai_confidence, posture_hint = (
                            self._smooth_posture_vote(
                                raw_posture, raw_src, raw_conf, raw_hint
                            )
                        )
                        head_down_now = smoothed_posture == self.REASON_HEAD_DOWN
                        looking_away_now = smoothed_posture == self.REASON_LOOKING_AWAY
                else:
                    if head_down_geom:
                        raw_posture = self.REASON_HEAD_DOWN
                        raw_hint = head_down_hint
                    elif head_upright_facing_monitor:
                        raw_posture = self.REASON_SEATED_ACTIVE
                        raw_hint = facing_hint
                    elif la_rule:
                        raw_posture = self.REASON_LOOKING_AWAY
                        raw_hint = rule_hint
                    else:
                        raw_posture = self.REASON_SEATED_ACTIVE
                        raw_hint = rule_hint
                    smoothed_posture, ai_source, ai_confidence, posture_hint = (
                        self._smooth_posture_vote(
                            raw_posture, "Rules", None, raw_hint
                        )
                    )
                    head_down_now = smoothed_posture == self.REASON_HEAD_DOWN
                    looking_away_now = smoothed_posture == self.REASON_LOOKING_AWAY
            else:
                self._head_down_streak = 0
            self._prev_keypoints = smoothed_keypoints.copy()
        else:
            # Person detected by YOLO while upper-face/pose landmarks disappeared
            head_down_now = True
            posture_hint = "Face/pose landmarks missing"

        phone_seconds = self._phone_timer.update(phone_active, now)
        head_down_seconds = self._head_down_timer.update(head_down_now, now)
        looking_away_seconds = self._looking_away_timer.update(looking_away_now, now)

        any_distracted = phone_active or head_down_now or looking_away_now
        distracted_seconds = self._distracted_timer.update(any_distracted, now)

        # Resolve highest-priority active distraction label and hint
        candidates = (
            (self.REASON_USING_PHONE, phone_active, phone_seconds, phone_hint),
            (self.REASON_HEAD_DOWN, head_down_now, head_down_seconds, posture_hint),
            (self.REASON_LOOKING_AWAY, looking_away_now, looking_away_seconds, posture_hint),
        )

        chosen_label: Optional[str] = None
        chosen_hint: str = posture_hint
        for label, _, cond_secs, hint in candidates:
            if cond_secs >= self.behavior_yellow_seconds:
                chosen_label = label
                chosen_hint = hint
                break

        if chosen_label is None:
            for label, is_active, cond_secs, hint in candidates:
                if is_active or cond_secs > 0.0:
                    chosen_label = label
                    chosen_hint = hint
                    break

        if distracted_seconds >= self.red_seconds and chosen_label is not None:
            state = ActivityState.RED
            reason = chosen_label
            position = (
                self.REASON_HEAD_DOWN
                if chosen_label == self.REASON_HEAD_DOWN
                else "Seated-Still"
            )
            debug_hint = f"{chosen_hint} (>= {self.red_seconds:.0f}s)"
        elif distracted_seconds >= self.behavior_yellow_seconds and chosen_label is not None:
            state = ActivityState.YELLOW
            reason = chosen_label
            position = (
                self.REASON_HEAD_DOWN
                if chosen_label == self.REASON_HEAD_DOWN
                else "Seated-Still"
            )
            debug_hint = f"{chosen_hint} ({distracted_seconds:.1f}/{self.red_seconds:.0f}s)"
        else:
            state = ActivityState.GREEN
            reason = self.REASON_SEATED_ACTIVE
            position = self.REASON_SEATED_ACTIVE
            if any_distracted and chosen_label is not None:
                debug_hint = (
                    f"{chosen_hint} ({distracted_seconds:.1f}/{self.behavior_yellow_seconds:.0f}s)"
                )
            else:
                debug_hint = posture_hint

        return ActivityResult(
            state=state,
            reason=reason,
            idle_seconds=distracted_seconds,
            away_seconds=0.0,
            keypoints=smoothed_keypoints,
            position=position,
            debug_hint=debug_hint,
            ai_source=ai_source,
            ai_confidence=ai_confidence,
        )
