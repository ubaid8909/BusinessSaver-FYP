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
        lstm_predictor: Optional[Callable[[np.ndarray], ActivityState]] = None,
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
        self.lstm_predictor = lstm_predictor

        self._sequence_buffer: Deque[np.ndarray] = deque(maxlen=self.sequence_length)
        self._keypoint_history: Deque[np.ndarray] = deque(maxlen=self.smoothing_window)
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
        return cls(demo_mode=bool(config.get("demo_mode", True)))

    def reset(self) -> None:
        """Clear timers and sequence history."""
        self._sequence_buffer.clear()
        self._keypoint_history.clear()
        self._smoothed_keypoints = None
        self._prev_keypoints = None
        self._baseline_shoulder_width = None
        self._away_since = None
        self._phone_timer.reset()
        self._head_down_timer.reset()
        self._looking_away_timer.reset()
        self._distracted_timer.reset()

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

    def _extract_eye_mid_y(self, landmarks: Any) -> Optional[float]:
        """Extract normalized eye midpoint y if full 33-landmark MediaPipe output is passed."""
        if landmarks is None or isinstance(landmarks, np.ndarray):
            return None
        try:
            if len(landmarks) <= 5:
                return None
        except TypeError:
            return None

        ys: list[float] = []
        for lm_idx in (2, 5):
            lm = landmarks[lm_idx]
            vis = getattr(lm, "visibility", None)
            if vis is None:
                vis = getattr(lm, "presence", 1.0)
            if float(vis if vis is not None else 1.0) >= self.min_visibility:
                ys.append(float(lm.y))
        return float(np.mean(ys)) if ys else None

    def _analyze_posture(
        self,
        keypoints: np.ndarray,
        eye_mid_y: Optional[float] = None,
        monitor_detected: bool = False,
        monitor_dx: float = 0.0,
        monitor_dy: float = 0.0,
    ) -> Tuple[bool, bool, str]:
        """Evaluate monitor-facing vs head-down or looking-away posture.

        When a monitor (tv/laptop) is detected in the frame, checks whether the
        person's head is turned toward that monitor. When no monitor is visible,
        falls back smoothly to the front-facing check.

        Returns:
            (head_down_now, looking_away_now, debug_hint)
        """
        del monitor_dy  # reserved for future vertical gaze tuning
        vis = self.min_visibility
        nose = keypoints[0]
        l_ear = keypoints[1]
        r_ear = keypoints[2]
        l_sh = keypoints[3]
        r_sh = keypoints[4]

        nose_vis = float(nose[2]) >= vis
        l_ear_vis = float(l_ear[2]) >= vis
        r_ear_vis = float(r_ear[2]) >= vis
        l_sh_vis = float(l_sh[2]) >= vis
        r_sh_vis = float(r_sh[2]) >= vis

        # Case 1: Both shoulders visible (standard seated view)
        if l_sh_vis and r_sh_vis:
            sh_mid_x = 0.5 * (float(l_sh[0]) + float(r_sh[0]))
            sh_mid_y = 0.5 * (float(l_sh[1]) + float(r_sh[1]))
            sh_horiz = abs(float(r_sh[0]) - float(l_sh[0]))
            sh_width = float(np.hypot(r_sh[0] - l_sh[0], r_sh[1] - l_sh[1]))

            hip_ys = [
                float(keypoints[idx, 1])
                for idx in (11, 12)
                if float(keypoints[idx, 2]) >= vis
            ]
            torso_height = (
                (float(np.mean(hip_ys)) - sh_mid_y) if hip_ys else None
            )

            # --- Check Leaning / Head Down ---
            # 1a. Upper-face / nose landmarks vanished downward while shoulders remain
            if not nose_vis and not l_ear_vis and not r_ear_vis:
                if eye_mid_y is not None and sh_width >= 0.08:
                    eye_gap = sh_mid_y - eye_mid_y
                    if eye_gap < 0.40 * sh_width:
                        return True, False, f"Eyes low ({eye_gap / sh_width:.2f}<0.40)"
                return True, False, "Face landmarks dropped"

            # 1b. Vertical gap between nose (or eyes) and shoulder midpoint shrinks sharply
            if nose_vis and sh_width >= 0.08:
                gap = sh_mid_y - float(nose[1])
                if gap < 0.35 * sh_width:
                    return True, False, f"Head gap {gap / sh_width:.2f}<0.35"

            if eye_mid_y is not None and sh_width >= 0.08:
                eye_gap = sh_mid_y - eye_mid_y
                if eye_gap < 0.40 * sh_width:
                    return True, False, f"Head low ({eye_gap / sh_width:.2f}<0.40)"

            # 1c. Downward head pitch: nose drops noticeably below ears
            ear_ys = [
                float(pt[1])
                for pt, ok in ((l_ear, l_ear_vis), (r_ear, r_ear_vis))
                if ok
            ]
            if nose_vis and ear_ys and sh_width >= 0.08:
                ear_mid_y = float(np.mean(ear_ys))
                pitch_drop = float(nose[1]) - ear_mid_y
                if pitch_drop > 0.24 * sh_width:
                    return True, False, f"Head pitch {pitch_drop / sh_width:.2f}>0.24"

            # --- Monitor-facing mode when monitor is laterally offset ---
            if monitor_detected and abs(monitor_dx) >= 0.12:
                if not nose_vis and (l_ear_vis or r_ear_vis):
                    return False, True, "Turned backward away from monitor"

                monitor_dir = 1.0 if monitor_dx > 0.0 else -1.0
                ear_ref_x: Optional[float] = None
                if l_ear_vis and r_ear_vis:
                    ear_ref_x = 0.5 * (float(l_ear[0]) + float(r_ear[0]))
                elif l_ear_vis:
                    ear_ref_x = float(l_ear[0])
                elif r_ear_vis:
                    ear_ref_x = float(r_ear[0])

                yaw_ear = (
                    (float(nose[0]) - ear_ref_x)
                    if (nose_vis and ear_ref_x is not None)
                    else 0.0
                )
                yaw_sh = (float(nose[0]) - sh_mid_x) if nose_vis else 0.0

                if ear_ref_x is not None and (yaw_ear * monitor_dir) < -0.015:
                    return False, True, "Head turned away from monitor"
                if sh_horiz >= 0.06 and ((yaw_sh * monitor_dir) / sh_horiz) <= -0.22:
                    return False, True, "Looking away from monitor"
                if (
                    abs(monitor_dx) >= 0.25
                    and l_ear_vis
                    and r_ear_vis
                    and sh_horiz >= 0.12
                    and (yaw_sh * monitor_dir) <= 0.02
                    and (yaw_ear * monitor_dir) <= 0.005
                ):
                    return False, True, "Not facing side monitor"
                if sh_width < 0.07:
                    return False, True, f"Far from desk (sw={sh_width:.2f})"

                return False, False, "Facing detected monitor"

            # --- Front-facing check (aligned monitor or no monitor fallback) ---
            # 2a. Nose shifted horizontally close to or past either shoulder
            if nose_vis and sh_horiz >= 0.06:
                offset_ratio = abs(float(nose[0]) - sh_mid_x) / sh_horiz
                if offset_ratio >= 0.36:
                    return False, True, f"Head turned ({offset_ratio:.2f}>=0.36)"

            # 2b. Strong side-profile turn: one ear hidden while nose turned off-center,
            #     or nose moved past / nearly onto one ear
            if nose_vis:
                if l_ear_vis != r_ear_vis:
                    other_vis = float(r_ear[2] if l_ear_vis else l_ear[2])
                    offset_ratio = (
                        abs(float(nose[0]) - sh_mid_x) / max(sh_horiz, 0.08)
                    )
                    if other_vis < 0.25 or offset_ratio >= 0.22:
                        return False, True, "Side-profile (1 ear visible)"
                elif l_ear_vis and r_ear_vis:
                    min_ex = min(float(l_ear[0]), float(r_ear[0]))
                    max_ex = max(float(l_ear[0]), float(r_ear[0]))
                    ear_span = max_ex - min_ex
                    if float(nose[0]) < min_ex or float(nose[0]) > max_ex:
                        return False, True, "Side-profile (nose past ear)"
                    if ear_span > 0.02:
                        d_l = abs(float(nose[0]) - float(l_ear[0]))
                        d_r = abs(float(nose[0]) - float(r_ear[0]))
                        asym = min(d_l, d_r) / max(d_l, d_r, 1e-5)
                        if asym < 0.20:
                            return False, True, f"Side-profile (asym {asym:.2f})"
            elif l_ear_vis != r_ear_vis or (l_ear_vis and r_ear_vis):
                # Nose occluded while ear(s) visible -> turned backward/away
                return False, True, "Head turned away"

            # 2c. Chair / torso turned strongly sideways or person far back
            if torso_height is not None and torso_height > 0.15:
                if sh_horiz < 0.32 * torso_height:
                    return False, True, "Torso turned sideways"
            if sh_width < 0.09:
                return False, True, f"Far from desk (sw={sh_width:.2f})"

            # 2d. Leaning noticeably far back compared to upright baseline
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

            hint = "Facing detected monitor" if monitor_detected else "Upright & facing monitor"
            return False, False, hint

        # Case 2: Only one shoulder visible (strong side turn or partial view)
        if l_sh_vis or r_sh_vis:
            sh_pt = l_sh if l_sh_vis else r_sh
            if not nose_vis and not l_ear_vis and not r_ear_vis:
                return True, False, "Face landmarks dropped"
            if nose_vis and float(nose[1]) >= float(sh_pt[1]) - 0.03:
                return True, False, "Head at/below shoulder"
            if monitor_detected and abs(monitor_dx) >= 0.12:
                if not nose_vis:
                    return False, True, "Turned backward away from monitor"
                monitor_dir = 1.0 if monitor_dx > 0.0 else -1.0
                ear_ref_x = (
                    float(l_ear[0])
                    if l_ear_vis
                    else (float(r_ear[0]) if r_ear_vis else float(sh_pt[0]))
                )
                if ((float(nose[0]) - ear_ref_x) * monitor_dir) >= -0.015:
                    return False, False, "Facing monitor (side view)"
                return False, True, "Turned away from monitor"
            return False, True, "Turned (1 shoulder visible)"

        # Case 3: Neither shoulder visible while YOLO sees person
        if nose_vis and float(nose[1]) <= 0.65:
            return False, True, "Shoulders not facing desk"
        return True, False, "Upper-body slumped/low"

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
            self._keypoint_history.clear()
            self._smoothed_keypoints = None
            self._prev_keypoints = None
            self._phone_timer.reset()
            self._head_down_timer.reset()
            self._looking_away_timer.reset()
            self._distracted_timer.reset()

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
                )
            return ActivityResult(
                state=ActivityState.GREEN,
                reason=self.REASON_SEATED_ACTIVE,
                idle_seconds=0.0,
                away_seconds=away_seconds,
                keypoints=None,
                position=self.REASON_SEATED_ACTIVE,
                debug_hint=f"Brief occlusion ({away_seconds:.1f}s)",
            )

        # Person is present at the workstation
        self._away_since = None
        smoothed_keypoints: Optional[np.ndarray] = None
        head_down_now = False
        looking_away_now = False
        posture_hint = "Upright & facing monitor"

        if raw_keypoints is not None:
            smoothed_keypoints = self._smooth_keypoints(raw_keypoints)
            self._sequence_buffer.append(smoothed_keypoints.copy())

            # Optional Phase 2 LSTM model hook
            if (
                self.lstm_predictor is not None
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
                )

            eye_mid_y = self._extract_eye_mid_y(landmarks)
            head_down_now, looking_away_now, posture_hint = self._analyze_posture(
                smoothed_keypoints,
                eye_mid_y=eye_mid_y,
                monitor_detected=bool(monitor_detected),
                monitor_dx=float(monitor_dx),
                monitor_dy=float(monitor_dy),
            )
            self._prev_keypoints = smoothed_keypoints.copy()
        else:
            # Person detected by YOLO while upper-face/pose landmarks disappeared
            head_down_now = True
            posture_hint = "Face/pose landmarks missing"

        phone_active = bool(phone_detected)

        phone_seconds = self._phone_timer.update(phone_active, now)
        head_down_seconds = self._head_down_timer.update(head_down_now, now)
        looking_away_seconds = self._looking_away_timer.update(looking_away_now, now)

        any_distracted = phone_active or head_down_now or looking_away_now
        distracted_seconds = self._distracted_timer.update(any_distracted, now)

        # Resolve highest-priority active distraction label and hint
        candidates = (
            (self.REASON_USING_PHONE, phone_active, phone_seconds, "Phone conf >= 0.35"),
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
        )
