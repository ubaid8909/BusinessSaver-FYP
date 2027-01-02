"""PyTorch LSTM sequence predictor for BusinessSaver Phase 2 (US-10).

Loads ``models/posture_lstm.pt`` and ``models/posture_lstm_meta.json`` using
portable relative pathlib paths and maintains a RAM-only rolling buffer of
``seq_len`` feature frames for CPU-only posture classification.
"""

from __future__ import annotations

import inspect
import json
from collections import deque
from pathlib import Path
from typing import Any, Deque, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LSTM_MODEL_REL_PATH = Path("models") / "posture_lstm.pt"
DEFAULT_LSTM_META_REL_PATH = Path("models") / "posture_lstm_meta.json"
DEFAULT_LSTM_CONFIDENCE_THRESHOLD = 0.55
NUM_KEYPOINTS = 13


def _resolve_portable_path(
    path: Optional[Union[str, Path]],
    default_rel_path: Path,
) -> Path:
    """Resolve a path relative to the BusinessSaver project root for USB portability."""
    if path is None:
        return PROJECT_ROOT / default_rel_path
    candidate = Path(path)
    if not candidate.is_absolute():
        return PROJECT_ROOT / candidate
    return candidate


def _load_torch_checkpoint(model_path: Path) -> Any:
    """Load a PyTorch checkpoint on CPU, handling PyTorch 2.x weights_only safely."""
    kwargs: dict[str, Any] = {"map_location": "cpu"}
    try:
        sig = inspect.signature(torch.load)
        if "weights_only" in sig.parameters:
            kwargs["weights_only"] = False
    except (TypeError, ValueError):
        pass

    try:
        return torch.load(model_path, **kwargs)
    except TypeError:
        kwargs.pop("weights_only", None)
        return torch.load(model_path, **kwargs)


class PostureLSTM(nn.Module):
    """Exact PyTorch LSTM architecture saved from Phase 2 training."""

    def __init__(
        self,
        input_size: int = 42,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        effective_dropout = float(dropout) if int(num_layers) > 1 else 0.0
        self.lstm = nn.LSTM(
            int(input_size),
            int(hidden_size),
            int(num_layers),
            batch_first=True,
            dropout=effective_dropout,
        )
        self.fc = nn.Linear(int(hidden_size), int(num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LSTMPosturePredictor:
    """RAM-only rolling-sequence CPU predictor for posture classification."""

    _STANDARD_COLUMNS: Tuple[str, ...] = (
        "monitor_detected",
        "monitor_dx",
        "monitor_dy",
        *tuple(
            col
            for idx in range(NUM_KEYPOINTS)
            for col in (f"kp{idx}_x", f"kp{idx}_y", f"kp{idx}_vis")
        ),
    )

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        meta_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.model_path = _resolve_portable_path(
            model_path, DEFAULT_LSTM_MODEL_REL_PATH
        )
        self.meta_path = _resolve_portable_path(
            meta_path, DEFAULT_LSTM_META_REL_PATH
        )

        self.feature_columns: list[str] = list(self._STANDARD_COLUMNS)
        self.classes: list[str] = []
        self.seq_len: int = 20
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.model: Optional[PostureLSTM] = None
        self.is_available: bool = False
        self._uses_standard_layout: bool = True

        self._load_artifacts()
        self.buffer: Deque[np.ndarray] = deque(maxlen=self.seq_len)

    def _load_artifacts(self) -> None:
        """Load metadata JSON and PyTorch CPU weights, falling back cleanly if missing."""
        if not self.meta_path.exists() or not self.model_path.exists():
            return

        try:
            with self.meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)

            feature_columns = list(meta["feature_columns"])
            classes = [str(c) for c in meta["classes"]]
            seq_len = max(1, int(meta.get("seq_len", 20)))
            mean = np.asarray(meta["mean"], dtype=np.float32)
            std = np.asarray(meta["std"], dtype=np.float32)
            std = np.where(np.abs(std) < 1e-8, 1.0, std).astype(np.float32)

            if (
                not feature_columns
                or not classes
                or mean.shape != (len(feature_columns),)
                or std.shape != (len(feature_columns),)
            ):
                return

            checkpoint = _load_torch_checkpoint(self.model_path)
            if isinstance(checkpoint, dict) and (
                "state_dict" in checkpoint or "model_state_dict" in checkpoint
            ):
                state_dict = checkpoint.get(
                    "state_dict", checkpoint.get("model_state_dict")
                )
                input_size = int(checkpoint.get("input_size", len(feature_columns)))
                hidden_size = int(checkpoint.get("hidden_size", 64))
                num_layers = int(checkpoint.get("num_layers", 2))
                dropout = float(checkpoint.get("dropout", 0.2))
                num_classes = int(checkpoint.get("num_classes", len(classes)))
            elif isinstance(checkpoint, dict):
                state_dict = checkpoint
                input_size = len(feature_columns)
                hidden_size = 64
                num_layers = 2
                dropout = 0.2
                num_classes = len(classes)
            else:
                return

            if input_size != len(feature_columns) or num_classes != len(classes):
                return

            model = PostureLSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                num_classes=num_classes,
                dropout=dropout,
            )
            model.load_state_dict(state_dict)
            model.to("cpu")
            model.eval()

            self.feature_columns = feature_columns
            self.classes = classes
            self.seq_len = seq_len
            self.mean = mean
            self.std = std
            self.model = model
            self._uses_standard_layout = tuple(feature_columns) == self._STANDARD_COLUMNS
            self.is_available = True
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, json.JSONDecodeError):
            self.model = None
            self.is_available = False

    def reset(self) -> None:
        """Clear the RAM-only rolling sequence buffer (e.g., when no person is in frame)."""
        self.buffer.clear()

    def build_feature_vector(
        self,
        monitor_detected: bool,
        monitor_dx: float,
        monitor_dy: float,
        keypoints: np.ndarray,
    ) -> np.ndarray:
        """Build a 1D float32 feature vector aligned with metadata feature_columns."""
        kp_arr = np.asarray(keypoints, dtype=np.float32)
        if kp_arr.ndim != 2 or kp_arr.shape[0] < NUM_KEYPOINTS or kp_arr.shape[1] < 3:
            raise ValueError(
                f"Expected keypoints shape ({NUM_KEYPOINTS}, 3), got {kp_arr.shape}"
            )

        mon_flag = 1.0 if monitor_detected else 0.0
        dx_val = float(monitor_dx) if monitor_detected else 0.0
        dy_val = float(monitor_dy) if monitor_detected else 0.0

        if self._uses_standard_layout:
            vec = np.concatenate(
                (
                    np.array([mon_flag, dx_val, dy_val], dtype=np.float32),
                    kp_arr[:NUM_KEYPOINTS, :3].reshape(-1),
                )
            ).astype(np.float32, copy=False)
            return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

        feature_map: dict[str, float] = {
            "monitor_detected": mon_flag,
            "monitor_dx": dx_val,
            "monitor_dy": dy_val,
        }
        for idx in range(NUM_KEYPOINTS):
            feature_map[f"kp{idx}_x"] = float(kp_arr[idx, 0])
            feature_map[f"kp{idx}_y"] = float(kp_arr[idx, 1])
            feature_map[f"kp{idx}_vis"] = float(kp_arr[idx, 2])

        vec = np.array(
            [feature_map.get(col, 0.0) for col in self.feature_columns],
            dtype=np.float32,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def predict(
        self,
        monitor_detected: bool = False,
        monitor_dx: float = 0.0,
        monitor_dy: float = 0.0,
        keypoints: Optional[np.ndarray] = None,
        features: Optional[Sequence[float] | np.ndarray] = None,
    ) -> Optional[Tuple[str, float]]:
        """Append one frame's features and return ``(label, confidence)`` once warmed up."""
        if (
            not self.is_available
            or self.model is None
            or self.mean is None
            or self.std is None
        ):
            return None

        if features is not None:
            vec = np.asarray(features, dtype=np.float32).reshape(-1)
            if vec.shape[0] != len(self.feature_columns):
                raise ValueError(
                    f"Expected {len(self.feature_columns)} features, got {vec.shape[0]}"
                )
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            if keypoints is None:
                return None
            vec = self.build_feature_vector(
                monitor_detected=monitor_detected,
                monitor_dx=monitor_dx,
                monitor_dy=monitor_dy,
                keypoints=keypoints,
            )

        self.buffer.append(vec)
        if len(self.buffer) < self.seq_len:
            return None

        seq = np.stack(list(self.buffer), axis=0).astype(np.float32, copy=False)
        norm_seq = ((seq - self.mean) / self.std).astype(np.float32, copy=False)
        tensor = torch.from_numpy(norm_seq).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1)[0]
            conf_tensor, idx_tensor = torch.max(probs, dim=-1)

        pred_idx = int(idx_tensor.item())
        confidence = float(conf_tensor.item())
        label = str(self.classes[pred_idx])
        return label, confidence
