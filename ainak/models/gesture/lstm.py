from __future__ import annotations

from collections import deque
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from ...runtime.checkpoint_validation import real_training_checkpoint_issues
from ...runtime.events import ModelEvent
from .config_loader import load_gesture_config, resolve_gesture_path
from .gating import GestureTemporalStabilizer, PoseQualityAssessment, assess_pose_quality

GESTURE_LABELS = ("pointing", "waving", "stop", "neutral")
LANDMARKS = 33
FEATURES = LANDMARKS * 4  # normalized x/y/z + visibility
SEQUENCE_LENGTH = 24


def normalize_landmarks(points: np.ndarray) -> np.ndarray:
    """Input (33,4); center on hips, scale by shoulder width, zero low-visibility points."""
    p = np.asarray(points, dtype=np.float32).reshape(LANDMARKS, 4).copy()
    p = np.nan_to_num(p, nan=0., posinf=0., neginf=0.)
    # MediaPipe indices: left/right shoulder 11/12; hips 23/24.
    center = (p[23, :3] + p[24, :3]) / 2
    scale = max(float(np.linalg.norm(p[11, :2] - p[12, :2])), 1e-3)
    p[:, :3] = (p[:, :3] - center) / scale
    p[p[:, 3] < .2, :3] = 0.
    p[:, :3] = np.clip(p[:, :3], -5, 5)
    p[:, 3] = np.clip(p[:, 3], 0, 1)
    return p.reshape(-1)


class GestureLSTM(nn.Module):
    def __init__(self, feature_dim: int = FEATURES, hidden_size: int = 128, classes: int = len(GESTURE_LABELS),
                 dropout: float = .2, layers: int = 2):
        super().__init__()
        if layers < 1 or hidden_size < 1: raise ValueError("layers and hidden_size must be positive")
        self.lstm = nn.LSTM(feature_dim, hidden_size, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.)
        self.norm = nn.LayerNorm(hidden_size)
        self.classifier = nn.Linear(hidden_size, classes)
    def forward(self, x: torch.Tensor):
        _, (h, _) = self.lstm(x)
        embedding = self.norm(h[-1])
        return self.classifier(embedding), embedding


class GestureSequenceBuffer:
    def __init__(self, sequence_length: int = SEQUENCE_LENGTH):
        if sequence_length < 2: raise ValueError("sequence_length must be >=2")
        self.sequence_length=sequence_length;self._sequence: deque[np.ndarray]=deque(maxlen=sequence_length)
    def append(self, landmarks: np.ndarray) -> np.ndarray | None:
        self._sequence.append(np.asarray(landmarks,dtype=np.float32).reshape(FEATURES))
        return np.stack(self._sequence) if len(self._sequence)==self.sequence_length else None
    def clear(self) -> None:self._sequence.clear()


class GestureRecognizer:
    def __init__(
        self,
        checkpoint: str | Path | None = None,
        seq_len: int | None = None,
        device: str | None = None,
        threshold: float | None = None,
        *,
        config_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ):
        self.config = config if config is not None else load_gesture_config(config_path)
        cls_cfg = self.config.get("classifier", {}) or {}

        raw_ckpt = checkpoint if checkpoint is not None else cls_cfg.get("weights", "artifacts/gesture/gesture_lstm.pt")
        path = resolve_gesture_path(raw_ckpt)
        if not path.is_file():
            raise FileNotFoundError(f"gesture LSTM checkpoint missing: {path}; collect labeled data and train it first")

        resolved_seq_len = int(seq_len if seq_len is not None else cls_cfg.get("sequence_length", SEQUENCE_LENGTH))
        resolved_device = str(device if device is not None else cls_cfg.get("device", "cpu"))
        resolved_threshold = float(threshold if threshold is not None else cls_cfg.get("acceptance_threshold", 0.75))

        self.device = resolved_device
        self.seq_len = resolved_seq_len
        self.threshold = resolved_threshold
        self._threshold_override = float(threshold) if threshold is not None else None

        payload = torch.load(path, map_location=resolved_device, weights_only=False)
        issues = real_training_checkpoint_issues(payload, "gesture")
        if issues:
            raise ValueError("gesture checkpoint provenance rejected: " + "; ".join(issues))
        if tuple(payload.get("labels", ())) != GESTURE_LABELS:
            raise ValueError(f"gesture label map mismatch; expected {GESTURE_LABELS}")
        self.model = GestureLSTM(**payload.get("model_config", {})).to(resolved_device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.sequence = GestureSequenceBuffer(resolved_seq_len)
        self.stabilizer = GestureTemporalStabilizer(self.config)

    def reset(self) -> None:
        """Reset both sequence buffer and temporal stabilizer state."""
        self.sequence.clear()
        self.stabilizer.reset_all()

    def handle_missing_pose(self, timestamp: float | None = None) -> dict[str, Any]:
        """Apply missing-frame grace period before resetting sequence buffer."""
        explicit = timestamp is not None
        ts = time.time() if timestamp is None else float(timestamp)
        should_clear, reason, missing_count = self.stabilizer.record_missing(ts, explicit=explicit)
        if should_clear:
            self.sequence.clear()
        return {
            "buffer_cleared": should_clear,
            "reason": reason,
            "missing_frames": missing_count,
            "max_missing_frames": self.stabilizer.max_missing_frames,
            "buffer_fill": len(self.sequence._sequence),
        }

    def append(
        self,
        normalized_landmarks: np.ndarray,
        timestamp: float | None = None,
        *,
        raw_landmarks: np.ndarray | None = None,
        pose_quality: PoseQualityAssessment | None = None,
        vision_proximity: float | None = None,
    ) -> ModelEvent | None:
        explicit = timestamp is not None
        now = time.time() if timestamp is None else float(timestamp)
        stream_reset, reset_reason = self.stabilizer.check_timestamp(now, explicit=explicit)
        if stream_reset:
            self.sequence.clear()

        if pose_quality is None and raw_landmarks is not None:
            pose_quality = assess_pose_quality(
                raw_landmarks,
                cfg=self.config,
                vision_proximity=vision_proximity,
            )

        self.stabilizer.record_present()
        sequence = self.sequence.append(normalized_landmarks)
        if sequence is None:
            return None

        start = time.perf_counter()
        with torch.no_grad():
            x = torch.from_numpy(sequence[None]).to(self.device)
            logits, embedding = self.model(x)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        decision = self.stabilizer.step(
            probs,
            GESTURE_LABELS,
            now,
            base_threshold=self.threshold,
            threshold_override=self._threshold_override,
            pose_quality=pose_quality,
            stream_reset=stream_reset,
            reset_reason=reset_reason,
        )
        latency = (time.perf_counter() - start) * 1000.0
        labels_payload = decision.pop("labels_payload")
        event_conf = decision.pop("event_confidence")
        return ModelEvent(
            "gesture",
            now,
            embedding[0].cpu().numpy(),
            event_conf,
            labels_payload,
            True,
            latency,
            decision,
        )


def _extract_raw_landmarks_array(
    frame: np.ndarray,
    pose_model: Any,
    timestamp_ms: int | None = None,
) -> np.ndarray | None:
    import cv2
    from .pose import TasksPoseAdapter

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = (
        pose_model.process(rgb, timestamp_ms=timestamp_ms)
        if isinstance(pose_model, TasksPoseAdapter)
        else pose_model.process(rgb)
    )
    if not result.pose_landmarks:
        return None
    return np.array(
        [[lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)] for lm in result.pose_landmarks.landmark],
        dtype=np.float32,
    )


def extract_pose_landmarks_with_quality(
    frame: np.ndarray,
    pose_model: Any,
    timestamp_ms: int | None = None,
    *,
    config: dict[str, Any] | None = None,
    vision_proximity: float | None = None,
) -> tuple[np.ndarray | None, PoseQualityAssessment | None, np.ndarray | None]:
    """Extract (33,4) pose points, evaluate raw quality/proximity, and return normalized 132-D vector."""
    points = _extract_raw_landmarks_array(frame, pose_model, timestamp_ms=timestamp_ms)
    if points is None:
        return None, None, None
    quality = assess_pose_quality(points, cfg=config, vision_proximity=vision_proximity)
    return normalize_landmarks(points), quality, points


def extract_pose_landmarks(frame: np.ndarray, pose_model, timestamp_ms: int | None = None) -> np.ndarray | None:
    """Use an initialized MediaPipe Pose object; returns normalized 132-vector or None."""
    points = _extract_raw_landmarks_array(frame, pose_model, timestamp_ms=timestamp_ms)
    if points is None:
        return None
    return normalize_landmarks(points)

