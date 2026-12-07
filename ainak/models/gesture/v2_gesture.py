"""AI AINAK — Gesture V2 Expanded Model Architecture & Inference Pipeline

Supports 25 real-world communicative and emergency gesture classes using
33-point BlazePose 3D kinematics (132 features/frame, 24 frames/sequence).

Preserves 128-dimensional latent embedding compatibility with the
AINAK Multimodal Fusion Transformer.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from ...runtime.events import ModelEvent
from .config_loader import load_gesture_config, resolve_gesture_path
from .gating import GestureTemporalStabilizer, PoseQualityAssessment, assess_pose_quality

GESTURE_CLASSES_V2 = (
    "idle",
    "wave",
    "stop",
    "come_here",
    "go_away",
    "thumbs_up",
    "thumbs_down",
    "ok_sign",
    "peace_sign",
    "open_palm",
    "fist",
    "pointing_left",
    "pointing_right",
    "pointing_forward",
    "pointing_upward",
    "pointing_downward",
    "help",
    "emergency",
    "call_someone",
    "follow_me",
    "wait",
    "turn_left",
    "turn_right",
    "slow_down",
    "thank_you",
)

LANDMARKS = 33
FEATURES = LANDMARKS * 4  # normalized x, y, z, visibility
SEQUENCE_LENGTH = 24


def normalize_landmarks_v2(points: np.ndarray) -> np.ndarray:
    """Normalize 33 BlazePose landmarks: center hips, scale by shoulder width, zero low-visibility."""
    p = np.asarray(points, dtype=np.float32).reshape(LANDMARKS, 4).copy()
    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    # MediaPipe indices: shoulders 11/12, hips 23/24
    center = (p[23, :3] + p[24, :3]) / 2.0
    scale = max(float(np.linalg.norm(p[11, :2] - p[12, :2])), 1e-3)
    p[:, :3] = (p[:, :3] - center) / scale
    p[p[:, 3] < 0.2, :3] = 0.0
    p[:, :3] = np.clip(p[:, :3], -5.0, 5.0)
    p[:, 3] = np.clip(p[:, 3], 0.0, 1.0)
    return p.reshape(-1)


class GestureTemporalNet(nn.Module):
    """Deep 2-layer temporal kinematic neural network for 25 gesture classes.

    Emits 128-D embedding matching AINAK Multimodal Transformer specifications.
    """

    def __init__(
        self,
        feature_dim: int = FEATURES,
        hidden_size: int = 128,
        classes: int = len(GESTURE_CLASSES_V2),
        dropout: float = 0.2,
        layers: int = 2,
    ):
        super().__init__()
        if layers < 1 or hidden_size < 1:
            raise ValueError("layers and hidden_size must be positive")
        self.lstm = nn.LSTM(
            feature_dim,
            hidden_size,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass. Returns (logits [B, classes], embedding [B, 128])."""
        _, (h, _) = self.lstm(x)
        embedding = self.norm(h[-1])
        logits = self.classifier(self.dropout(embedding))
        return logits, embedding


class GestureSequenceBufferV2:
    def __init__(self, sequence_length: int = SEQUENCE_LENGTH):
        if sequence_length < 2:
            raise ValueError("sequence_length must be >=2")
        self.sequence_length = sequence_length
        self._sequence: deque[np.ndarray] = deque(maxlen=sequence_length)

    def append(self, landmarks: np.ndarray) -> np.ndarray | None:
        self._sequence.append(np.asarray(landmarks, dtype=np.float32).reshape(FEATURES))
        return np.stack(self._sequence) if len(self._sequence) == self.sequence_length else None

    def clear(self) -> None:
        self._sequence.clear()


class GestureRecognizerV2:
    """Production inference controller for 25-class Gesture V2 with unknown rejection."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        seq_len: int | None = None,
        device: str | None = None,
        threshold: float | None = None,
        entropy_threshold: float | None = None,
        *,
        config_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ):
        self.config = config if config is not None else load_gesture_config(config_path)
        cls_cfg = self.config.get("classifier", {}) or {}

        raw_ckpt = checkpoint if checkpoint is not None else cls_cfg.get("v2_weights", "artifacts/v2/gesture/best.pt")
        path = resolve_gesture_path(raw_ckpt)
        if not path.is_file():
            raise FileNotFoundError(f"Gesture V2 checkpoint missing: {path}")

        resolved_seq_len = int(seq_len if seq_len is not None else cls_cfg.get("sequence_length", SEQUENCE_LENGTH))
        resolved_device = str(device if device is not None else cls_cfg.get("device", "cpu"))
        resolved_threshold = float(threshold if threshold is not None else cls_cfg.get("v2_acceptance_threshold", 0.70))
        resolved_entropy = float(entropy_threshold if entropy_threshold is not None else cls_cfg.get("v2_entropy_threshold", 2.2))

        self.device = resolved_device
        self.seq_len = resolved_seq_len
        self.threshold = resolved_threshold
        self._threshold_override = float(threshold) if threshold is not None else None
        self.entropy_threshold = resolved_entropy

        payload = torch.load(path, map_location=resolved_device, weights_only=False)
        self.labels = tuple(payload.get("labels", GESTURE_CLASSES_V2))
        self.model = GestureTemporalNet(
            feature_dim=FEATURES,
            hidden_size=128,
            classes=len(self.labels),
            dropout=0.2,
            layers=2,
        ).to(resolved_device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

        self.sequence = GestureSequenceBufferV2(resolved_seq_len)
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
            self.labels,
            now,
            base_threshold=self.threshold,
            threshold_override=self._threshold_override,
            pose_quality=pose_quality,
            entropy_threshold=self.entropy_threshold,
            stream_reset=stream_reset,
            reset_reason=reset_reason,
        )
        decision["supported_classes_count"] = len(self.labels)
        latency = (time.perf_counter() - start) * 1000.0
        labels_payload = decision.pop("labels_payload")
        event_conf = decision.pop("event_confidence")

        return ModelEvent(
            modality="gesture",
            timestamp=now,
            feature=embedding[0].cpu().numpy(),
            confidence=event_conf,
            labels=labels_payload,
            available=True,
            latency_ms=latency,
            metadata=decision,
        )

