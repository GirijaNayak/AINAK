"""Pre-normalization pose quality, proximity gating, and temporal stabilization."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

from .config_loader import build_gesture_threshold_lookup, load_gesture_config

# BlazePose 33-landmark indices
TORSO_INDICES = (11, 12, 23, 24)
LEFT_ARM_INDICES = (11, 13, 15)
RIGHT_ARM_INDICES = (12, 14, 16)
CORE_UPPER_INDICES = (0, 11, 12, 13, 14, 15, 16, 23, 24)


@dataclass(frozen=True)
class PoseQualityAssessment:
    """Lightweight quality & relevance diagnostics computed on raw (33, 4) pose landmarks."""

    quality_ok: bool
    proximity_ok: bool
    passed: bool
    reasons: tuple[str, ...]
    torso_visibility: float
    arm_visibility: float
    visible_landmarks: int
    torso_height: float
    shoulder_width: float
    pose_height: float
    pose_scale: float
    center_x: float
    horizontal_offset: float
    vision_proximity: float | None = None

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


def assess_pose_quality(
    points: np.ndarray,
    *,
    cfg: dict[str, Any] | None = None,
    vision_proximity: float | None = None,
) -> PoseQualityAssessment:
    """Evaluate landmark visibility and frame-space subject proximity prior to normalization.

    Expects raw MediaPipe landmarks of shape (33, 4): [x, y, z, visibility] in image space [0..1].
    Does not mutate `points` or alter normalized 132-D model inputs.
    """
    config = cfg if cfg is not None else load_gesture_config()
    q_cfg = config.get("quality_gating", {}) or {}
    p_cfg = config.get("proximity_gating", {}) or {}

    arr = np.asarray(points, dtype=np.float32).reshape(33, 4)
    finite_mask = np.isfinite(arr).all(axis=1)
    safe = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    vis = np.clip(safe[:, 3], 0.0, 1.0) * finite_mask.astype(np.float32)

    point_vis_thresh = float(q_cfg.get("point_visibility_threshold", 0.20))
    torso_vis = float(np.mean(vis[list(TORSO_INDICES)]))
    left_arm_vis = float(np.mean(vis[list(LEFT_ARM_INDICES)]))
    right_arm_vis = float(np.mean(vis[list(RIGHT_ARM_INDICES)]))
    arm_vis = max(left_arm_vis, right_arm_vis)
    visible_core = int(np.sum(vis[list(CORE_UPPER_INDICES)] >= point_vis_thresh))

    reasons: list[str] = []
    quality_enabled = bool(q_cfg.get("enabled", True))
    if quality_enabled:
        if torso_vis < float(q_cfg.get("min_torso_visibility", 0.35)):
            reasons.append("low_torso_visibility")
        if arm_vis < float(q_cfg.get("min_arm_visibility", 0.30)):
            reasons.append("low_arm_visibility")
        if visible_core < int(q_cfg.get("min_visible_landmarks", 6)):
            reasons.append("insufficient_visible_landmarks")

    shoulders_visible = bool(vis[11] >= point_vis_thresh and vis[12] >= point_vis_thresh)
    hips_visible = bool(vis[23] >= point_vis_thresh and vis[24] >= point_vis_thresh)

    if shoulders_visible:
        shoulder_width = float(np.linalg.norm(safe[11, :2] - safe[12, :2]))
        sh_mid = (safe[11, :2] + safe[12, :2]) * 0.5
    else:
        shoulder_width = 0.0
        sh_mid = None

    if shoulders_visible and hips_visible:
        hip_mid = (safe[23, :2] + safe[24, :2]) * 0.5
        torso_height = float(np.linalg.norm(sh_mid - hip_mid))
    else:
        torso_height = 0.0

    visible_idx = np.where(vis >= point_vis_thresh)[0]
    if visible_idx.size >= 2:
        ys = safe[visible_idx, 1]
        pose_height = float(np.max(ys) - np.min(ys))
    else:
        pose_height = 0.0

    if shoulders_visible:
        center_x = float(sh_mid[0])
    elif visible_idx.size > 0:
        center_x = float(np.mean(safe[visible_idx, 0]))
    else:
        center_x = 0.5

    target_cx = float(p_cfg.get("center_x", 0.50))
    horizontal_offset = abs(center_x - target_cx)
    pose_scale = max(torso_height, shoulder_width)

    prox_enabled = bool(p_cfg.get("enabled", True))
    prox_reasons: list[str] = []
    if prox_enabled:
        if torso_height < float(p_cfg.get("min_torso_height_ratio", 0.16)):
            prox_reasons.append("distant_torso_scale")
        if shoulder_width < float(p_cfg.get("min_shoulder_width_ratio", 0.11)):
            prox_reasons.append("distant_shoulder_width")
        if pose_height < float(p_cfg.get("min_pose_height_ratio", 0.22)):
            prox_reasons.append("distant_pose_height")
        if horizontal_offset > float(p_cfg.get("max_horizontal_offset", 0.32)):
            prox_reasons.append("peripheral_subject")
        if vision_proximity is not None and float(vision_proximity) < float(p_cfg.get("min_vision_proximity", 0.25)):
            prox_reasons.append("low_vision_proximity")

    quality_ok = len(reasons) == 0
    proximity_ok = len(prox_reasons) == 0
    all_reasons = tuple(reasons + prox_reasons)
    return PoseQualityAssessment(
        quality_ok=quality_ok,
        proximity_ok=proximity_ok,
        passed=quality_ok and proximity_ok,
        reasons=all_reasons,
        torso_visibility=torso_vis,
        arm_visibility=arm_vis,
        visible_landmarks=visible_core,
        torso_height=torso_height,
        shoulder_width=shoulder_width,
        pose_height=pose_height,
        pose_scale=pose_scale,
        center_x=center_x,
        horizontal_offset=horizontal_offset,
        vision_proximity=None if vision_proximity is None else float(vision_proximity),
    )


class GestureTemporalStabilizer:
    """Config-driven EMA smoothing, persistence, cooldown, missing-frame grace, and stream reset."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        config = cfg if cfg is not None else load_gesture_config()
        t_cfg = config.get("temporal_processing", {}) or {}

        self.max_gap_seconds = float(t_cfg.get("max_gap_seconds", 0.5))
        self.max_missing_frames = max(0, int(t_cfg.get("max_missing_frames", 3)))
        self.ema_alpha = float(np.clip(float(t_cfg.get("ema_alpha", 0.65)), 0.05, 1.0))
        self.min_margin = float(t_cfg.get("min_margin", 0.10))
        self.min_hits = max(1, int(t_cfg.get("min_hits", 2)))
        self.cooldown_seconds = max(0.0, float(t_cfg.get("cooldown_seconds", 2.0)))
        self.silent_classes = {
            str(cls_name).lower().strip()
            for cls_name in (t_cfg.get("silent_classes", ["neutral", "idle", "uncertain"]) or [])
        }
        self.per_class_thresholds = build_gesture_threshold_lookup(config)

        self._ema_probs: np.ndarray | None = None
        self._last_candidate: str | None = None
        self._consecutive_hits: int = 0
        self._last_alert_timestamps: dict[str, float] = {}
        self._last_timestamp: float | None = None
        self._missing_frames: int = 0

    def reset_all(self) -> None:
        """Reset all temporal buffers, EMA probabilities, hit streaks, and cooldowns."""
        self._ema_probs = None
        self._last_candidate = None
        self._consecutive_hits = 0
        self._last_alert_timestamps.clear()
        self._last_timestamp = None
        self._missing_frames = 0

    def _reset_temporal_state(self) -> None:
        self._ema_probs = None
        self._last_candidate = None
        self._consecutive_hits = 0
        self._last_alert_timestamps.clear()
        self._missing_frames = 0

    def check_timestamp(self, timestamp: float, *, explicit: bool = True) -> tuple[bool, str | None]:
        """Detect non-monotonic stream switches or inter-frame gaps exceeding max_gap_seconds."""
        ts = float(timestamp)
        reason: str | None = None
        if self._last_timestamp is not None:
            dt = ts - self._last_timestamp
            if not math.isfinite(dt) or (explicit and dt <= 0.0):
                reason = "non_monotonic_timestamp"
            elif dt > self.max_gap_seconds:
                reason = "stream_gap_exceeded"
        if reason is not None:
            self._reset_temporal_state()
            self._last_timestamp = ts
            return True, reason
        self._last_timestamp = ts if self._last_timestamp is None else max(self._last_timestamp, ts)
        return False, None

    def record_present(self) -> None:
        self._missing_frames = 0

    def record_missing(
        self,
        timestamp: float | None = None,
        *,
        explicit: bool = True,
    ) -> tuple[bool, str | None, int]:
        """Track missing pose frames; clear sequence only past max_missing_frames or stream break."""
        if timestamp is not None:
            reset_needed, reason = self.check_timestamp(timestamp, explicit=explicit)
            if reset_needed:
                self._missing_frames = 1
                return True, reason, self._missing_frames
        self._missing_frames += 1
        if self._missing_frames > self.max_missing_frames:
            self._reset_temporal_state()
            return True, "missing_frames_exceeded", self._missing_frames
        return False, None, self._missing_frames

    def step(
        self,
        probs: np.ndarray,
        labels: tuple[str, ...],
        timestamp: float,
        *,
        base_threshold: float,
        threshold_override: float | None = None,
        pose_quality: PoseQualityAssessment | None = None,
        entropy_threshold: float | None = None,
        stream_reset: bool = False,
        reset_reason: str | None = None,
    ) -> dict[str, Any]:
        """Apply quality/proximity gate, EMA smoothing, margin, min_hits, silence, and cooldown."""
        raw_probs = np.asarray(probs, dtype=np.float32).reshape(-1)
        raw_idx = int(raw_probs.argmax())
        raw_label = str(labels[raw_idx])
        raw_conf = float(raw_probs[raw_idx])

        p_clamp = np.clip(raw_probs, 1e-8, 1.0)
        entropy = -float(np.sum(p_clamp * np.log(p_clamp)))

        if pose_quality is not None and not pose_quality.passed:
            self._ema_probs = None
            self._last_candidate = None
            self._consecutive_hits = 0
            return {
                "labels_payload": [],
                "event_confidence": 0.0,
                "probabilities": {labels[i]: float(raw_probs[i]) for i in range(len(labels))},
                "raw_probabilities": {labels[i]: float(raw_probs[i]) for i in range(len(labels))},
                "top_class": "gated",
                "raw_top_class": raw_label,
                "raw_confidence": raw_conf,
                "smoothed_confidence": 0.0,
                "margin": 0.0,
                "entropy": entropy,
                "threshold_accepted": False,
                "temporal_confirmed": False,
                "consecutive_hits": 0,
                "gated": True,
                "gate_reasons": list(pose_quality.reasons),
                "pose_quality": pose_quality.as_dict(),
                "is_silent": True,
                "cooldown_suppressed": False,
                "stream_reset": stream_reset,
                "reset_reason": reset_reason,
            }

        if self._ema_probs is None or self._ema_probs.shape != raw_probs.shape:
            self._ema_probs = raw_probs.copy()
        else:
            self._ema_probs = self.ema_alpha * raw_probs + (1.0 - self.ema_alpha) * self._ema_probs

        ema_sum = float(self._ema_probs.sum())
        ema = self._ema_probs / ema_sum if ema_sum > 1e-8 else raw_probs

        top_idx = int(ema.argmax())
        pred_label = str(labels[top_idx])
        smoothed_conf = float(ema[top_idx])
        if ema.size >= 2:
            top2 = np.partition(ema, -2)[-2:]
            margin = float(top2[-1] - top2[-2])
        else:
            margin = smoothed_conf

        if threshold_override is not None:
            effective_threshold = float(threshold_override)
        else:
            effective_threshold = float(self.per_class_thresholds.get(pred_label.lower(), base_threshold))

        is_silent = pred_label.lower() in self.silent_classes
        entropy_failed = entropy_threshold is not None and entropy > float(entropy_threshold)
        is_uncertain = entropy_failed or (smoothed_conf < effective_threshold) or (margin < self.min_margin)

        if is_silent or is_uncertain:
            self._last_candidate = None
            self._consecutive_hits = 0
        elif self._last_candidate == pred_label:
            self._consecutive_hits += 1
        else:
            self._last_candidate = pred_label
            self._consecutive_hits = 1

        temporal_confirmed = (not is_silent) and (not is_uncertain) and (self._consecutive_hits >= self.min_hits)

        last_alert = self._last_alert_timestamps.get(pred_label)
        cooldown_suppressed = (
            temporal_confirmed
            and last_alert is not None
            and (float(timestamp) - last_alert) < self.cooldown_seconds
        )
        accepted = temporal_confirmed and (not cooldown_suppressed)
        if accepted:
            self._last_alert_timestamps[pred_label] = float(timestamp)

        display_top = pred_label if is_silent else ("uncertain" if is_uncertain else pred_label)
        labels_payload = [{"class": pred_label, "confidence": smoothed_conf}] if accepted else []

        return {
            "labels_payload": labels_payload,
            "event_confidence": smoothed_conf,
            "probabilities": {labels[i]: float(ema[i]) for i in range(len(labels))},
            "raw_probabilities": {labels[i]: float(raw_probs[i]) for i in range(len(labels))},
            "top_class": display_top,
            "raw_top_class": raw_label,
            "raw_confidence": raw_conf,
            "smoothed_confidence": smoothed_conf,
            "effective_threshold": effective_threshold,
            "margin": margin,
            "entropy": entropy,
            "threshold_accepted": accepted,
            "temporal_confirmed": temporal_confirmed,
            "consecutive_hits": self._consecutive_hits,
            "gated": False,
            "gate_reasons": [],
            "pose_quality": pose_quality.as_dict() if pose_quality is not None else None,
            "is_silent": is_silent,
            "cooldown_suppressed": cooldown_suppressed,
            "stream_reset": stream_reset,
            "reset_reason": reset_reason,
        }
