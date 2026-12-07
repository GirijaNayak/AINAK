"""Configuration loader for the AI AINAK gesture subsystem."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_GESTURE_CONFIG_PATH = ROOT / "configs" / "gesture.yaml"

DEFAULT_GESTURE_CONFIG: dict[str, Any] = {
    "pose_extraction": {
        "framework": "mediapipe",
        "model_type": "tasks_pose_landmarker",
        "model_path": "artifacts/gesture/pose_landmarker_lite.task",
        "min_detection_confidence": 0.5,
        "min_tracking_confidence": 0.5,
        "landmarks_count": 33,
        "features_per_landmark": 4,
    },
    "classifier": {
        "architecture": "LSTM",
        "weights": "artifacts/gesture/gesture_lstm.pt",
        "v2_weights": "artifacts/v2/gesture/best.pt",
        "sequence_length": 24,
        "feature_dim": 132,
        "hidden_size": 128,
        "num_layers": 2,
        "dropout": 0.2,
        "device": "cpu",
        "acceptance_threshold": 0.75,
        "v2_acceptance_threshold": 0.70,
        "v2_entropy_threshold": 2.2,
        "classes": ["pointing", "waving", "stop", "neutral"],
    },
    "quality_gating": {
        "enabled": True,
        "point_visibility_threshold": 0.20,
        "min_torso_visibility": 0.35,
        "min_arm_visibility": 0.30,
        "min_visible_landmarks": 6,
    },
    "proximity_gating": {
        "enabled": True,
        "min_torso_height_ratio": 0.16,
        "min_shoulder_width_ratio": 0.11,
        "min_pose_height_ratio": 0.22,
        "center_x": 0.50,
        "max_horizontal_offset": 0.32,
        "min_vision_proximity": 0.25,
    },
    "temporal_processing": {
        "max_gap_seconds": 0.5,
        "max_missing_frames": 3,
        "smoothing_window": 3,
        "ema_alpha": 0.65,
        "min_margin": 0.10,
        "min_hits": 2,
        "cooldown_seconds": 2.0,
        "silent_classes": ["neutral", "idle", "uncertain"],
    },
    "per_class_thresholds": {},
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def resolve_gesture_path(raw_path: str | Path) -> Path:
    """Resolve config-relative paths from repository root when not absolute."""
    path = Path(raw_path)
    if path.is_absolute() or path.exists():
        return path
    candidate = ROOT / path
    return candidate if candidate.exists() else path


def load_gesture_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load gesture YAML configuration merged onto safe structural defaults."""
    path = Path(config_path) if config_path is not None else DEFAULT_GESTURE_CONFIG_PATH
    if not path.is_file():
        return copy.deepcopy(DEFAULT_GESTURE_CONFIG)
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        return copy.deepcopy(DEFAULT_GESTURE_CONFIG)
    return _deep_merge(DEFAULT_GESTURE_CONFIG, loaded)


def build_gesture_threshold_lookup(cfg: dict[str, Any]) -> dict[str, float]:
    """Build normalized lowercase class -> acceptance threshold mapping."""
    raw = cfg.get("per_class_thresholds", {}) or {}
    lookup: dict[str, float] = {}
    for cls_name, val in raw.items():
        if isinstance(val, (int, float)):
            lookup[str(cls_name).lower().strip()] = float(val)
    return lookup
