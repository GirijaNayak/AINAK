"""Configuration loader for the AI AINAK audio subsystem."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_AUDIO_CONFIG_PATH = ROOT / "configs" / "audio.yaml"

DEFAULT_AUDIO_CONFIG: dict[str, Any] = {
    "backbone": {
        "name": "PANNs CNN14",
        "weights": "artifacts/audio/Cnn14_mAP=0.431.pth",
        "sample_rate": 32000,
        "channels": 1,
        "embedding_dim": 2048,
        "device": "cpu",
    },
    "preprocessing": {
        "sample_rate": 32000,
        "channels": 1,
        "window_seconds": 2.0,
        "hop_seconds": 1.0,
        "min_duration_seconds": 0.25,
        "dc_offset_removal": True,
        "min_amplitude": 1.0e-5,
        "quiet_rms_floor": 0.002,
        "quiet_dbfs_floor": -54.0,
        "clip_range": [-1.0, 1.0],
    },
    "downstream_classifier": {
        "type": "mlp",
        "weights": "artifacts/audio/downstream_mlp.pt",
        "num_classes": 50,
        "hidden_dim": 256,
        "dropout": 0.2,
        "decision_threshold": 0.40,
    },
    "stationary_noise": {
        "enabled": True,
        "frame_ms": 25.0,
        "max_temporal_cv": 0.12,
        "max_onset_ratio": 1.25,
        "adaptive_floor_alpha": 0.20,
        "min_snr_ratio_above_floor": 1.4,
        "suppressed_audioset_tags": [
            "Silence", "Pink noise", "White noise", "Hum",
            "Sine wave", "Mains hum", "Static", "Noise",
        ],
    },
    "temporal_smoothing": {
        "ema_alpha": 0.65,
        "smoothing_window": 3,
        "max_gap_seconds": 2.5,
        "impulsive_onset_ratio": 2.2,
        "impulsive_temporal_cv": 0.45,
    },
    "per_category_thresholds": {},
    "audioset_cue_rescue": {
        "enabled": True,
        "override_chronic_background": True,
        "cues": {},
    },
    "noise_robustness": {
        "enabled": True,
        "silence_threshold": 1.0e-5,
        "temporal_smoothing_window": 3,
        "uncertainty_threshold": 0.35,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_audio_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load audio YAML configuration merged onto safe structural defaults."""
    path = Path(config_path) if config_path is not None else DEFAULT_AUDIO_CONFIG_PATH
    if not path.is_file():
        return copy.deepcopy(DEFAULT_AUDIO_CONFIG)
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        return copy.deepcopy(DEFAULT_AUDIO_CONFIG)
    return _deep_merge(DEFAULT_AUDIO_CONFIG, loaded)


def build_audio_category_lookup(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build lowercase class name -> calibration policy lookup."""
    lookup: dict[str, dict[str, Any]] = {}
    groups = cfg.get("per_category_thresholds", {}) or {}
    for group_name, group_cfg in groups.items():
        if not isinstance(group_cfg, dict):
            continue
        policy = {
            "group": str(group_name),
            "confidence": float(group_cfg.get("confidence", 0.35)),
            "min_margin": float(group_cfg.get("min_margin", 0.08)),
            "min_hits": int(group_cfg.get("min_hits", 1)),
            "cooldown_seconds": float(group_cfg.get("cooldown_seconds", 3.0)),
            "severity": str(group_cfg.get("severity", "informational")),
            "suppress_alerts": bool(group_cfg.get("suppress_alerts", False)),
        }
        for cls_name in group_cfg.get("classes", []) or []:
            lookup[str(cls_name).lower().strip()] = policy
    return lookup
