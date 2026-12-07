"""Configuration loaders for AI AINAK fusion, alerts, and speech subsystems."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_FUSION_CONFIG_PATH = ROOT / "configs" / "fusion.yaml"
DEFAULT_ALERTS_CONFIG_PATH = ROOT / "configs" / "alerts.yaml"

DEFAULT_FUSION_CONFIG: dict[str, Any] = {
    "model": {
        "name": "MultimodalTransformer",
        "weights": "artifacts/fusion/fusion.pt",
        "v2_weights": "artifacts/v2/fusion/best.pt",
        "architecture": "TransformerEncoder",
        "embedding_dim": 128,
        "num_heads": 4,
        "num_layers": 2,
        "feedforward_dim": 256,
        "dropout": 0.1,
        "modality_dropout": 0.1,
        "sequence_length": 8,
    },
    "modality_dimensions": {"vision": 128, "audio": 2048, "gesture": 128},
    "v2_modality_dimensions": {"vision": 256, "audio": 2048, "gesture": 128},
    "temporal_alignment": {
        "temporal_window_seconds": 1.5,
        "lookback_seconds": 8.0,
        "stride_seconds": 1.0,
        "max_feature_age_seconds": 1.5,
        "max_gap_seconds": 3.0,
        "auto_reset_on_stream_switch": True,
    },
    "missing_modality_policy": {
        "require_finite": True,
        "mask_missing_with_key_padding": True,
        "allow_partial_modalities": True,
    },
}

DEFAULT_ALERTS_CONFIG: dict[str, Any] = {
    "priorities": {
        "immediate_attention": {"rank": 1, "cooldown_seconds": 2.0, "min_confidence": 0.60, "interrupt_current_speech": True},
        "caution": {"rank": 2, "cooldown_seconds": 5.0, "min_confidence": 0.50, "interrupt_current_speech": False},
        "gesture_feedback": {"rank": 3, "cooldown_seconds": 3.0, "min_confidence": 0.75, "interrupt_current_speech": False},
        "informational": {"rank": 4, "cooldown_seconds": 10.0, "min_confidence": 0.50, "interrupt_current_speech": False},
        "uncertain": {"rank": 5, "cooldown_seconds": 15.0, "min_confidence": 0.30, "interrupt_current_speech": False},
    },
    "hysteresis": {
        "urgent_enter": 0.70,
        "urgent_exit": 0.60,
        "caution_enter": 0.40,
        "caution_exit": 0.30,
        "min_persistence": 1,
    },
    "silent_labels": [
        "nothing detected", "nothing", "none", "neutral", "idle",
        "uncertain", "silence", "ambient", "gated", "unknown",
    ],
    "suppression": {
        "duplicate_window_seconds": 8.0,
        "stale_seconds": 3.0,
        "max_queue_depth": 5,
        "drop_lowest_priority_when_full": True,
        "urgent_override_priority": 0.68,
        "urgent_preemption_delta": 0.20,
    },
    "speech": {
        "primary_engine": "pyttsx3",
        "fallback_engine": "system_speech",
        "rate_wpm": 180,
        "volume": 1.0,
        "duplicate_suppression_seconds": 2.0,
        "max_age_seconds": 4.0,
        "urgent_preempt_priority": 75,
        "spatial_cue_prefix": True,
        "stereo_pan_strength": 0.85,
        "stereo_cue_playback": False,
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


def _load_yaml_with_defaults(default_cfg: dict[str, Any], default_path: Path, config_path: str | Path | None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else default_path
    if not path.is_file():
        return copy.deepcopy(default_cfg)
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        return copy.deepcopy(default_cfg)
    return _deep_merge(default_cfg, loaded)


def load_fusion_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load fusion YAML configuration merged onto safe structural defaults."""
    return _load_yaml_with_defaults(DEFAULT_FUSION_CONFIG, DEFAULT_FUSION_CONFIG_PATH, config_path)


def load_alerts_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load alerts & speech YAML configuration merged onto safe structural defaults."""
    return _load_yaml_with_defaults(DEFAULT_ALERTS_CONFIG, DEFAULT_ALERTS_CONFIG_PATH, config_path)
