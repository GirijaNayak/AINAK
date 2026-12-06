"""Configuration loader for the AI AINAK vision subsystem."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_VISION_CONFIG_PATH = ROOT / "configs" / "vision.yaml"

DEFAULT_VISION_CONFIG: dict[str, Any] = {
    "model": {
        "name": "YOLOv8n",
        "weights": "artifacts/vision/yolov8n.pt",
        "input_size": 640,
        "confidence_threshold": 0.35,
        "iou_threshold": 0.45,
        "device": "cpu",
    },
    "profiles": {
        "v1": {"input_size": 640, "confidence_threshold": 0.35, "iou_threshold": 0.45},
        "v2": {"input_size": 640, "confidence_threshold": 0.25, "iou_threshold": 0.45},
    },
    "per_category_thresholds": {},
    "filtering": {
        "min_box_area_ratio": 0.0004,
        "min_box_pixels": 12,
        "max_aspect_ratio": 10.0,
        "ground_hazard_min_y_ratio": 0.40,
        "ground_hazard_classes": [
            "pothole", "manhole", "drain grate", "trench", "open ditch",
            "curb", "curbstone", "step", "stairs", "staircase",
            "tactile paving", "broken glass",
        ],
    },
    "synonym_nms": {
        "enabled": True,
        "iou_threshold": 0.70,
        "confidence_margin": 0.15,
        "groups": [],
    },
    "tracking": {
        "tracker_type": "bytetrack",
        "iou_threshold": 0.30,
        "high_conf_threshold": 0.35,
        "low_conf_threshold": 0.15,
        "max_age_seconds": 1.0,
        "max_lost_frames": 5,
        "min_hits": 2,
        "ema_alpha": 0.60,
        "depth_ema_alpha": 0.50,
    },
    "depth_estimation": {
        "enabled": True,
        "method": "perspective_geometric_proxy",
        "horizon_ratio": 0.40,
        "interior_crop_ratio": 0.50,
        "trim_percentiles": [20.0, 80.0],
    },
    "hazard_scoring": {
        "enabled": True,
        "min_confidence": 0.25,
        "min_hits": 2,
        "immediate_threshold": 0.68,
        "caution_threshold": 0.42,
        "critical_threshold_v2": 0.72,
        "warning_threshold_v2": 0.50,
        "caution_threshold_v2": 0.30,
        "looming_rate_threshold": 0.05,
        "spatial_hysteresis": {
            "left_boundary": 1.0 / 3.0,
            "right_boundary": 2.0 / 3.0,
            "margin": 0.04,
        },
        "static_road_classes": [
            "pothole", "manhole", "drain grate", "trench", "open ditch",
            "curb", "curbstone", "step", "stairs", "staircase",
            "road barrier", "construction barrier", "jersey barrier",
            "guard rail", "bollard", "traffic cone", "broken glass",
            "tactile paving",
        ],
        "dynamic_hazard_classes": [
            "car", "sedan", "suv", "taxi", "police car", "ambulance", "fire truck",
            "bus", "school bus", "city bus", "truck", "delivery truck",
            "pickup truck", "semi-trailer", "motorcycle", "moped", "scooter",
            "electric scooter", "auto-rickshaw", "rickshaw", "bicycle",
            "mountain bike", "train", "subway train", "tram", "trolley",
            "person", "pedestrian", "man", "woman", "child", "elderly person",
            "police officer", "construction worker", "cyclist", "dog",
        ],
        "background_surface_classes": [
            "sidewalk", "pavement", "road", "street", "asphalt",
            "floor", "carpet", "mat", "wall", "ceiling",
            "grass", "lawn", "flower bed",
        ],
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


def load_vision_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load vision YAML configuration merged onto safe structural defaults."""
    path = Path(config_path) if config_path is not None else DEFAULT_VISION_CONFIG_PATH
    if not path.is_file():
        return copy.deepcopy(DEFAULT_VISION_CONFIG)
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        return copy.deepcopy(DEFAULT_VISION_CONFIG)
    return _deep_merge(DEFAULT_VISION_CONFIG, loaded)


def build_category_threshold_lookup(
    cfg: dict[str, Any],
    base_confidence: float | None = None,
) -> dict[str, float]:
    """Build a lowercase class-name -> confidence threshold lookup table."""
    lookup: dict[str, float] = {}
    groups = cfg.get("per_category_thresholds", {}) or {}
    for group_cfg in groups.values():
        if not isinstance(group_cfg, dict):
            continue
        thresh = float(group_cfg.get("confidence", 0.25))
        if base_confidence is not None:
            # Never silently drop below an explicit higher caller override,
            # while allowing per-category strictness above the base threshold.
            thresh = max(thresh, float(base_confidence)) if thresh < base_confidence else thresh
        for cls_name in group_cfg.get("classes", []) or []:
            lookup[str(cls_name).lower().strip()] = thresh
    return lookup
