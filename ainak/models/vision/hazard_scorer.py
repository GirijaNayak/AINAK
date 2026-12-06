"""Hazard scoring and prioritization layer for the vision branch.

Distinguishes raw object detection from assistive safety hazard policy, separating
static road/terrain hazards from dynamic moving hazards, gating unconfirmed tracks,
and filtering physically implausible upper-frame ground-hazard false positives.

NOTE: Heuristic hazard scores are bounded priority indices in [0.0, 1.0], not
calibrated collision probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config_loader import load_vision_config


DEFAULT_STATIC_ROAD_CLASSES: frozenset[str] = frozenset({
    "pothole", "manhole", "drain grate", "trench", "open ditch",
    "curb", "curbstone", "step", "stairs", "staircase",
    "road barrier", "construction barrier", "jersey barrier",
    "guard rail", "bollard", "traffic cone", "broken glass", "tactile paving",
})

DEFAULT_GROUND_ROI_CLASSES: frozenset[str] = frozenset({
    "pothole", "manhole", "drain grate", "trench", "open ditch",
    "curb", "curbstone", "step", "stairs", "staircase",
    "broken glass", "tactile paving",
})

DEFAULT_DYNAMIC_HAZARD_CLASSES: frozenset[str] = frozenset({
    "car", "sedan", "suv", "taxi", "police car", "ambulance", "fire truck",
    "bus", "school bus", "city bus", "truck", "delivery truck",
    "pickup truck", "semi-trailer", "motorcycle", "moped", "scooter",
    "electric scooter", "auto-rickshaw", "rickshaw", "bicycle",
    "mountain bike", "train", "subway train", "tram", "trolley",
    "person", "pedestrian", "man", "woman", "child", "elderly person",
    "police officer", "construction worker", "cyclist", "dog",
})

DEFAULT_BACKGROUND_SURFACES: frozenset[str] = frozenset({
    "sidewalk", "pavement", "road", "street", "asphalt",
    "floor", "carpet", "mat", "wall", "ceiling",
    "grass", "lawn", "flower bed",
})


@dataclass
class ScoredHazard:
    class_name: str
    track_id: int | None
    hazard_score: float  # [0.0, 1.0]
    hazard_level: str    # "immediate_attention", "caution", "informational", "none"
    relative_depth: float
    delta_depth: float   # >0 indicates looming/approaching, <0 indicates receding
    horizontal_cue: str  # "left", "center", "right"
    confidence: float
    persistence_frames: int
    rationale: str


class VisionHazardScorer:
    """Configurable hazard assessment for detected and tracked objects."""

    CRITICAL_RISK_WEIGHTS: dict[str, float] = {
        "fire": 0.95,
        "flame": 0.95,
        "open flame": 0.95,
        "smoke": 0.90,
        "train": 0.95,
        "subway train": 0.95,
        "tram": 0.90,
        "truck": 0.90,
        "delivery truck": 0.88,
        "pickup truck": 0.85,
        "semi-trailer": 0.92,
        "bus": 0.90,
        "city bus": 0.90,
        "school bus": 0.90,
        "ambulance": 0.90,
        "fire truck": 0.90,
        "car": 0.85,
        "sedan": 0.85,
        "suv": 0.85,
        "taxi": 0.85,
        "police car": 0.85,
        "motorcycle": 0.85,
        "auto-rickshaw": 0.82,
        "rickshaw": 0.78,
        "moped": 0.80,
        "scooter": 0.78,
        "electric scooter": 0.78,
        "bicycle": 0.75,
        "mountain bike": 0.75,
        "cyclist": 0.75,
        "person": 0.70,
        "pedestrian": 0.70,
        "man": 0.68,
        "woman": 0.68,
        "child": 0.75,
        "elderly person": 0.72,
        "police officer": 0.68,
        "construction worker": 0.72,
        "pothole": 0.82,
        "trench": 0.85,
        "open ditch": 0.85,
        "stairs": 0.85,
        "staircase": 0.85,
        "step": 0.78,
        "curb": 0.65,
        "curbstone": 0.65,
        "manhole": 0.75,
        "drain grate": 0.65,
        "road barrier": 0.72,
        "construction barrier": 0.75,
        "jersey barrier": 0.75,
        "guard rail": 0.68,
        "bollard": 0.65,
        "traffic cone": 0.55,
        "broken glass": 0.75,
        "traffic light": 0.60,
        "pedestrian signal": 0.60,
        "stop sign": 0.65,
        "fire hydrant": 0.50,
        "chair": 0.40,
        "dog": 0.60,
    }

    def __init__(
        self,
        immediate_threshold: float | None = None,
        caution_threshold: float | None = None,
        min_confidence: float | None = None,
        min_hits: int | None = None,
        ground_hazard_min_y_ratio: float | None = None,
    ):
        cfg = load_vision_config()
        h_cfg = cfg.get("hazard_scoring", {})
        f_cfg = cfg.get("filtering", {})

        self.immediate_threshold = float(
            immediate_threshold if immediate_threshold is not None else h_cfg.get("immediate_threshold", 0.68)
        )
        self.caution_threshold = float(
            caution_threshold if caution_threshold is not None else h_cfg.get("caution_threshold", 0.42)
        )
        self.min_confidence = float(
            min_confidence if min_confidence is not None else h_cfg.get("min_confidence", 0.25)
        )
        self.min_hits = int(min_hits if min_hits is not None else h_cfg.get("min_hits", 2))
        self.ground_hazard_min_y_ratio = float(
            ground_hazard_min_y_ratio
            if ground_hazard_min_y_ratio is not None
            else f_cfg.get("ground_hazard_min_y_ratio", 0.40)
        )

        self.static_road_classes = {
            str(c).lower().strip()
            for c in (h_cfg.get("static_road_classes") or DEFAULT_STATIC_ROAD_CLASSES)
        }
        self.ground_roi_classes = {
            str(c).lower().strip()
            for c in (f_cfg.get("ground_hazard_classes") or DEFAULT_GROUND_ROI_CLASSES)
        }
        self.dynamic_hazard_classes = {
            str(c).lower().strip()
            for c in (h_cfg.get("dynamic_hazard_classes") or DEFAULT_DYNAMIC_HAZARD_CLASSES)
        }
        self.background_surface_classes = {
            str(c).lower().strip()
            for c in (h_cfg.get("background_surface_classes") or DEFAULT_BACKGROUND_SURFACES)
        }

    def score_detection(
        self,
        class_name: str,
        confidence: float,
        relative_depth: float,
        delta_depth: float,
        horizontal_cue: str,
        track_age_frames: int,
        track_id: int | None = None,
        bbox_xyxy: tuple[float, float, float, float] | None = None,
        frame_dims: tuple[int, int] | None = None,
        looming_rate: float | None = None,
    ) -> ScoredHazard:
        """Score an individual tracked detection and categorize its hazard level."""
        norm_cls = class_name.lower().strip()
        eff_looming = float(looming_rate if looming_rate is not None else delta_depth)

        if confidence < self.min_confidence:
            return ScoredHazard(
                class_name=class_name,
                track_id=track_id,
                hazard_score=0.0,
                hazard_level="none",
                relative_depth=relative_depth,
                delta_depth=delta_depth,
                horizontal_cue=horizontal_cue,
                confidence=confidence,
                persistence_frames=track_age_frames,
                rationale="Below minimum detection confidence threshold",
            )

        # Static walkable background surfaces stay purely informational
        if norm_cls in self.background_surface_classes:
            info_score = float(np.clip(0.18 * relative_depth + 0.08 * confidence, 0.0, 0.28))
            return ScoredHazard(
                class_name=class_name,
                track_id=track_id,
                hazard_score=info_score,
                hazard_level="informational",
                relative_depth=relative_depth,
                delta_depth=0.0,
                horizontal_cue=horizontal_cue,
                confidence=confidence,
                persistence_frames=track_age_frames,
                rationale=f"Walkable/background surface ({class_name})",
            )

        # Ground-hazard ROI check when spatial coordinates are supplied
        if norm_cls in self.ground_roi_classes and bbox_xyxy is not None and frame_dims is not None:
            h_img = max(1, int(frame_dims[0]))
            if (bbox_xyxy[3] / float(h_img)) < self.ground_hazard_min_y_ratio:
                return ScoredHazard(
                    class_name=class_name,
                    track_id=track_id,
                    hazard_score=0.0,
                    hazard_level="none",
                    relative_depth=relative_depth,
                    delta_depth=0.0,
                    horizontal_cue=horizontal_cue,
                    confidence=confidence,
                    persistence_frames=track_age_frames,
                    rationale=f"Filtered {class_name}: outside lower road/ground ROI",
                )

        base_weight = self.CRITICAL_RISK_WEIGHTS.get(norm_cls, 0.30)
        proximity_factor = float(np.clip(relative_depth, 0.0, 1.0))
        center_factor = 1.15 if horizontal_cue == "center" else 0.90
        persistence_factor = min(1.0, float(track_age_frames) / max(float(self.min_hits + 1), 3.0))
        confirmed = track_age_frames >= self.min_hits

        is_static = norm_cls in self.static_road_classes

        if is_static:
            # Static road/terrain hazards: ignore vehicle velocity/looming completely
            reported_delta = 0.0
            raw_score = (
                0.40 * base_weight +
                0.45 * proximity_factor +
                0.15 * confidence
            ) * center_factor * (0.75 + 0.25 * persistence_factor)
        else:
            # Dynamic / general hazards: blend proximity + positive looming expansion
            reported_delta = delta_depth
            looming_signal = max(delta_depth, eff_looming)
            if looming_signal < -0.05 and proximity_factor < 0.70:
                # Clearly receding object at non-imminent range
                looming_factor = 0.0
                recede_damp = 0.85
            else:
                looming_factor = max(0.0, min(1.0, looming_signal * 2.0))
                recede_damp = 1.0

            raw_score = (
                0.35 * base_weight +
                0.35 * proximity_factor +
                0.20 * looming_factor +
                0.10 * confidence
            ) * center_factor * (0.70 + 0.30 * persistence_factor) * recede_damp

        hazard_score = float(np.clip(raw_score, 0.0, 1.0))

        # Categorization with temporal confirmation gate (no immediate_attention on frame 1)
        if confirmed and (
            hazard_score >= self.immediate_threshold
            or (proximity_factor > 0.65 and base_weight >= 0.70 and horizontal_cue == "center")
        ):
            level = "immediate_attention"
            kind = "static road hazard" if is_static else "close or approaching"
            rationale = f"{kind} {class_name} ({horizontal_cue}, proximity={proximity_factor:.2f})"
        elif hazard_score >= self.caution_threshold or (
            not confirmed and hazard_score >= self.immediate_threshold
        ):
            level = "caution"
            suffix = " [awaiting confirmation]" if not confirmed else ""
            rationale = f"Relevant {class_name} detected ({horizontal_cue}, proximity={proximity_factor:.2f}){suffix}"
        else:
            level = "informational"
            rationale = f"Observed {class_name} at safe distance ({horizontal_cue})"

        return ScoredHazard(
            class_name=class_name,
            track_id=track_id,
            hazard_score=hazard_score,
            hazard_level=level,
            relative_depth=proximity_factor,
            delta_depth=reported_delta,
            horizontal_cue=horizontal_cue,
            confidence=confidence,
            persistence_frames=track_age_frames,
            rationale=rationale,
        )
