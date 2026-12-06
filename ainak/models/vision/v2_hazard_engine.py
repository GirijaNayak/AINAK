"""AI AINAK — Contextual Hazard Engine (Version 2)

Decouples raw object detection from contextual assistive hazard policy.
Evaluates proximity proxy, looming rate, lateral crossing vectors, central corridor
alignment, static road-hazard ROI validity, and track persistence to assign one of
4 standardized hazard tiers:
- INFO
- CAUTION
- WARNING
- CRITICAL

NOTE: Relative proximity, looming rate, and TTC proxy are image-space heuristic
indicators, not metric ground-truth distance, speed (km/h), or collision guarantees.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config_loader import load_vision_config
from .hazard_scorer import (
    DEFAULT_BACKGROUND_SURFACES,
    DEFAULT_GROUND_ROI_CLASSES,
    DEFAULT_STATIC_ROAD_CLASSES,
)


@dataclass
class ScoredHazardV2:
    class_name: str
    track_id: int | None
    hazard_score: float         # [0.0, 1.0]
    hazard_tier: str            # "INFO", "CAUTION", "WARNING", "CRITICAL"
    scenario: str               # e.g., "VEHICLE_APPROACHING", "TERRAIN_DROP_AHEAD", "ENVIRONMENT_INFO"
    relative_proximity: float   # [0.0, 1.0] relative optical proxy
    looming_rate: float         # >0 indicates approaching, <0 indicates receding
    lateral_velocity: float     # Rate of horizontal cross-movement
    corridor_alignment: float   # [0.0, 1.0] alignment with user's walking path
    confidence: float
    persistence_frames: int
    rationale: str
    time_to_collision_sec: float | None  # Heuristic image-space TTC proxy, or None


class ContextualHazardEngineV2:
    """Advanced multi-factor contextual hazard engine for AINAK V2."""

    CLASS_RISK_PROFILES: dict[str, float] = {
        # Critical fast-moving & fire threats
        "fire": 1.00,
        "flame": 1.00,
        "open flame": 1.00,
        "smoke": 0.95,
        "train": 0.95,
        "subway train": 0.95,
        "tram": 0.92,
        "truck": 0.90,
        "delivery truck": 0.88,
        "pickup truck": 0.85,
        "bus": 0.90,
        "city bus": 0.90,
        "school bus": 0.90,
        "semi-trailer": 0.90,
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
        "moving machinery": 0.90,
        "excavator": 0.85,
        "bulldozer": 0.85,

        # Fall and terrain drop hazards
        "stairs": 0.85,
        "staircase": 0.85,
        "step": 0.80,
        "pothole": 0.82,
        "trench": 0.85,
        "open ditch": 0.85,
        "manhole": 0.75,
        "drain grate": 0.65,
        "broken glass": 0.75,

        # Path obstructions & barriers
        "road barrier": 0.70,
        "construction barrier": 0.70,
        "jersey barrier": 0.72,
        "guard rail": 0.68,
        "bollard": 0.65,
        "open door": 0.60,
        "scaffolding": 0.70,
        "traffic cone": 0.55,
        "bicycle": 0.65,
        "mountain bike": 0.65,
        "electric scooter": 0.68,

        # Accessibility & human navigation
        "person": 0.55,
        "pedestrian": 0.55,
        "man": 0.52,
        "woman": 0.52,
        "child": 0.60,
        "elderly person": 0.58,
        "police officer": 0.52,
        "construction worker": 0.55,
        "cyclist": 0.65,
        "wheelchair": 0.50,
        "white cane": 0.40,
        "dog": 0.50,
        "guide dog": 0.35,

        # Standard indoor / outdoor items
        "chair": 0.35,
        "table": 0.35,
        "desk": 0.35,
        "tree": 0.40,
        "bench": 0.35,
        "trash can": 0.30,
        "curb": 0.55,
        "curbstone": 0.55,
    }

    def __init__(
        self,
        critical_threshold: float | None = None,
        warning_threshold: float | None = None,
        caution_threshold: float | None = None,
        min_confidence: float | None = None,
        min_hits: int | None = None,
        ground_hazard_min_y_ratio: float | None = None,
    ):
        cfg = load_vision_config()
        h_cfg = cfg.get("hazard_scoring", {})
        f_cfg = cfg.get("filtering", {})

        self.critical_threshold = float(
            critical_threshold if critical_threshold is not None else h_cfg.get("critical_threshold_v2", 0.72)
        )
        self.warning_threshold = float(
            warning_threshold if warning_threshold is not None else h_cfg.get("warning_threshold_v2", 0.50)
        )
        self.caution_threshold = float(
            caution_threshold if caution_threshold is not None else h_cfg.get("caution_threshold_v2", 0.30)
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
        self.background_surface_classes = {
            str(c).lower().strip()
            for c in (h_cfg.get("background_surface_classes") or DEFAULT_BACKGROUND_SURFACES)
        }

    def score_detection(
        self,
        class_name: str,
        confidence: float,
        bbox_xyxy: tuple[float, float, float, float],
        frame_dims: tuple[int, int],
        relative_proximity: float,
        looming_rate: float,
        track_age_frames: int,
        track_id: int | None = None,
        lateral_velocity: float = 0.0,
    ) -> ScoredHazardV2:
        h_img, w_img = max(1, int(frame_dims[0])), max(1, int(frame_dims[1]))
        norm_class = class_name.lower().strip()
        base_risk = self.CLASS_RISK_PROFILES.get(norm_class, 0.25)
        prox = float(np.clip(relative_proximity, 0.0, 1.0))

        if confidence < self.min_confidence:
            return ScoredHazardV2(
                class_name=class_name,
                track_id=track_id,
                hazard_score=0.0,
                hazard_tier="INFO",
                scenario="LOW_CONFIDENCE",
                relative_proximity=prox,
                looming_rate=looming_rate,
                lateral_velocity=lateral_velocity,
                corridor_alignment=0.0,
                confidence=confidence,
                persistence_frames=track_age_frames,
                rationale="Below minimum detection threshold",
                time_to_collision_sec=None,
            )

        # 1. Central walking path corridor alignment [0.0, 1.0]
        cx = (bbox_xyxy[0] + bbox_xyxy[2]) / (2.0 * float(w_img))
        dist_from_center = abs(cx - 0.5)
        corridor_factor = max(0.0, 1.0 - (dist_from_center / 0.4))

        # Walkable background surfaces stay purely informational
        if norm_class in self.background_surface_classes:
            return ScoredHazardV2(
                class_name=class_name,
                track_id=track_id,
                hazard_score=float(np.clip(0.18 * prox + 0.06 * confidence, 0.0, 0.25)),
                hazard_tier="INFO",
                scenario="ENVIRONMENT_INFO",
                relative_proximity=prox,
                looming_rate=0.0,
                lateral_velocity=0.0,
                corridor_alignment=corridor_factor,
                confidence=confidence,
                persistence_frames=track_age_frames,
                rationale=f"Walkable/background surface ({class_name})",
                time_to_collision_sec=None,
            )

        # Ground-hazard ROI gating (suppress sky/upper-wall pothole/curb false positives)
        if norm_class in self.ground_roi_classes and (bbox_xyxy[3] / float(h_img)) < self.ground_hazard_min_y_ratio:
            return ScoredHazardV2(
                class_name=class_name,
                track_id=track_id,
                hazard_score=0.0,
                hazard_tier="INFO",
                scenario="ROI_FILTERED",
                relative_proximity=prox,
                looming_rate=0.0,
                lateral_velocity=0.0,
                corridor_alignment=corridor_factor,
                confidence=confidence,
                persistence_frames=track_age_frames,
                rationale=f"Filtered {class_name}: outside lower road/ground ROI",
                time_to_collision_sec=None,
            )

        confirmed = track_age_frames >= self.min_hits
        persistence_factor = min(1.0, float(track_age_frames) / max(float(self.min_hits + 1), 3.0))
        is_static = norm_class in self.static_road_classes

        if is_static:
            # Static road hazards never receive vehicle velocity/looming penalties
            eff_looming = 0.0
            eff_lateral = 0.0
            looming_factor = 0.0
            lateral_factor = 0.0
            raw_score = (
                0.35 * base_risk +
                0.35 * prox +
                0.20 * corridor_factor +
                0.10 * confidence
            ) * (0.75 + 0.25 * persistence_factor)
            ttc = None
        else:
            eff_looming = looming_rate
            eff_lateral = lateral_velocity
            looming_factor = max(0.0, min(1.0, looming_rate * 2.5))
            lateral_factor = min(1.0, abs(lateral_velocity) * 1.8)

            recede_damp = 0.85 if (looming_rate < -0.05 and prox < 0.70) else 1.0
            raw_score = (
                0.30 * base_risk +
                0.30 * prox +
                0.20 * looming_factor +
                0.10 * corridor_factor +
                0.10 * confidence
            ) * (0.75 + 0.25 * persistence_factor) * recede_damp

            if lateral_factor > 0.4 and prox > 0.5:
                raw_score += 0.15 * lateral_factor

            ttc = None
            if looming_rate > 0.05 and prox > 0.2:
                ttc = max(0.5, round((1.0 - prox) / (looming_rate * 2.0), 1))

        hazard_score = float(np.clip(raw_score, 0.0, 1.0))

        # Scenario identification
        scenario = "ENVIRONMENT_INFO"
        rationale = f"Observed {class_name} at safe distance"

        if norm_class in {"fire", "flame", "open flame", "smoke"}:
            scenario = "FIRE_HAZARD"
            rationale = f"Detected active {class_name} ({confidence*100:.0f}% confidence)"
            hazard_score = max(hazard_score, 0.85)

        elif norm_class in {"stairs", "staircase", "step", "pothole", "trench", "open ditch", "manhole", "curb", "curbstone"}:
            scenario = "TERRAIN_DROP_AHEAD"
            rationale = f"Static {class_name} hazard ahead (proximity: {prox:.2f}, corridor: {corridor_factor:.2f})"
            if prox > 0.5 and corridor_factor > 0.3:
                hazard_score = max(hazard_score, 0.75)

        elif norm_class in {
            "car", "sedan", "suv", "taxi", "police car", "ambulance", "fire truck",
            "truck", "delivery truck", "pickup truck", "semi-trailer",
            "bus", "city bus", "school bus", "motorcycle", "auto-rickshaw",
            "rickshaw", "moped", "scooter", "electric scooter", "train", "subway train", "tram",
        }:
            if eff_looming > 0.08 and corridor_factor > 0.5:
                scenario = "VEHICLE_APPROACHING"
                rationale = f"Rapidly looming {class_name} approaching central path (TTC ~{ttc}s)"
                hazard_score = max(hazard_score, 0.80)
            elif abs(eff_lateral) > 0.15:
                scenario = "VEHICLE_CROSSING_PATH"
                rationale = f"Lateral moving {class_name} crossing travel trajectory"

        elif norm_class in {"person", "pedestrian", "man", "woman", "child", "elderly person", "cyclist"} and corridor_factor > 0.7 and prox > 0.6:
            scenario = "PEDESTRIAN_IN_PATH"
            rationale = f"Person directly in forward walking path (proximity: {prox:.2f})"

        elif norm_class in {"construction barrier", "road barrier", "jersey barrier", "guard rail", "open door", "bollard"} and corridor_factor > 0.6:
            scenario = "PATH_OBSTRUCTION"
            rationale = f"Forward walking corridor obstructed by {class_name}"

        # Assign discrete Hazard Tiers with strict min_hits confirmation gate
        if confirmed and hazard_score >= self.critical_threshold and persistence_factor >= 0.66:
            tier = "CRITICAL"
        elif hazard_score >= self.warning_threshold:
            tier = "WARNING"
        elif hazard_score >= self.caution_threshold:
            tier = "CAUTION"
        else:
            tier = "INFO"

        return ScoredHazardV2(
            class_name=class_name,
            track_id=track_id,
            hazard_score=hazard_score,
            hazard_tier=tier,
            scenario=scenario,
            relative_proximity=prox,
            looming_rate=eff_looming,
            lateral_velocity=eff_lateral,
            corridor_alignment=corridor_factor,
            confidence=confidence,
            persistence_frames=track_age_frames,
            rationale=rationale,
            time_to_collision_sec=ttc,
        )
