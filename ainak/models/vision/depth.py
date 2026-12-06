"""Relative depth estimation and temporal motion cues for monocular vision.

NOTE: Monocular depth cues (both geometric perspective proxy and optional dense
relative depth maps) represent relative optical proximity in [0.0, 1.0], not metric
ground-truth physical distance in meters or collision guarantees.
"""
from __future__ import annotations

import math
import numpy as np


BACKGROUND_SURFACES: frozenset[str] = frozenset({
    "sidewalk", "pavement", "road", "street", "asphalt",
    "floor", "carpet", "mat", "wall", "ceiling",
    "grass", "lawn", "flower bed",
})


class RelativeDepthEstimator:
    """Estimates normalized relative proximity [0.0 = distant, 1.0 = highly proximate].

    Supports:
    1. Perspective geometric proxy combining angular extent, ground-plane contact
       position below the horizon, and category-specific scale priors.
    2. Optional dense relative depth map interior-crop sampling (central 40-60%
       trimmed statistics) to prevent background bleed-through on pedestrians,
       bicycles, or windshields.
    """

    CLASS_SCALE_PRIORS: dict[str, float] = {
        # Large vehicles
        "bus": 1.35,
        "city bus": 1.35,
        "school bus": 1.35,
        "truck": 1.30,
        "delivery truck": 1.25,
        "pickup truck": 1.20,
        "semi-trailer": 1.40,
        "train": 1.50,
        "subway train": 1.50,
        "tram": 1.40,
        # Medium vehicles
        "car": 1.10,
        "sedan": 1.10,
        "suv": 1.15,
        "taxi": 1.10,
        "police car": 1.10,
        "ambulance": 1.20,
        "fire truck": 1.30,
        "auto-rickshaw": 1.00,
        "rickshaw": 0.95,
        "motorcycle": 1.00,
        "moped": 0.95,
        "scooter": 0.90,
        "electric scooter": 0.90,
        "bicycle": 0.90,
        "mountain bike": 0.90,
        # People & accessibility aids
        "person": 0.85,
        "pedestrian": 0.85,
        "man": 0.85,
        "woman": 0.85,
        "child": 0.75,
        "cyclist": 0.90,
        "police officer": 0.85,
        "construction worker": 0.85,
        "wheelchair": 0.85,
        "motorized wheelchair": 0.90,
        "white cane": 0.65,
        # Static road & terrain hazards
        "pothole": 0.95,
        "trench": 1.00,
        "open ditch": 1.00,
        "manhole": 0.85,
        "drain grate": 0.80,
        "stairs": 0.95,
        "staircase": 0.95,
        "step": 0.85,
        "curb": 0.80,
        "curbstone": 0.80,
        "road barrier": 0.90,
        "construction barrier": 0.90,
        "jersey barrier": 0.95,
        "guard rail": 0.85,
        "bollard": 0.75,
        "traffic cone": 0.65,
        "broken glass": 0.70,
        # Fire / active threats
        "fire": 1.10,
        "flame": 1.10,
        "open flame": 1.10,
        "smoke": 1.00,
        # Street furniture & indoor objects
        "traffic light": 0.70,
        "stop sign": 0.70,
        "bench": 0.70,
        "chair": 0.60,
        "fire hydrant": 0.60,
        "dog": 0.60,
        # Walkable / background surfaces (bounded so large areas do not saturate)
        "sidewalk": 0.25,
        "pavement": 0.25,
        "road": 0.25,
        "street": 0.25,
        "asphalt": 0.25,
        "floor": 0.25,
        "wall": 0.25,
    }

    def __init__(
        self,
        horizon_ratio: float = 0.40,
        interior_crop_ratio: float = 0.50,
        trim_percentiles: tuple[float, float] = (20.0, 80.0),
    ):
        self.horizon_ratio = float(horizon_ratio)
        self.interior_crop_ratio = float(np.clip(interior_crop_ratio, 0.25, 0.80))
        self.trim_percentiles = (float(trim_percentiles[0]), float(trim_percentiles[1]))

    def sample_depth_map_interior(
        self,
        depth_map: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
    ) -> float:
        """Sample trimmed median from the central 40-60% interior crop of a depth map.

        Expects normalized relative depth where higher values indicate closer proximity
        (0.0 = far, 1.0 = near). Trimming outer edges and extreme percentiles prevents
        background bleed-through on thin/hollow objects (pedestrians, bicycles, windshields).
        """
        if depth_map is None or depth_map.ndim < 2 or depth_map.size == 0:
            return 0.0
        dh, dw = depth_map.shape[:2]
        x1 = max(0, min(dw - 1, int(round(bbox_xyxy[0]))))
        y1 = max(0, min(dh - 1, int(round(bbox_xyxy[1]))))
        x2 = max(x1 + 1, min(dw, int(round(bbox_xyxy[2]))))
        y2 = max(y1 + 1, min(dh, int(round(bbox_xyxy[3]))))

        bw = x2 - x1
        bh = y2 - y1
        margin_x = int(bw * (1.0 - self.interior_crop_ratio) * 0.5)
        margin_y = int(bh * (1.0 - self.interior_crop_ratio) * 0.5)
        ix1 = min(x2 - 1, x1 + margin_x)
        iy1 = min(y2 - 1, y1 + margin_y)
        ix2 = max(ix1 + 1, x2 - margin_x)
        iy2 = max(iy1 + 1, y2 - margin_y)

        patch = np.asarray(depth_map[iy1:iy2, ix1:ix2], dtype=np.float32).reshape(-1)
        finite = patch[np.isfinite(patch)]
        if finite.size == 0:
            return 0.0

        lo_p, hi_p = self.trim_percentiles
        if finite.size >= 5 and 0.0 <= lo_p < hi_p <= 100.0:
            lo_v, hi_v = np.percentile(finite, [lo_p, hi_p])
            trimmed = finite[(finite >= lo_v) & (finite <= hi_v)]
            if trimmed.size > 0:
                return float(np.clip(np.median(trimmed), 0.0, 1.0))

        return float(np.clip(np.median(finite), 0.0, 1.0))

    def estimate_proximity(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        frame_shape: tuple[int, int],
        class_name: str = "object",
        depth_map: np.ndarray | None = None,
    ) -> float:
        """Calculate normalized relative proximity score in [0.0, 1.0]."""
        h, w = frame_shape[:2]
        if h <= 0 or w <= 0:
            return 0.0

        norm_cls = class_name.lower().strip()
        x1, y1, x2, y2 = bbox_xyxy
        box_w = max(0.0, x2 - x1)
        box_h = max(0.0, y2 - y1)
        area_ratio = min(1.0, (box_w * box_h) / float(w * h))

        # Angular extent cue (square-root of area ratio is proportional to apparent angle)
        angular_cue = math.sqrt(max(0.0, area_ratio))

        # Ground-plane perspective cue: lower bottom edge -> closer on ground plane
        bottom_y = max(0.0, min(1.0, y2 / float(h)))
        perspective_cue = max(0.0, (bottom_y - self.horizon_ratio) / max(1.0 - self.horizon_ratio, 1e-6))

        prior = self.CLASS_SCALE_PRIORS.get(norm_cls, 0.75)

        if norm_cls in BACKGROUND_SURFACES:
            # Walkable surfaces occupy large frame areas; bound proxy so they do not saturate to 1.0
            geom_proxy = float(np.clip(0.25 * angular_cue + 0.15 * perspective_cue, 0.0, 0.45))
        else:
            combined = (0.55 * angular_cue * prior) + (0.45 * perspective_cue * angular_cue)
            geom_proxy = float(np.clip(combined * 1.8, 0.0, 1.0))

        if depth_map is not None:
            dense_proxy = self.sample_depth_map_interior(depth_map, bbox_xyxy)
            return float(np.clip(0.70 * dense_proxy + 0.30 * geom_proxy, 0.0, 1.0))

        return geom_proxy
