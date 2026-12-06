"""AI AINAK — Vision V2 Expanded Object Detector (YOLO-World Open Vocabulary)

Expands the visual detection vocabulary from 80 COCO categories to 251
accessibility, everyday navigation, infrastructure, and hazard categories.

Preserves 100% compatibility with AINAK's 128-D runtime ModelEvent interface
and 256-D V2 Transformer feature contract (251 class scores + 5 spatial metrics).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any
import numpy as np

from ...runtime.events import Detection, ModelEvent
from .config_loader import build_category_threshold_lookup, load_vision_config
from .depth import RelativeDepthEstimator
from .hazard_scorer import ScoredHazard, VisionHazardScorer
from .tracker import (
    ByteTrackStyleTracker,
    SpatialZoneTracker,
    SynonymGroupNMS,
    filter_detections,
)
from .v2_hazard_engine import ContextualHazardEngineV2

ROOT = Path(__file__).resolve().parent.parent.parent.parent
CLASSES_JSON_PATH = ROOT / "artifacts" / "v2" / "vision" / "yolo_world_classes.json"

# 251 Curated Accessibility, Navigation, Everyday & Hazard Categories (indices 0..250)
EXPANDED_OBJECT_CLASSES: list[str] = [
    # 1. Everyday personal objects
    "keys", "wallet", "purse", "backpack", "handbag", "suitcase", "umbrella",
    "eyeglasses", "sunglasses", "cell phone", "laptop", "tablet", "charger",
    "power bank", "cable", "headphones", "earphones", "watch", "water bottle",
    "thermos", "mug", "cup", "glass", "plate", "bowl", "fork", "spoon", "knife",
    "scissors", "pen", "pencil", "notebook", "book", "paper", "toothbrush",
    "toothpaste", "soap", "towel", "comb", "hairbrush", "mirror", "tissue box",
    "pills", "medicine bottle",

    # 2. Furniture and indoor infrastructure
    "door", "closed door", "open door", "door handle", "window", "window blinds",
    "stairs", "staircase", "step", "curb", "ramp", "handrail", "railing",
    "floor", "carpet", "mat", "wall", "ceiling", "pillar", "table", "dining table",
    "coffee table", "desk", "chair", "office chair", "armchair", "stool", "bench",
    "sofa", "couch", "bed", "mattress", "pillow", "blanket", "wardrobe", "cupboard",
    "cabinet", "drawer", "shelf", "bookshelf", "refrigerator", "freezer", "microwave",
    "oven", "stove", "toaster", "sink", "faucet", "dishwasher", "washing machine",
    "dryer", "trash can", "dustbin", "recycling bin", "ceiling fan", "stand fan",
    "air conditioner", "heater", "radiator", "lamp", "floor lamp", "light switch",
    "electrical outlet", "television", "monitor", "keyboard", "mouse", "printer",
    "clock", "wall clock", "curtain",

    # 3. Outdoor streetscape and navigation
    "streetlight", "street lamp", "traffic light", "pedestrian signal", "traffic sign",
    "stop sign", "yield sign", "speed limit sign", "street sign", "signboard",
    "billboard", "traffic cone", "bollard", "road barrier", "jersey barrier",
    "guard rail", "pothole", "manhole", "drain grate", "fire hydrant", "utility pole",
    "telephone pole", "tree", "tree trunk", "bush", "hedge", "grass", "lawn",
    "flower bed", "sidewalk", "crosswalk", "pedestrian crossing", "road", "street",
    "asphalt", "pavement", "road divider", "curbstone", "fence", "wooden fence",
    "chain link fence", "gate", "turnstile", "park bench", "bus stop", "bus shelter",
    "mailbox", "bicycle rack", "parking meter",

    # 4. Vehicles and transportation
    "car", "sedan", "suv", "taxi", "police car", "ambulance", "fire truck", "bus",
    "school bus", "city bus", "truck", "delivery truck", "pickup truck", "semi-trailer",
    "motorcycle", "moped", "scooter", "electric scooter", "bicycle", "mountain bike",
    "auto-rickshaw", "rickshaw", "golf cart", "forklift", "tractor", "train",
    "subway train", "tram", "trolley", "train track", "railroad crossing",

    # 5. People and accessibility aids
    "person", "pedestrian", "man", "woman", "child", "baby", "toddler",
    "elderly person", "police officer", "construction worker", "cyclist",
    "wheelchair", "motorized wheelchair", "walking stick", "white cane", "crutches",
    "walker", "rollator", "stroller", "pram", "service dog", "guide dog", "dog",
    "cat", "pet", "elevator", "escalator", "moving walkway", "tactile paving",
    "braille sign", "accessible entrance",

    # 6. Hazards and safety threats
    "fire", "flame", "open flame", "smoke", "fire extinguisher", "broken glass",
    "sharp knife", "saw", "hammer", "drill", "power tool", "exposed wire",
    "electrical wire", "power line", "wet floor sign", "caution tape",
    "construction equipment", "excavator", "bulldozer", "crane", "scaffolding",
    "trench", "open ditch", "moving machinery", "industrial equipment"
]


def build_v2_feature_vector(
    items: list[dict[str, Any]],
    frame_shape: tuple[int, int],
    class_to_idx: dict[str, int] | None = None,
) -> np.ndarray:
    """Build the canonical 256-D V2 Transformer vision feature vector.

    Layout:
      - vec[0:251]: max detection confidence per class index 0..250
      - vec[251:256]: [cx, cy, area_ratio, corridor_alignment, max_conf] for top detection
    """
    vec = np.zeros(256, dtype=np.float32)
    if not items:
        return vec

    h_img = max(1, int(frame_shape[0]))
    w_img = max(1, int(frame_shape[1]))
    lookup = class_to_idx or {name.lower(): idx for idx, name in enumerate(EXPANDED_OBJECT_CLASSES)}

    top_item = None
    max_conf = -1.0
    for item in items:
        conf = float(item["confidence"])
        cid = item.get("cls_idx")
        if cid is None:
            cid = lookup.get(str(item["class_name"]).lower().strip(), -1)
        if 0 <= int(cid) < 251:
            vec[int(cid)] = max(vec[int(cid)], conf)
        if conf > max_conf:
            max_conf = conf
            top_item = item

    if top_item is not None:
        x1, y1, x2, y2 = top_item["bbox_xyxy"]
        cx = float((x1 + x2) / (2.0 * float(w_img)))
        cy = float((y1 + y2) / (2.0 * float(h_img)))
        area = float(max(0.0, (x2 - x1) * (y2 - y1)) / float(w_img * h_img))
        corridor = float(max(0.0, 1.0 - abs(cx - 0.5) / 0.4))
        vec[251:256] = np.array([cx, cy, area, corridor, float(max_conf)], dtype=np.float32)

    return vec


class VisionDetectorV2:
    """Expanded Open-Vocabulary Vision Detector using YOLO-World v2.

    Recognizes 251 categories, performs category-calibrated filtering and
    specificity-aware synonym NMS, tracks objects with ByteTrack-style
    two-stage association and EMA smoothing, and preserves both 128-D and
    256-D multimodal fusion contracts.
    """

    def __init__(
        self,
        weights: str | Path = "yolov8s-worldv2.pt",
        device: str = "cpu",
        confidence: float | None = None,
        iou: float | None = None,
        categories: list[str] | None = None,
        config_path: str | Path | None = None,
    ):
        path = Path(weights)
        try:
            os.environ.setdefault("YOLO_CONFIG_DIR", str((ROOT / "artifacts" / "vision" / ".ultralytics")))
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics required for Vision V2 detector") from exc

        cfg = load_vision_config(config_path)
        v2_cfg = cfg.get("profiles", {}).get("v2", {})
        t_cfg = cfg.get("tracking", {})
        d_cfg = cfg.get("depth_estimation", {})
        h_cfg = cfg.get("hazard_scoring", {})
        s_cfg = h_cfg.get("spatial_hysteresis", {})
        syn_cfg = cfg.get("synonym_nms", {})

        self.config = cfg
        self.device = device
        self.input_size = int(v2_cfg.get("input_size", cfg.get("model", {}).get("input_size", 640)))
        self.confidence = float(
            confidence if confidence is not None else v2_cfg.get("confidence_threshold", 0.25)
        )
        self.iou = float(iou if iou is not None else v2_cfg.get("iou_threshold", 0.45))

        if categories is not None:
            self.categories = list(categories)
        elif CLASSES_JSON_PATH.is_file():
            with open(CLASSES_JSON_PATH, "r", encoding="utf-8") as f:
                loaded_classes = json.load(f).get("classes")
            self.categories = list(loaded_classes) if loaded_classes else list(EXPANDED_OBJECT_CLASSES)
        else:
            self.categories = list(EXPANDED_OBJECT_CLASSES)
            CLASSES_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(CLASSES_JSON_PATH, "w", encoding="utf-8") as f:
                json.dump({
                    "count": len(self.categories),
                    "classes": self.categories,
                    "framework": "ultralytics-yolo-worldv2",
                    "model_size": "small",
                }, f, indent=2)

        self._class_to_idx = {name.lower().strip(): idx for idx, name in enumerate(self.categories)}
        self._filter_cfg = cfg.get("filtering", {})
        self._category_thresholds = build_category_threshold_lookup(cfg, base_confidence=self.confidence)
        self._predict_conf = min(
            [self.confidence] + [v for v in self._category_thresholds.values()]
        ) if self._category_thresholds else self.confidence

        weights_target = path if path.is_file() else "yolov8s-worldv2.pt"
        self.model = YOLO(str(weights_target))
        self.model.set_classes(self.categories)

        self.synonym_nms = SynonymGroupNMS(
            groups=syn_cfg.get("groups", []),
            iou_threshold=float(syn_cfg.get("iou_threshold", 0.70)),
            confidence_margin=float(syn_cfg.get("confidence_margin", 0.15)),
            enabled=bool(syn_cfg.get("enabled", True)),
        )

        trim_pcts = d_cfg.get("trim_percentiles", [20.0, 80.0])
        self.depth_estimator = RelativeDepthEstimator(
            horizon_ratio=float(d_cfg.get("horizon_ratio", 0.40)),
            interior_crop_ratio=float(d_cfg.get("interior_crop_ratio", 0.50)),
            trim_percentiles=(float(trim_pcts[0]), float(trim_pcts[1])),
        )
        self.hazard_scorer = VisionHazardScorer(
            immediate_threshold=float(h_cfg.get("immediate_threshold", 0.68)),
            caution_threshold=float(h_cfg.get("caution_threshold", 0.42)),
            min_confidence=self.confidence,
            min_hits=int(h_cfg.get("min_hits", t_cfg.get("min_hits", 2))),
            ground_hazard_min_y_ratio=float(self._filter_cfg.get("ground_hazard_min_y_ratio", 0.40)),
        )
        self.v2_hazard_engine = ContextualHazardEngineV2(
            critical_threshold=float(h_cfg.get("critical_threshold_v2", 0.72)),
            warning_threshold=float(h_cfg.get("warning_threshold_v2", 0.50)),
            caution_threshold=float(h_cfg.get("caution_threshold_v2", 0.30)),
            min_confidence=self.confidence,
            min_hits=int(h_cfg.get("min_hits", t_cfg.get("min_hits", 2))),
            ground_hazard_min_y_ratio=float(self._filter_cfg.get("ground_hazard_min_y_ratio", 0.40)),
        )
        self.zone_tracker = SpatialZoneTracker(
            left_boundary=float(s_cfg.get("left_boundary", 1.0 / 3.0)),
            right_boundary=float(s_cfg.get("right_boundary", 2.0 / 3.0)),
            margin=float(s_cfg.get("margin", 0.04)),
        )
        self.tracker = ByteTrackStyleTracker(
            iou_threshold=float(t_cfg.get("iou_threshold", 0.30)),
            high_conf_threshold=float(t_cfg.get("high_conf_threshold", 0.35)),
            low_conf_threshold=float(t_cfg.get("low_conf_threshold", 0.15)),
            max_age_seconds=float(t_cfg.get("max_age_seconds", 1.0)),
            max_lost_frames=int(t_cfg.get("max_lost_frames", 5)),
            min_hits=int(t_cfg.get("min_hits", 2)),
            ema_alpha=float(t_cfg.get("ema_alpha", 0.60)),
            depth_ema_alpha=float(t_cfg.get("depth_ema_alpha", 0.50)),
            zone_tracker=self.zone_tracker,
        )
        self.last_feature_256: np.ndarray = np.zeros(256, dtype=np.float32)

    def reset_tracker(self) -> None:
        """Reset all ephemeral temporal track state between independent streams."""
        self.tracker.reset()

    def infer(
        self,
        frame: np.ndarray,
        timestamp: float | None = None,
        depth_map: np.ndarray | None = None,
    ) -> tuple[list[Detection], ModelEvent, Any]:
        now = time.time() if timestamp is None else float(timestamp)
        start = time.perf_counter()

        result = self.model.predict(
            frame,
            device=self.device,
            conf=self._predict_conf,
            iou=self.iou,
            imgsz=self.input_size,
            verbose=False,
        )[0]

        boxes = result.boxes
        h, w = frame.shape[:2]

        raw_items: list[dict[str, Any]] = []
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.detach().cpu().numpy().astype(float)
            cls_arr = boxes.cls.detach().cpu().numpy().astype(int)
            conf_arr = boxes.conf.detach().cpu().numpy().astype(float)
            for i in range(len(boxes)):
                cls_idx = int(cls_arr[i])
                class_name = self.categories[cls_idx] if cls_idx < len(self.categories) else f"object_{cls_idx}"
                coords = (
                    float(xyxy_arr[i, 0]),
                    float(xyxy_arr[i, 1]),
                    float(xyxy_arr[i, 2]),
                    float(xyxy_arr[i, 3]),
                )
                raw_items.append({
                    "cls_idx": cls_idx,
                    "class_name": class_name,
                    "confidence": float(conf_arr[i]),
                    "bbox_xyxy": coords,
                })

        filtered_items, filtered_count = filter_detections(
            raw_items,
            (h, w),
            category_thresholds=self._category_thresholds,
            default_confidence=self.confidence,
            filter_cfg=self._filter_cfg,
        )
        dedup_items, synonym_suppressed = self.synonym_nms.suppress(filtered_items)

        track_results = self.tracker.update(
            dedup_items,
            timestamp=now,
            frame_shape=(h, w),
            depth_fn=lambda box, shape, cls_n: self.depth_estimator.estimate_proximity(
                box, shape, cls_n, depth_map=depth_map
            ),
        )

        dets: list[Detection] = []
        scored_hazards: list[ScoredHazard] = []
        v2_scored_list = []
        vector = np.zeros(128, dtype=np.float32)
        labels_payload: list[dict[str, Any]] = []
        num_kept = max(len(dedup_items), 1)
        smoothed_items_for_256: list[dict[str, Any]] = []

        for item, tr in zip(dedup_items, track_results):
            cls_idx = int(item["cls_idx"])
            conf = float(item["confidence"])
            box = tr.smoothed_bbox
            det = Detection(
                class_name=item["class_name"],
                confidence=conf,
                bbox_xyxy=box,
                timestamp=now,
                track_id=tr.track_id,
                relative_depth=tr.relative_depth,
                delta_depth=tr.delta_depth,
                track_age_frames=tr.track_age_frames,
            )

            hazard = self.hazard_scorer.score_detection(
                class_name=det.class_name,
                confidence=det.confidence,
                relative_depth=tr.relative_depth,
                delta_depth=tr.delta_depth,
                horizontal_cue=tr.horizontal_cue,
                track_age_frames=tr.track_age_frames,
                track_id=tr.track_id,
                bbox_xyxy=box,
                frame_dims=(h, w),
                looming_rate=tr.looming_rate,
            )
            v2_hazard = self.v2_hazard_engine.score_detection(
                class_name=det.class_name,
                confidence=det.confidence,
                bbox_xyxy=box,
                frame_dims=(h, w),
                relative_proximity=tr.relative_depth,
                looming_rate=tr.looming_rate,
                track_age_frames=tr.track_age_frames,
                track_id=tr.track_id,
                lateral_velocity=tr.lateral_velocity,
            )
            det.hazard_score = hazard.hazard_score
            det.hazard_level = hazard.hazard_level
            dets.append(det)
            scored_hazards.append(hazard)
            v2_scored_list.append(v2_hazard)

            # Preserved 128-D runtime feature projection
            vector[cls_idx % 80] += conf
            cx = (box[0] + box[2]) / (2.0 * max(w, 1))
            cy = (box[1] + box[3]) / (2.0 * max(h, 1))
            area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]) / max(float(w * h), 1.0))
            vector[80:84] += np.array([cx, cy, area, conf], dtype=np.float32) / num_kept

            smoothed_items_for_256.append({
                "cls_idx": cls_idx,
                "class_name": det.class_name,
                "confidence": conf,
                "bbox_xyxy": box,
            })

            labels_payload.append({
                "class": det.class_name,
                "confidence": det.confidence,
                "bbox_xyxy": det.bbox_xyxy,
                "track_id": det.track_id,
                "track_age_frames": det.track_age_frames,
                "confirmed": tr.confirmed,
                "relative_depth": det.relative_depth,
                "delta_depth": det.delta_depth,
                "looming_rate": tr.looming_rate,
                "lateral_velocity": tr.lateral_velocity,
                "hazard_score": det.hazard_score,
                "hazard_level": det.hazard_level,
                "v2_hazard_tier": v2_hazard.hazard_tier,
                "v2_hazard_scenario": v2_hazard.scenario,
                "v2_hazard_score": v2_hazard.hazard_score,
                "ttc_sec": v2_hazard.time_to_collision_sec,
                "horizontal_cue": tr.horizontal_cue,
            })

        if dedup_items:
            vector[:80] /= max(float(vector[:80].sum()), 1e-6)

        vector[84] = max((h_item.hazard_score for h_item in scored_hazards), default=0.0)
        vector[85] = float(len(dets)) / 20.0
        vector[86] = sum(1 for h_item in scored_hazards if h_item.relative_depth > 0.6) / max(len(dets), 1)

        self.last_feature_256 = build_v2_feature_vector(
            smoothed_items_for_256,
            (h, w),
            class_to_idx=self._class_to_idx,
        )

        latency = (time.perf_counter() - start) * 1000.0

        severity_rank = {"immediate_attention": 4, "caution": 3, "informational": 2, "none": 1}
        highest_hazard = max(
            (h_item.hazard_level for h_item in scored_hazards),
            key=lambda lvl: severity_rank.get(lvl, 0),
            default="none",
        )
        v2_rank = {"CRITICAL": 4, "WARNING": 3, "CAUTION": 2, "INFO": 1}
        highest_v2_tier = max(
            (vh.hazard_tier for vh in v2_scored_list),
            key=lambda t: v2_rank.get(t, 0),
            default="INFO",
        )

        metadata = {
            "tracked_objects_count": len(dets),
            "confirmed_tracks_count": sum(1 for tr in track_results if tr.confirmed),
            "filtered_out_count": filtered_count,
            "synonym_duplicates_suppressed": synonym_suppressed,
            "max_hazard_score": max((h_item.hazard_score for h_item in scored_hazards), default=0.0),
            "highest_hazard_level": highest_hazard,
            "highest_v2_tier": highest_v2_tier,
            "urgent_hazards": [
                h_item.rationale for h_item in scored_hazards if h_item.hazard_level == "immediate_attention"
            ],
            "supported_vocabulary_size": len(self.categories),
            "v2_feature_dim": 256,
        }

        event = ModelEvent(
            modality="vision",
            timestamp=now,
            feature=vector,
            confidence=max((d.confidence for d in dets), default=0.0),
            labels=labels_payload,
            available=True,
            latency_ms=latency,
            metadata=metadata,
        )

        return dets, event, result.plot()

    @staticmethod
    def camera_horizontal_cue(detection: Detection, image_width: int) -> str:
        center = (detection.bbox_xyxy[0] + detection.bbox_xyxy[2]) / 2.0
        return "left" if center < image_width / 3.0 else "right" if center > 2.0 * image_width / 3.0 else "center"
