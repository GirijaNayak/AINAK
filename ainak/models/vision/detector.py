"""AI AINAK — Vision V1 Object Detector (YOLOv8n + ByteTrack-style Tracking + Hazard Policy)."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
import numpy as np

from ...runtime.events import Detection, ModelEvent
from .config_loader import build_category_threshold_lookup, load_vision_config
from .depth import RelativeDepthEstimator
from .hazard_scorer import ScoredHazard, VisionHazardScorer
from .tracker import ByteTrackStyleTracker, SpatialZoneTracker, filter_detections


class VisionDetector:
    """YOLOv8 detector. The 128-vector summarizes actual normalized detections, not scene geometry."""

    def __init__(
        self,
        weights: str | Path,
        device: str = "cpu",
        confidence: float | None = None,
        iou: float | None = None,
        config_path: str | Path | None = None,
    ):
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(
                f"YOLO weights missing: {path}. Run `python -m ainak.interfaces.cli acquire vision`."
            )
        try:
            # Keep Ultralytics configuration writable inside the project artifacts tree on locked-down Windows profiles.
            os.environ.setdefault("YOLO_CONFIG_DIR", str(path.parent / ".ultralytics"))
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install project dependencies to use vision inference") from exc

        cfg = load_vision_config(config_path)
        v1_cfg = cfg.get("profiles", {}).get("v1", {})
        t_cfg = cfg.get("tracking", {})
        d_cfg = cfg.get("depth_estimation", {})
        h_cfg = cfg.get("hazard_scoring", {})
        s_cfg = h_cfg.get("spatial_hysteresis", {})

        self.config = cfg
        self.model = YOLO(str(path))
        self.device = device
        self.input_size = int(v1_cfg.get("input_size", cfg.get("model", {}).get("input_size", 640)))
        self.confidence = float(
            confidence if confidence is not None else v1_cfg.get("confidence_threshold", 0.35)
        )
        self.iou = float(iou if iou is not None else v1_cfg.get("iou_threshold", 0.45))

        self._filter_cfg = cfg.get("filtering", {})
        self._category_thresholds = build_category_threshold_lookup(cfg, base_confidence=self.confidence)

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
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.input_size,
            verbose=False,
        )[0]
        boxes = result.boxes
        names = result.names
        h, w = frame.shape[:2]

        raw_items: list[dict[str, Any]] = []
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.detach().cpu().numpy().astype(float)
            cls_arr = boxes.cls.detach().cpu().numpy().astype(int)
            conf_arr = boxes.conf.detach().cpu().numpy().astype(float)
            for i in range(len(boxes)):
                coords = (
                    float(xyxy_arr[i, 0]),
                    float(xyxy_arr[i, 1]),
                    float(xyxy_arr[i, 2]),
                    float(xyxy_arr[i, 3]),
                )
                cls_id = int(cls_arr[i])
                raw_items.append({
                    "cls_idx": cls_id,
                    "class_name": str(names[cls_id]),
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

        track_results = self.tracker.update(
            filtered_items,
            timestamp=now,
            frame_shape=(h, w),
            depth_fn=lambda box, shape, cls_n: self.depth_estimator.estimate_proximity(
                box, shape, cls_n, depth_map=depth_map
            ),
        )

        dets: list[Detection] = []
        scored_hazards: list[ScoredHazard] = []
        vector = np.zeros(128, dtype=np.float32)
        labels_payload: list[dict[str, Any]] = []
        num_kept = max(len(filtered_items), 1)

        for item, tr in zip(filtered_items, track_results):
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
            det.hazard_score = hazard.hazard_score
            det.hazard_level = hazard.hazard_level
            dets.append(det)
            scored_hazards.append(hazard)

            # Preserved 128-D fusion representation: COCO-class histogram + geometry statistics
            vector[cls_idx % 80] += conf
            cx = (box[0] + box[2]) / (2.0 * max(w, 1))
            cy = (box[1] + box[3]) / (2.0 * max(h, 1))
            area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]) / max(float(w * h), 1.0))
            vector[80:84] += np.array([cx, cy, area, conf], dtype=np.float32) / num_kept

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
                "horizontal_cue": tr.horizontal_cue,
            })

        if filtered_items:
            vector[:80] /= max(float(vector[:80].sum()), 1e-6)
        latency = (time.perf_counter() - start) * 1000.0

        severity_rank = {"immediate_attention": 4, "caution": 3, "informational": 2, "none": 1}
        highest_hazard = max(
            (h_item.hazard_level for h_item in scored_hazards),
            key=lambda lvl: severity_rank.get(lvl, 0),
            default="none",
        )

        metadata = {
            "tracked_objects_count": len(dets),
            "confirmed_tracks_count": sum(1 for tr in track_results if tr.confirmed),
            "filtered_out_count": filtered_count,
            "max_hazard_score": max((h_item.hazard_score for h_item in scored_hazards), default=0.0),
            "highest_hazard_level": highest_hazard,
            "urgent_hazards": [
                h_item.rationale for h_item in scored_hazards if h_item.hazard_level == "immediate_attention"
            ],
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
