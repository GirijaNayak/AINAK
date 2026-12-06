"""Unit tests for Phase 1 AI AINAK Vision precision, stability, depth, and hazard upgrades."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from ainak.models.vision.config_loader import build_category_threshold_lookup, load_vision_config
from ainak.models.vision.depth import RelativeDepthEstimator
from ainak.models.vision.hazard_scorer import VisionHazardScorer
from ainak.models.vision.tracker import (
    ByteTrackStyleTracker,
    SpatialZoneTracker,
    SynonymGroupNMS,
    filter_detections,
)
from ainak.models.vision.v2_detector import EXPANDED_OBJECT_CLASSES, build_v2_feature_vector
from ainak.models.vision.v2_hazard_engine import ContextualHazardEngineV2

ROOT = Path(__file__).resolve().parent.parent.parent


def test_vision_config_and_251_class_contract_intact():
    cfg = load_vision_config()
    assert cfg["profiles"]["v1"]["input_size"] == 640
    assert cfg["profiles"]["v2"]["confidence_threshold"] == 0.25
    assert cfg["synonym_nms"]["iou_threshold"] == 0.70
    assert cfg["tracking"]["min_hits"] >= 2

    classes_path = ROOT / "artifacts" / "v2" / "vision" / "yolo_world_classes.json"
    data = json.loads(classes_path.read_text(encoding="utf-8"))
    assert data["count"] == 251
    assert data["classes"] == EXPANDED_OBJECT_CLASSES

    vec = build_v2_feature_vector(
        [{"class_name": "pothole", "confidence": 0.77, "bbox_xyxy": (200.0, 400.0, 320.0, 460.0)}],
        frame_shape=(480, 640),
    )
    assert vec.shape == (256,)
    pothole_idx = EXPANDED_OBJECT_CLASSES.index("pothole")
    assert np.isclose(vec[pothole_idx], 0.77, atol=1e-5)
    assert vec[255] == np.float32(0.77)


def test_roi_geometry_and_per_category_filtering():
    cfg = load_vision_config()
    thresholds = build_category_threshold_lookup(cfg, base_confidence=0.25)
    frame_shape = (1000, 1000)

    raw = [
        # Micro-box (should be filtered)
        {"class_name": "person", "confidence": 0.90, "bbox_xyxy": (100.0, 100.0, 108.0, 108.0)},
        # Extreme aspect ratio sliver (should be filtered)
        {"class_name": "car", "confidence": 0.85, "bbox_xyxy": (10.0, 10.0, 500.0, 30.0)},
        # Sky-region pothole (y2/h = 0.25 < 0.40 -> should be filtered)
        {"class_name": "pothole", "confidence": 0.80, "bbox_xyxy": (400.0, 100.0, 520.0, 250.0)},
        # Valid road-region pothole (y2/h = 0.85 >= 0.40 -> kept)
        {"class_name": "pothole", "confidence": 0.30, "bbox_xyxy": (400.0, 750.0, 540.0, 850.0)},
        # Low-conf background surface (0.40 < 0.55 -> filtered)
        {"class_name": "sidewalk", "confidence": 0.40, "bbox_xyxy": (0.0, 600.0, 1000.0, 1000.0)},
        # Low-conf small accessory (0.33 < 0.42 -> filtered)
        {"class_name": "sunglasses", "confidence": 0.33, "bbox_xyxy": (200.0, 200.0, 260.0, 230.0)},
    ]

    kept, filtered_count = filter_detections(
        raw, frame_shape, category_thresholds=thresholds, default_confidence=0.25, filter_cfg=cfg["filtering"]
    )
    assert filtered_count == 5
    assert len(kept) == 1
    assert kept[0]["class_name"] == "pothole"


def test_specificity_aware_synonym_nms():
    cfg = load_vision_config()
    syn = SynonymGroupNMS(**cfg["synonym_nms"])

    # Overlapping person synonyms within confidence margin (0.15):
    # "police officer" has higher specificity than "pedestrian" > "person" > "man"
    box = (100.0, 200.0, 250.0, 600.0)
    items = [
        {"class_name": "person", "confidence": 0.50, "bbox_xyxy": box},
        {"class_name": "pedestrian", "confidence": 0.48, "bbox_xyxy": (102.0, 202.0, 248.0, 598.0)},
        {"class_name": "man", "confidence": 0.46, "bbox_xyxy": (101.0, 201.0, 249.0, 599.0)},
        {"class_name": "police officer", "confidence": 0.43, "bbox_xyxy": (103.0, 200.0, 247.0, 595.0)},
        # Separate bus object should remain untouched
        {"class_name": "bus", "confidence": 0.75, "bbox_xyxy": (400.0, 100.0, 750.0, 550.0)},
    ]

    dedup, suppressed = syn.suppress(items)
    names = {d["class_name"] for d in dedup}
    assert suppressed == 3
    assert names == {"police officer", "bus"}

    # When confidence gap exceeds margin (0.85 vs 0.40 > 0.15), keep high-confidence label
    items_big_gap = [
        {"class_name": "person", "confidence": 0.85, "bbox_xyxy": box},
        {"class_name": "police officer", "confidence": 0.40, "bbox_xyxy": box},
    ]
    dedup_gap, _ = syn.suppress(items_big_gap)
    assert len(dedup_gap) == 1
    assert dedup_gap[0]["class_name"] == "person"


def test_tracker_timestamp_reset_occlusion_and_ema_smoothing():
    depth_est = RelativeDepthEstimator()
    tracker = ByteTrackStyleTracker(
        iou_threshold=0.30,
        high_conf_threshold=0.35,
        low_conf_threshold=0.15,
        max_age_seconds=1.0,
        max_lost_frames=4,
        min_hits=2,
        ema_alpha=0.50,
    )
    shape = (720, 1280)
    det_box = [{"class_name": "car", "confidence": 0.80, "bbox_xyxy": (400.0, 300.0, 600.0, 500.0)}]

    # Frame 0 @ t=0.0 -> unconfirmed (age=1)
    r0 = tracker.update(det_box, timestamp=0.0, frame_shape=shape, depth_fn=depth_est.estimate_proximity)
    assert r0[0].track_age_frames == 1
    assert r0[0].confirmed is False
    tid = r0[0].track_id

    # Frame 1 @ t=0.1 -> confirmed (age=2)
    r1 = tracker.update(det_box, timestamp=0.1, frame_shape=shape, depth_fn=depth_est.estimate_proximity)
    assert r1[0].track_id == tid
    assert r1[0].track_age_frames == 2
    assert r1[0].confirmed is True

    # Frame 2 @ t=0.2 -> brief 1-frame occlusion (0 detections)
    r2 = tracker.update([], timestamp=0.2, frame_shape=shape, depth_fn=depth_est.estimate_proximity)
    assert r2 == []

    # Frame 3 @ t=0.3 -> object reappears with slight confidence dip (0.28 in ByteTrack Stage 2) and jitter
    reappear = [{"class_name": "car", "confidence": 0.28, "bbox_xyxy": (420.0, 300.0, 620.0, 500.0)}]
    r3 = tracker.update(reappear, timestamp=0.3, frame_shape=shape, depth_fn=depth_est.estimate_proximity)
    assert r3[0].track_id == tid
    assert r3[0].track_age_frames == 3
    # EMA smoothed x1 should sit between 400 and 420 (not raw 420)
    assert 405.0 <= r3[0].smoothed_bbox[0] <= 415.0

    # Non-monotonic timestamp reset (new video starting at t=0.0) must clear tracks & zero delta_depth/looming
    r_reset = tracker.update(det_box, timestamp=0.0, frame_shape=shape, depth_fn=depth_est.estimate_proximity)
    assert r_reset[0].track_age_frames == 1
    assert r_reset[0].delta_depth == 0.0
    assert r_reset[0].looming_rate == 0.0


def test_depth_interior_crop_and_surface_saturation_guard():
    depth_est = RelativeDepthEstimator(interior_crop_ratio=0.50, trim_percentiles=(20.0, 80.0))

    # Synthetic 100x100 depth map: background/corners = 0.05, foreground object interior = 0.85
    depth_map = np.full((100, 100), 0.05, dtype=np.float32)
    depth_map[30:70, 35:65] = 0.85

    sampled = depth_est.sample_depth_map_interior(depth_map, (20.0, 20.0, 80.0, 80.0))
    assert np.isclose(sampled, 0.85, atol=1e-4)

    # Large sidewalk surface must not saturate proximity to 1.0
    sidewalk_prox = depth_est.estimate_proximity((0.0, 600.0, 1080.0, 1080.0), (1080, 1080), "sidewalk")
    assert sidewalk_prox < 0.50


def test_static_pothole_vs_dynamic_vehicle_and_confirmation_gate():
    scorer = VisionHazardScorer(min_hits=2)
    engine = ContextualHazardEngineV2(min_hits=2)
    dims = (720, 1280)

    # 1. Sky-region pothole rejected in both scorers
    s_sky = scorer.score_detection("pothole", 0.90, 0.40, 0.0, "center", 3, bbox_xyxy=(500, 50, 650, 150), frame_dims=dims)
    v_sky = engine.score_detection("pothole", 0.90, (500, 50, 650, 150), dims, 0.40, 0.0, 3)
    assert s_sky.hazard_level == "none" and s_sky.hazard_score == 0.0
    assert v_sky.scenario == "ROI_FILTERED" and v_sky.hazard_score == 0.0

    # 2. Static pothole must ignore moving-vehicle velocity/looming penalties
    pothole_box = (540.0, 500.0, 740.0, 620.0)
    p_still = scorer.score_detection("pothole", 0.80, 0.65, 0.0, "center", 3, bbox_xyxy=pothole_box, frame_dims=dims, looming_rate=0.0)
    p_fake_vel = scorer.score_detection("pothole", 0.80, 0.65, 0.90, "center", 3, bbox_xyxy=pothole_box, frame_dims=dims, looming_rate=0.90)
    assert p_still.hazard_score == p_fake_vel.hazard_score
    assert p_fake_vel.delta_depth == 0.0

    v_still = engine.score_detection("pothole", 0.80, pothole_box, dims, 0.65, 0.0, 3, lateral_velocity=0.0)
    v_fake_vel = engine.score_detection("pothole", 0.80, pothole_box, dims, 0.65, 0.90, 3, lateral_velocity=0.90)
    assert v_still.hazard_score == v_fake_vel.hazard_score
    assert v_fake_vel.looming_rate == 0.0
    assert v_fake_vel.time_to_collision_sec is None

    # 3. Single-frame (age=1) dynamic bus must NOT fire immediate_attention / CRITICAL
    bus_box = (450.0, 100.0, 830.0, 600.0)
    s_age1 = scorer.score_detection("bus", 0.90, 0.80, 0.20, "center", 1, bbox_xyxy=bus_box, frame_dims=dims, looming_rate=0.20)
    s_age2 = scorer.score_detection("bus", 0.90, 0.80, 0.20, "center", 2, bbox_xyxy=bus_box, frame_dims=dims, looming_rate=0.20)
    assert s_age1.hazard_level != "immediate_attention"
    assert s_age2.hazard_level == "immediate_attention"

    v_age1 = engine.score_detection("bus", 0.90, bus_box, dims, 0.80, 0.20, 1)
    v_age3 = engine.score_detection("bus", 0.90, bus_box, dims, 0.80, 0.20, 3)
    assert v_age1.hazard_tier != "CRITICAL"
    assert v_age3.hazard_tier == "CRITICAL"

    # 4. Approaching vehicle scores higher than receding vehicle
    s_app = scorer.score_detection("car", 0.85, 0.55, 0.20, "center", 3, looming_rate=0.20)
    s_rec = scorer.score_detection("car", 0.85, 0.55, -0.20, "center", 3, looming_rate=-0.20)
    assert s_app.hazard_score > s_rec.hazard_score


def test_spatial_zone_hysteresis_prevents_border_flip_flop():
    zones = SpatialZoneTracker(left_boundary=1.0 / 3.0, right_boundary=2.0 / 3.0, margin=0.04)
    w = 900  # 1/3 = 300px, deadband = [264, 336]

    # Starts cleanly in "left" at cx=280/900 (0.311)
    assert zones.classify((230, 100, 330, 300), w, track_id=1) == "left"
    # Moves slightly past 1/3 boundary to cx=315/900 (0.350 < 0.373) -> remains "left"
    assert zones.classify((265, 100, 365, 300), w, track_id=1) == "left"
    # Oscillates back to cx=290/900 -> still "left" (zero flip-flop)
    assert zones.classify((240, 100, 340, 300), w, track_id=1) == "left"
    # Crosses hysteresis upper margin cx=350/900 (0.389 > 0.373) -> transitions to "center"
    assert zones.classify((300, 100, 400, 300), w, track_id=1) == "center"
    # Small dip back inside deadband cx=310/900 (0.344 > 0.293) -> remains "center"
    assert zones.classify((260, 100, 360, 300), w, track_id=1) == "center"
