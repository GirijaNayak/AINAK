"""Unit tests for AI AINAK Phase 1 Gesture precision, gating, and stability upgrades."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from ainak.interfaces.dashboard.service import DashboardService
from ainak.models.factory import get_gesture_recognizer
from ainak.models.fusion.transformer import MultimodalTransformer
from ainak.models.fusion.v2_transformer import V2MultimodalTransformer
from ainak.models.gesture.config_loader import DEFAULT_GESTURE_CONFIG, load_gesture_config
from ainak.models.gesture.gating import GestureTemporalStabilizer, assess_pose_quality
from ainak.models.gesture.lstm import (
    FEATURES,
    GESTURE_LABELS,
    GestureRecognizer,
    normalize_landmarks,
)
from ainak.models.gesture.v2_gesture import GESTURE_CLASSES_V2, GestureRecognizerV2


def _make_raw_pose(
    *,
    scale: float = 0.5,
    center_x: float = 0.5,
    center_y: float = 0.5,
    vis: float = 0.95,
    arm_mode: str = "neutral",
    t: float = 0.0,
) -> np.ndarray:
    p = np.zeros((33, 4), dtype=np.float32)
    p[:, 3] = vis
    p[0] = [center_x, center_y - 0.5 * scale, 0.0, vis]
    p[11] = [center_x - 0.25 * scale, center_y - 0.25 * scale, 0.0, vis]
    p[12] = [center_x + 0.25 * scale, center_y - 0.25 * scale, 0.0, vis]
    p[23] = [center_x - 0.18 * scale, center_y + 0.35 * scale, 0.0, vis]
    p[24] = [center_x + 0.18 * scale, center_y + 0.35 * scale, 0.0, vis]
    p[13] = [center_x - 0.35 * scale, center_y + 0.05 * scale, 0.0, vis]
    p[14] = [center_x + 0.35 * scale, center_y + 0.05 * scale, 0.0, vis]
    p[15] = [center_x - 0.35 * scale, center_y + 0.35 * scale, 0.0, vis]
    p[16] = [center_x + 0.35 * scale, center_y + 0.35 * scale, 0.0, vis]
    if arm_mode == "waving":
        osc = np.sin(t * 4 * np.pi) * 0.18 * scale
        p[14] = [center_x + 0.42 * scale, center_y - 0.48 * scale, 0.0, vis]
        p[16] = [center_x + 0.42 * scale + osc, center_y - 0.68 * scale, 0.0, vis]
    elif arm_mode == "stop":
        p[14] = [center_x + 0.37 * scale, center_y - 0.33 * scale, 0.0, vis]
        p[16] = [center_x + 0.37 * scale, center_y - 0.55 * scale, -0.15 * scale, vis]
    return p


def test_gesture_config_loader_and_factory_wiring(tmp_path):
    cfg = load_gesture_config()
    assert cfg["classifier"]["sequence_length"] == 24
    assert cfg["quality_gating"]["enabled"] is True
    assert cfg["proximity_gating"]["enabled"] is True
    assert cfg["temporal_processing"]["max_missing_frames"] >= 2

    fallback = load_gesture_config(tmp_path / "nonexistent.yaml")
    assert fallback["temporal_processing"]["cooldown_seconds"] == DEFAULT_GESTURE_CONFIG["temporal_processing"]["cooldown_seconds"]

    v1 = get_gesture_recognizer("v1")
    v2 = get_gesture_recognizer("v2")
    assert v1.seq_len == cfg["classifier"]["sequence_length"]
    assert v2.seq_len == cfg["classifier"]["sequence_length"]
    assert v1.stabilizer.max_missing_frames == cfg["temporal_processing"]["max_missing_frames"]


def test_visibility_and_proximity_gating_pre_normalization():
    cfg = load_gesture_config()

    close_ok = assess_pose_quality(_make_raw_pose(scale=0.5, center_x=0.5, vis=0.95), cfg=cfg)
    assert close_ok.quality_ok is True
    assert close_ok.proximity_ok is True
    assert close_ok.passed is True

    low_vis = assess_pose_quality(_make_raw_pose(scale=0.5, center_x=0.5, vis=0.05), cfg=cfg)
    assert low_vis.quality_ok is False
    assert low_vis.passed is False
    assert "low_torso_visibility" in low_vis.reasons

    distant = assess_pose_quality(_make_raw_pose(scale=0.05, center_x=0.5, vis=0.95), cfg=cfg)
    assert distant.quality_ok is True
    assert distant.proximity_ok is False
    assert "distant_torso_scale" in distant.reasons

    peripheral = assess_pose_quality(_make_raw_pose(scale=0.4, center_x=0.08, vis=0.95), cfg=cfg)
    assert peripheral.proximity_ok is False
    assert "peripheral_subject" in peripheral.reasons

    low_vision_cue = assess_pose_quality(_make_raw_pose(scale=0.5, center_x=0.5, vis=0.95), cfg=cfg, vision_proximity=0.10)
    assert low_vision_cue.proximity_ok is False
    assert "low_vision_proximity" in low_vision_cue.reasons


def test_gated_poses_suppress_alerts_while_preserving_128d_embedding():
    v1 = GestureRecognizer("artifacts/gesture/gesture_lstm.pt", device="cpu")
    v2 = GestureRecognizerV2("artifacts/v2/gesture/best.pt", device="cpu")

    for i in range(26):
        raw = _make_raw_pose(scale=0.05, center_x=0.5, vis=0.95, arm_mode="waving", t=i / 25.0)
        vec = normalize_landmarks(raw)
        ev1 = v1.append(vec, i * 0.033, raw_landmarks=raw)
        ev2 = v2.append(vec, i * 0.033, raw_landmarks=raw)

    assert ev1 is not None and ev2 is not None
    assert ev1.labels == [] and ev1.metadata["gated"] is True and ev1.metadata["top_class"] == "gated"
    assert ev2.labels == [] and ev2.metadata["gated"] is True and ev2.metadata["top_class"] == "gated"
    assert ev1.feature.shape == (128,) and np.isfinite(ev1.feature).all()
    assert ev2.feature.shape == (128,) and np.isfinite(ev2.feature).all()

    # Downstream V1 and V2 Transformers still accept the 128-D embeddings cleanly
    t_v1 = MultimodalTransformer().eval()
    out_v1 = t_v1(
        {"vision": torch.zeros(1, 1, 128), "audio": torch.zeros(1, 1, 2048), "gesture": torch.from_numpy(ev1.feature).view(1, 1, 128)},
        mask=torch.ones(1, 1, 3, dtype=torch.bool),
    )
    assert out_v1.context.shape == (1, 128)

    t_v2 = V2MultimodalTransformer().eval()
    out_v2 = t_v2(
        {"vision": torch.zeros(1, 1, 256), "audio": torch.zeros(1, 1, 2048), "gesture": torch.from_numpy(ev2.feature).view(1, 1, 128)},
        mask=torch.ones(1, 1, 3, dtype=torch.bool),
    )
    assert out_v2.context.shape == (1, 128)


def test_short_drop_grace_and_stream_switch_reset():
    rec = GestureRecognizer("artifacts/gesture/gesture_lstm.pt", device="cpu")
    raw = _make_raw_pose(scale=0.5, center_x=0.5, vis=0.95, arm_mode="waving")
    vec = normalize_landmarks(raw)

    for i in range(20):
        assert rec.append(vec, i * 0.033, raw_landmarks=raw) is None
    assert len(rec.sequence._sequence) == 20

    # Brief 2-frame MediaPipe dropout stays within grace window (max_missing_frames=3)
    m1 = rec.handle_missing_pose(20 * 0.033)
    m2 = rec.handle_missing_pose(21 * 0.033)
    assert m1["buffer_cleared"] is False
    assert m2["buffer_cleared"] is False
    assert len(rec.sequence._sequence) == 20

    # Stream switch (non-monotonic dt <= 0) must reset sequence buffer before appending
    ev_switch = rec.append(vec, 0.0, raw_landmarks=raw)
    assert ev_switch is None
    assert len(rec.sequence._sequence) == 1

    # Prolonged absence beyond max_missing_frames clears the buffer
    for i in range(1, 5):
        res = rec.handle_missing_pose(i * 0.033)
    assert res["buffer_cleared"] is True
    assert len(rec.sequence._sequence) == 0


def test_temporal_stabilizer_silent_neutral_min_hits_and_cooldown():
    cfg = load_gesture_config()
    stab = GestureTemporalStabilizer(cfg)

    # 1. Neutral / idle never emit actionable labels even at 0.99 confidence
    p_neutral = np.array([0.005, 0.005, 0.005, 0.985], dtype=np.float32)
    for step in range(4):
        d = stab.step(p_neutral, GESTURE_LABELS, step * 0.033, base_threshold=0.75)
        assert d["labels_payload"] == []
        assert d["is_silent"] is True
        assert d["threshold_accepted"] is False

    # V2 idle also remains silent
    p_idle = np.zeros(len(GESTURE_CLASSES_V2), dtype=np.float32)
    p_idle[0] = 0.96
    p_idle[1:] = 0.04 / (len(GESTURE_CLASSES_V2) - 1)
    d_idle = stab.step(p_idle, GESTURE_CLASSES_V2, 1.0, base_threshold=0.70)
    assert d_idle["labels_payload"] == [] and d_idle["is_silent"] is True

    # 2. Single-frame spike does not trigger (requires min_hits >= 2), second confirms, cooldown suppresses repeat
    stab.reset_all()
    p_stop = np.array([0.01, 0.01, 0.97, 0.01], dtype=np.float32)
    d1 = stab.step(p_stop, GESTURE_LABELS, 1.0, base_threshold=0.75)
    assert d1["threshold_accepted"] is False and d1["consecutive_hits"] == 1

    d2 = stab.step(p_stop, GESTURE_LABELS, 1.04, base_threshold=0.75)
    assert d2["threshold_accepted"] is True and d2["labels_payload"][0]["class"] == "stop"

    # Inside 2.0s cooldown window -> alert suppressed cleanly
    d3 = stab.step(p_stop, GESTURE_LABELS, 1.50, base_threshold=0.75)
    assert d3["threshold_accepted"] is False and d3["cooldown_suppressed"] is True and d3["labels_payload"] == []

    # After cooldown expires -> alert fires again
    d4 = stab.step(p_stop, GESTURE_LABELS, 3.20, base_threshold=0.75)
    assert d4["threshold_accepted"] is True and d4["labels_payload"][0]["class"] == "stop"


def test_dashboard_reports_unidirectional_lstm_accurately():
    svc = DashboardService()
    status = svc.get_models_status()["gesture"]
    assert status["bidirectional"] is False
    assert "Unidirectional" in status["model_name"]
    assert "Bidirectional" not in status["model_name"]
