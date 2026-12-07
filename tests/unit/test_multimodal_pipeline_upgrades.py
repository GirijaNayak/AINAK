"""Unit tests for AI AINAK Phase 1 Fusion, Decision, Speech, and Trace upgrades."""
from __future__ import annotations

from pathlib import Path
import threading
import time

import numpy as np
import pytest
import torch

from ainak.audio_output.speech import LocalSpeech, compute_stereo_pan
from ainak.decision.alert_engine import AlertEngine
from ainak.interfaces.dashboard.service import DashboardService
from ainak.models.fusion.transformer import MultimodalTransformer
from ainak.models.fusion.v2_transformer import V2MultimodalTransformer
from ainak.runtime.config_loader import (
    DEFAULT_ALERTS_CONFIG,
    DEFAULT_FUSION_CONFIG,
    load_alerts_config,
    load_fusion_config,
)
from ainak.runtime.events import ModelEvent
from ainak.runtime.pipeline import MultimodalPipeline
from ainak.runtime.prerecorded_demo import _fusion_model
from ainak.runtime.synchronization import TemporalSynchronizer
from ainak.runtime.trace import build_step_trace


def test_fusion_and_alerts_config_loaders(tmp_path):
    f_cfg = load_fusion_config()
    a_cfg = load_alerts_config()
    assert f_cfg["temporal_alignment"]["max_feature_age_seconds"] == 1.5
    assert f_cfg["temporal_alignment"]["auto_reset_on_stream_switch"] is True
    assert a_cfg["hysteresis"]["urgent_enter"] > a_cfg["hysteresis"]["urgent_exit"]
    assert "nothing detected" in [s.lower() for s in a_cfg["silent_labels"]]

    f_fb = load_fusion_config(tmp_path / "missing_fusion.yaml")
    a_fb = load_alerts_config(tmp_path / "missing_alerts.yaml")
    assert f_fb["model"]["sequence_length"] == DEFAULT_FUSION_CONFIG["model"]["sequence_length"]
    assert a_fb["speech"]["rate_wpm"] == DEFAULT_ALERTS_CONFIG["speech"]["rate_wpm"]


def test_sync_expiry_and_configurable_stream_switch_reset():
    # Default strict synchronizer still raises on non-monotonic timestamps
    strict_sync = TemporalSynchronizer()
    strict_sync.push(ModelEvent("audio", 10.0, np.zeros(2048, dtype=np.float32), 0.9))
    with pytest.raises(ValueError):
        strict_sync.push(ModelEvent("audio", 9.0, np.zeros(2048, dtype=np.float32), 0.9))

    # Replay/live synchronizer expires stale > 1.5s and resets cleanly on stream switch
    cfg = load_fusion_config()
    live_sync = TemporalSynchronizer(auto_reset_on_stream_switch=True, config=cfg)
    assert live_sync.push(ModelEvent("audio", 10.0, np.ones(2048, dtype=np.float32), 0.85)) is False
    assert live_sync.push(ModelEvent("vision", 11.6, np.ones(128, dtype=np.float32), 0.85)) is False
    aligned = live_sync.align(11.6)
    assert aligned.events["vision"] is not None
    assert aligned.events["audio"] is None  # 1.6s > 1.5s expired

    # Non-monotonic stream switch resets instead of raising
    assert live_sync.push(ModelEvent("vision", 0.5, np.ones(128, dtype=np.float32), 0.85)) is True
    assert live_sync.last_reset_reason == "non_monotonic_timestamp"
    assert live_sync.align(0.5).events["audio"] is None


def test_pipeline_no_double_decide_and_stream_switch_reset():
    f_model, f_meta = _fusion_model(Path("artifacts/fusion/fusion.pt"), "cpu")
    assert f_model is not None

    pipe = MultimodalPipeline(f_model, trained=True, device="cpu", checkpoint_metadata=f_meta)
    pipe.push(ModelEvent("vision", 1.0, np.ones(128, dtype=np.float32) * 0.2, 0.95, [{"class": "car", "confidence": 0.95, "horizontal_zone": "left"}]))
    pipe.push(ModelEvent("audio", 1.0, np.ones(2048, dtype=np.float32) * 0.1, 0.80, [{"class": "footsteps", "confidence": 0.80}]))
    pipe.push(ModelEvent("gesture", 1.0, np.ones(128, dtype=np.float32) * 0.1, 0.80, [{"class": "stop", "confidence": 0.80}]))

    res = pipe.infer(1.0)
    assert res.transformer_used is True
    assert set(res.contributing_modalities) == {"vision", "audio", "gesture"}
    assert res.alert is not None
    assert res.alert.direction == "left"
    assert res.alert.pan_gains[0] > res.alert.pan_gains[1]

    # Stream switch backward resets pipeline sync + alert cooldowns cleanly
    reset_happened = pipe.push(ModelEvent("vision", 0.2, np.ones(128, dtype=np.float32) * 0.2, 0.90, [{"class": "car", "confidence": 0.90}]))
    assert reset_happened is True
    assert pipe.stream_resets == 1
    res_new = pipe.infer(0.2)
    assert res_new.alert is not None


def test_alert_engine_silent_hysteresis_cooldown_and_preemption():
    engine = AlertEngine()

    # Silent labels & empty observations never emit spoken output
    assert engine.decide([], 1.0) is None
    for label in ("nothing detected", "neutral", "idle", "none", "uncertain", "gated"):
        assert engine.decide([{"modality": "vision", "class": label, "confidence": 0.99, "timestamp": 2.0}], 2.0) is None

    # Hysteresis: enter urgent at 0.72, stay urgent at 0.65 (> urgent_exit=0.60)
    a1 = engine.decide([{"modality": "vision", "class": "car", "confidence": 0.96, "timestamp": 10.0, "horizontal_zone": "center"}], 10.0)
    assert a1 is not None and a1.tier == "urgent"
    assert "0." not in a1.text and "%" not in a1.text
    assert a1.pan_gains[0] == a1.pan_gains[1]  # strictly equal L/R on center

    # Repeated identical hazard inside urgent cooldown (2.0s) is suppressed
    a_dup = engine.decide([{"modality": "vision", "class": "car", "confidence": 0.96, "timestamp": 10.5}], 10.5)
    assert a_dup is None and engine.last_diagnostic.reason == "cooldown_active"

    # Lower-priority person at t=20.0, followed by urgent siren escalation at t=20.4 -> preempts lower cooldown
    a_person = engine.decide([{"modality": "vision", "class": "person", "confidence": 0.70, "timestamp": 20.0}], 20.0)
    assert a_person is not None and a_person.tier in {"informational", "caution"}
    a_urgent = engine.decide([{"modality": "audio", "class": "siren", "confidence": 0.95, "timestamp": 20.4}], 20.4)
    assert a_urgent is not None and a_urgent.tier == "urgent"


def test_stereo_pan_center_balance_and_nonblocking_speech_preemption():
    center = compute_stereo_pan(zone="center")
    left = compute_stereo_pan(zone="left")
    right = compute_stereo_pan(zone="right")

    assert center["left_gain"] == center["right_gain"]
    assert center["balanced_center"] is True
    assert center["rendering_mode"] == "stereo_panning_only"
    assert left["left_gain"] > left["right_gain"]
    assert right["right_gain"] > right["left_gain"]

    # Nonblocking queue latency + stale drop + urgent preemption (>= 75)
    entered = threading.Event()
    release = threading.Event()
    spoken = []

    class FakeBackend:
        name = "fake-upgrade"

        def speak(self, text):
            if text == "blocking":
                entered.set()
                assert release.wait(3)
            spoken.append(text)

        def close(self):
            return None

    speaker = LocalSpeech(
        queue_capacity=5,
        duplicate_suppression_seconds=0.0,
        max_age_seconds=0.05,
        urgent_preempt_priority=75,
        _backend_factories=[FakeBackend],
    )
    t0 = time.perf_counter()
    assert speaker.say("blocking", priority=10)
    say_ms = (time.perf_counter() - t0) * 1000.0
    assert say_ms < 5.0
    assert entered.wait(2)

    # Low-priority queued item gets preempted when priority >= 75 urgent alert arrives
    assert speaker.say("old caution", priority=30)
    assert speaker.say("Urgent vehicle", priority=85, zone="right")
    release.set()
    speaker.close(timeout=5)
    diag = speaker.diagnostics()
    assert spoken == ["blocking", "Urgent vehicle"]
    assert diag["preempted_count"] == 1
    assert diag["last_pan"]["direction"] == "right"


def test_end_to_end_trace_and_v2_contract_intact():
    trace = build_step_trace(
        timestamp=1.0,
        vision_event={"feature_dimensions": 128, "prediction": {"detections": [{"class": "car", "track_id": 1, "horizontal_zone": "center", "hazard_level": "HIGH", "relative_depth": 0.25}]}},
        audio_event={"feature_dimensions": 2048, "prediction": {"top_class": "siren", "cue_rescue_triggered": True, "is_silent": False, "stationary_noise_suppressed": False}},
        gesture_event={"feature_dimensions": 128, "prediction": {"top_class": "stop", "threshold_accepted": True, "gated": False, "gate_reasons": []}},
        modality_mask={"vision": True, "audio": True, "gesture": True},
        modality_ages_sec={"vision": 0.0, "audio": 0.1, "gesture": 0.05},
        fusion_output={"priority": 0.85, "alert_type": "urgent", "modality_contributions": [0.4, 0.35, 0.25]},
        transformer_used=True,
    )
    assert set(trace.keys()) == {
        "vision_summary",
        "audio_summary",
        "gesture_summary",
        "alignment_and_fusion",
        "decision_and_output",
    }
    assert trace["audio_summary"]["cue_rescue_triggered"] is True
    assert trace["decision_and_output"]["pan_gains"]["left_gain"] == trace["decision_and_output"]["pan_gains"]["right_gain"]

    # Dashboard infer_fusion preserves API shape & emits pipeline_trace
    svc = DashboardService()
    resp = svc.infer_fusion(
        vision_feat=[0.1] * 128,
        audio_feat=[0.05] * 2048,
        gesture_feat=[0.0] * 128,
        timestamp=99.0,
        spatial_zone="left",
    )
    assert "pipeline_trace" in resp
    assert resp["pipeline_trace"]["decision_and_output"]["direction"] == "left"

    # V2 608,142-param Transformer contract strictly preserved
    v2_ckpt = torch.load("artifacts/v2/fusion/best.pt", map_location="cpu", weights_only=False)
    v2_model = V2MultimodalTransformer().eval()
    v2_model.load_state_dict(v2_ckpt["state_dict"], strict=True)
    assert sum(p.numel() for p in v2_model.parameters()) == 608142
