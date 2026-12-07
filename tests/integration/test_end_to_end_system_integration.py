"""End-to-end multimodal integration test suite covering V1 & V2 stacks,
failure-mode stress matrix, directional stereo panning, and Dashboard/Replay traces.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pytest
import soundfile as sf
from starlette.testclient import TestClient
import torch

from ainak.audio_output.speech import LocalSpeech, compute_stereo_pan
from ainak.config import Paths
from ainak.data.feature_export import export_session_features
from ainak.decision.alert_engine import AlertEngine
from ainak.interfaces.dashboard.app import app
from ainak.models.audio.classifier import PannsCNN14, analyze_audio_signal, resample_mono_audio
from ainak.models.audio.downstream_classifier import DownstreamAudioClassifier
from ainak.models.fusion.v2_transformer import ALERT_TIERS, HAZARD_SCENARIOS, V2MultimodalTransformer
from ainak.models.gesture.lstm import (
    GestureRecognizer,
    extract_pose_landmarks_with_quality,
    normalize_landmarks,
)
from ainak.models.gesture.pose import create_pose_tracker
from ainak.models.gesture.v2_gesture import GestureRecognizerV2
from ainak.models.vision.detector import VisionDetector
from ainak.models.vision.v2_detector import VisionDetectorV2
from ainak.runtime.events import ModelEvent
from ainak.runtime.pipeline import MultimodalPipeline
from ainak.runtime.prerecorded_demo import _fusion_model, run_prerecorded_demo
from ainak.runtime.trace import build_step_trace

ROOT = Path(__file__).resolve().parent.parent.parent


def _make_pose_points(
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
    return p


@pytest.fixture(scope="module")
def shared_audio_models():
    backbone = PannsCNN14(ROOT / "artifacts" / "audio" / "Cnn14_mAP=0.431.pth", device="cpu")
    clf = DownstreamAudioClassifier(ROOT / "artifacts" / "audio" / "downstream_mlp.pt", device="cpu")
    return backbone, clf


def test_e2e_v1_three_branch_replay_and_unified_trace(tmp_path):
    """V1 full 3-branch replay across session-multimodal-01 verifies 128/2048/128 contracts and 5-stage trace."""
    paths = Paths(ROOT)
    pose_model = ROOT / "artifacts" / "gesture" / "pose_landmarker_lite.task"
    session = ROOT / "datasets" / "recordings" / "session-multimodal-01"
    features_jsonl = tmp_path / "v1-features.jsonl"

    export = export_session_features(
        session,
        features_jsonl,
        vision_weights=paths.vision_weights,
        audio_weights=paths.audio_weights,
        gesture_weights=paths.gesture_weights,
        pose_model_path=pose_model,
        overwrite=True,
    )
    assert export["valid_feature_counts"]["vision"] > 0
    assert export["valid_feature_counts"]["audio"] > 0
    assert export["valid_feature_counts"]["gesture"] > 0

    report = run_prerecorded_demo(
        session,
        features_jsonl,
        tmp_path / "v1-demo.json",
        fusion_weights=paths.fusion_weights,
        device="cpu",
        overwrite=True,
    )
    assert report["status"] == "complete_trained_three_branch"
    assert report["all_three_branches_same_invocation"] is True

    trace_lines = [
        json.loads(line)
        for line in Path(report["trace_jsonl"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(trace_lines) == report["trace_records"] > 0
    three_branch_rows = [
        row for row in trace_lines if set(row.get("contributing_modalities", [])) == {"vision", "audio", "gesture"}
    ]
    assert three_branch_rows
    pt = three_branch_rows[-1]["pipeline_trace"]
    assert set(pt.keys()) == {
        "vision_summary",
        "audio_summary",
        "gesture_summary",
        "alignment_and_fusion",
        "decision_and_output",
    }
    assert pt["vision_summary"]["feature_shape"] == [128]
    assert pt["audio_summary"]["feature_shape"] == [2048]
    assert pt["gesture_summary"]["feature_shape"] == [128]
    assert pt["gesture_summary"]["gated"] is True  # peripheral small subject in session-01 safely gated


def test_e2e_v2_full_three_branch_stack_on_real_media(shared_audio_models):
    """V2 full stack (YOLO-World 256-D + PANNs/CueRescue 2048-D + GestureTemporalNet 128-D + V2Transformer)."""
    backbone, audio_clf = shared_audio_models
    v2_vision = VisionDetectorV2(ROOT / "artifacts" / "v2" / "vision" / "best.pt", device="cpu")
    v2_gesture = GestureRecognizerV2(ROOT / "artifacts" / "v2" / "gesture" / "best.pt", device="cpu")
    pose_tracker = create_pose_tracker(
        model_path=ROOT / "artifacts" / "gesture" / "pose_landmarker_lite.task",
        static_image_mode=False,
    )
    v2_ckpt = torch.load(ROOT / "artifacts" / "v2" / "fusion" / "best.pt", map_location="cpu", weights_only=False)
    v2_fusion = V2MultimodalTransformer().eval()
    v2_fusion.load_state_dict(v2_ckpt["state_dict"], strict=True)
    assert sum(p.numel() for p in v2_fusion.parameters()) == 608142

    session_dir = ROOT / "datasets" / "recordings" / "session-multimodal-01"
    cap = cv2.VideoCapture(str(session_dir / "video.mp4"))
    aw, asr = sf.read(str(session_dir / "audio.wav"), dtype="float32")
    aw32 = resample_mono_audio(aw, asr, 32000)

    v_seq, a_seq, g_seq = [], [], []
    last_v_event = last_a_event = last_g_event = None
    last_dets = []
    try:
        for fi in range(26):
            ok, frame = cap.read()
            if not ok:
                break
            t = fi / 30.0
            dets, v_ev, _ = v2_vision.infer(frame, timestamp=t)
            last_dets = dets
            last_v_event = v_ev
            assert v2_vision.last_feature_256.shape == (256,)
            assert v_ev.feature.shape == (128,)

            lm, qual, _ = extract_pose_landmarks_with_quality(frame, pose_tracker, int(t * 1000), config=v2_gesture.config)
            if lm is not None:
                g_ev = v2_gesture.append(lm, t, pose_quality=qual)
                if g_ev is not None:
                    last_g_event = g_ev
                    assert g_ev.feature.shape == (128,)
                    v_seq.append(v2_vision.last_feature_256.copy())
                    g_seq.append(g_ev.feature.copy())

                    audio_clf.reset_state()
                    active_chunk = aw32[max(0, len(aw32) - 32000):]
                    eff_a, _, _, a_ev = audio_clf.classify_waveform(backbone, active_chunk, 32000, timestamp=t)
                    last_a_event = a_ev
                    a_seq.append(a_ev.feature.copy())
    finally:
        cap.release()
        pose_tracker.close()

    assert len(v_seq) >= 2 and last_g_event is not None and last_a_event is not None
    T = min(4, len(v_seq))
    feats = {
        "vision": torch.from_numpy(np.stack(v_seq[-T:]).astype(np.float32)).unsqueeze(0),
        "audio": torch.from_numpy(np.stack(a_seq[-T:]).astype(np.float32)).unsqueeze(0),
        "gesture": torch.from_numpy(np.stack(g_seq[-T:]).astype(np.float32)).unsqueeze(0),
    }
    mask = torch.ones(1, T, 3, dtype=torch.bool)
    times = torch.linspace(0.0, 0.5 * (T - 1), T).unsqueeze(0)
    with torch.no_grad():
        out = v2_fusion(feats, mask, times)

    assert out.scenario_logits.shape == (1, len(HAZARD_SCENARIOS))
    assert out.alert_logits.shape == (1, len(ALERT_TIERS))
    assert out.context.shape == (1, 128)
    assert np.isclose(float(out.modality_contributions[0].sum().item()), 1.0, atol=1e-4)

    # Downstream AlertEngine + 5-stage trace + missing-modality masking parity check
    ae = AlertEngine()
    obs = [
        {"modality": "vision", "class": d.class_name, "confidence": d.confidence, "timestamp": last_v_event.timestamp}
        for d in last_dets[:2]
    ]
    alert = ae.decide(
        obs,
        last_v_event.timestamp,
        fusion={
            "trained": True,
            "priority": float(out.priority[0].item()),
            "confidence": 0.9,
            "alert_type": ALERT_TIERS[int(out.alert_logits[0].argmax().item())],
            "scenario": HAZARD_SCENARIOS[int(out.scenario_logits[0].argmax().item())],
        },
    )
    trace = build_step_trace(
        timestamp=last_v_event.timestamp,
        vision_event={"feature_dimensions": 256, "prediction": {"detections": last_v_event.labels}},
        audio_event={"feature_dimensions": 2048, "prediction": last_a_event.metadata},
        gesture_event={"feature_dimensions": 128, "prediction": last_g_event.metadata},
        modality_mask={"vision": True, "audio": True, "gesture": True},
        fusion_output={
            "scenario": HAZARD_SCENARIOS[int(out.scenario_logits[0].argmax().item())],
            "priority": float(out.priority[0].item()),
            "alert_type": ALERT_TIERS[int(out.alert_logits[0].argmax().item())],
            "modality_contributions": out.modality_contributions[0].cpu().tolist(),
        },
        transformer_used=True,
        alert=alert,
        decision_diag=ae.last_diagnostic,
    )
    assert trace["alignment_and_fusion"]["scenario"] in HAZARD_SCENARIOS
    assert trace["vision_summary"]["feature_shape"] == [256]

    # Verify missing vision/gesture masking keeps zero-contribution on masked modality
    mask_audio_only = torch.tensor([[[False, True, False]] * T], dtype=torch.bool)
    with torch.no_grad():
        out_masked = v2_fusion(
            {"vision": torch.zeros(1, T, 256), "audio": feats["audio"], "gesture": torch.zeros(1, T, 128)},
            mask_audio_only,
            times,
        )
    assert out_masked.modality_contributions[0, 0].item() == 0.0
    assert out_masked.modality_contributions[0, 2].item() == 0.0


def test_e2e_failure_mode_stress_matrix_and_stream_reset(shared_audio_models):
    """Covers simultaneous 3-mod, audio clips vs noise, gesture gating, L/C/R pan, preemption, and stream reset."""
    backbone, audio_clf = shared_audio_models
    f1_model, f1_meta = _fusion_model(ROOT / "artifacts" / "fusion" / "fusion.pt", "cpu")
    assert f1_model is not None

    spoken_log: list[tuple[str, dict | None]] = []
    entered = threading.Event()
    release = threading.Event()

    class RecordingBackend:
        name = "e2e-recording"

        def speak(self, text):
            if text == "Hold queue":
                entered.set()
                release.wait(3)
            spoken_log.append((text, speaker.last_pan))

        def close(self):
            return None

    speaker = LocalSpeech(
        queue_capacity=5,
        duplicate_suppression_seconds=0.0,
        urgent_preempt_priority=75,
        _backend_factories=[RecordingBackend],
    )
    pipe = MultimodalPipeline(f1_model, trained=True, device="cpu", checkpoint_metadata=f1_meta, speech=speaker)

    # 1. Simultaneous 3-modality hazard -> fires urgent alert without double-decide self-suppression
    pipe.push(ModelEvent("vision", 1.0, np.ones(128, dtype=np.float32) * 0.2, 0.90, [{"class": "car", "confidence": 0.90, "horizontal_zone": "left"}]))
    pipe.push(ModelEvent("audio", 1.0, np.ones(2048, dtype=np.float32) * 0.1, 0.88, [{"class": "siren", "confidence": 0.88}]))
    pipe.push(ModelEvent("gesture", 1.0, np.ones(128, dtype=np.float32) * 0.1, 0.85, [{"class": "stop", "confidence": 0.85}]))
    res_sim = pipe.infer(1.0)
    assert res_sim.transformer_used is True and res_sim.alert is not None and res_sim.alert.tier == "urgent"

    # 2. Delayed audio (> 1.5s) expires at align() while missing gesture masks cleanly
    pipe.push(ModelEvent("audio", 10.0, np.ones(2048, dtype=np.float32) * 0.1, 0.85, [{"class": "siren", "confidence": 0.85}]))
    pipe.push(ModelEvent("vision", 11.6, np.ones(128, dtype=np.float32) * 0.2, 0.85, [{"class": "car", "confidence": 0.85}]))
    aligned_delayed = pipe.sync.align(11.6)
    assert aligned_delayed.events["vision"] is not None and aligned_delayed.events["audio"] is None and aligned_delayed.events["gesture"] is None

    # 3. Audio robustness: real ESC-50 horn + siren + real TTS wav vs. silence/hum/fan noise
    audio_clf.reset_state()
    horn_wav, h_sr = sf.read(str(ROOT / "datasets" / "ESC-50" / "ESC-50-master" / "audio" / "5-179860-A-43.wav"), dtype="float32")
    eff_h, conf_h, _, ev_h = audio_clf.classify_waveform(backbone, resample_mono_audio(horn_wav, h_sr, 32000)[:32000], 32000, timestamp=0.0)
    assert eff_h == "car_horn" and conf_h > 0.90 and ev_h.metadata["alert_eligible"] is True

    audio_clf.reset_state()
    siren_wav, s_sr = sf.read(str(ROOT / "datasets" / "ESC-50" / "ESC-50-master" / "audio" / "5-117118-A-42.wav"), dtype="float32")
    eff_s, _, _, ev_s = audio_clf.classify_waveform(backbone, resample_mono_audio(siren_wav, s_sr, 32000)[:32000], 32000, timestamp=0.0)
    assert eff_s == "siren" and ev_s.metadata["rescued_by_audioset"] is True and ev_s.metadata["alert_eligible"] is True

    # Everyday ESC-50 sound (footsteps clip 5-234855-A-25.wav)
    audio_clf.reset_state()
    foot_wav, f_sr = sf.read(str(ROOT / "datasets" / "ESC-50" / "ESC-50-master" / "audio" / "5-234855-A-25.wav"), dtype="float32")
    eff_f, _, _, ev_f = audio_clf.classify_waveform(backbone, resample_mono_audio(foot_wav, f_sr, 32000)[:32000], 32000, timestamp=0.0)
    assert ev_f.feature.shape == (2048,) and eff_f != "silence / ambient"

    # Speech verified via AudioSet cue injection (no real human speech WAV in repo)
    audio_clf.reset_state()
    eff_sp, conf_sp, _, ev_sp = audio_clf.predict_embedding(
        np.zeros(2048, dtype=np.float32),
        timestamp=0.5,
        signal_stats={"rms": 0.08, "dbfs": -21.9, "temporal_cv": 0.60, "onset_ratio": 2.4, "is_dc_only": False},
        audioset_scores={"Speech": 0.62},
    )
    assert eff_sp == "speech" and conf_sp >= 0.60 and ev_sp.metadata["rescued_by_audioset"] is True

    # Quiet hum & steady pink fan noise must stay silent
    _, quiet_stats = analyze_audio_signal(np.random.default_rng(1).normal(0, 1e-4, 32000).astype(np.float32))
    eff_q, _, _, ev_q = audio_clf.predict_embedding(np.ones(2048, dtype=np.float32), timestamp=1.0, signal_stats=quiet_stats)
    assert eff_q == "silence / ambient" and ev_q.metadata["alert_eligible"] is False

    t_axis = np.arange(32000, dtype=np.float32) / 32000.0
    steady_fan = np.convolve(np.random.default_rng(42).normal(0, 0.04, 32000), np.ones(8) / 8.0, mode="same").astype(np.float32)
    _, fan_stats = analyze_audio_signal(steady_fan, sample_rate=32000)
    eff_fan, _, _, ev_fan = audio_clf.predict_embedding(
        np.ones(2048, dtype=np.float32), timestamp=1.5, signal_stats=fan_stats, audioset_scores={"Pink noise": 0.22}
    )
    assert eff_fan == "silence / ambient" and ev_fan.metadata["is_stationary_noise"] is True and ev_fan.metadata["alert_eligible"] is False

    # 4. Gesture gating + 2-frame dropout grace + stream switch
    g1 = GestureRecognizer(ROOT / "artifacts" / "gesture" / "gesture_lstm.pt", device="cpu")
    raw_dist = _make_pose_points(scale=0.05, center_x=0.5, vis=0.95, arm_mode="waving")
    raw_ok = _make_pose_points(scale=0.5, center_x=0.5, vis=0.95, arm_mode="waving")
    ev_g = None
    for i in range(25):
        ev_g = g1.append(normalize_landmarks(raw_dist), i * 0.033, raw_landmarks=raw_dist)
    assert ev_g is not None and ev_g.labels == [] and ev_g.metadata["gated"] is True

    g1.reset()
    for i in range(23):
        g1.append(normalize_landmarks(raw_ok), i * 0.033, raw_landmarks=raw_ok)
    assert g1.handle_missing_pose(23 * 0.033)["buffer_cleared"] is False
    assert g1.handle_missing_pose(24 * 0.033)["buffer_cleared"] is False
    ev_after_drop = g1.append(normalize_landmarks(raw_ok), 25 * 0.033, raw_landmarks=raw_ok)
    assert ev_after_drop is not None and ev_after_drop.metadata["consecutive_hits"] == 1
    ev_confirmed = g1.append(normalize_landmarks(raw_ok), 26 * 0.033, raw_landmarks=raw_ok)
    assert ev_confirmed is not None and len(ev_confirmed.labels) == 1

    # 5. Spatial direction (left, center L==R, right), silence on "nothing detected", urgent preemption, & non-monotonic stream switch
    ae = AlertEngine()
    assert ae.decide([{"modality": "vision", "class": "nothing detected", "confidence": 0.99, "timestamp": 5.0}], 5.0) is None
    c_alert = ae.decide([{"modality": "vision", "class": "car", "confidence": 0.95, "timestamp": 10.0, "horizontal_zone": "center"}], 10.0)
    assert c_alert is not None and c_alert.pan_gains[0] == c_alert.pan_gains[1]
    l_pan = compute_stereo_pan("left")
    r_pan = compute_stereo_pan("right")
    assert l_pan["left_gain"] > l_pan["right_gain"] and r_pan["right_gain"] > r_pan["left_gain"]

    # Nonblocking queue urgent preemption check
    assert speaker.say("Hold queue", priority=10)
    assert entered.wait(2)
    assert speaker.say("Low stale item", priority=20, zone="left")
    assert speaker.say("Urgent vehicle right", priority=85, zone="right")
    release.set()

    # Full-stack stream switch backward timestamp resets Vision tracker + Pipeline + AlertEngine
    v1 = VisionDetector(ROOT / "artifacts" / "vision" / "yolov8n.pt", device="cpu")
    from ainak.models.vision.depth import RelativeDepthEstimator
    d_est = RelativeDepthEstimator()
    box = [{"class_name": "car", "confidence": 0.9, "bbox_xyxy": (100.0, 200.0, 400.0, 450.0)}]
    v1.tracker.update(box, timestamp=10.0, frame_shape=(480, 640), depth_fn=d_est.estimate_proximity)
    v1.tracker.update([{"class_name": "car", "confidence": 0.9, "bbox_xyxy": (80.0, 180.0, 440.0, 460.0)}], timestamp=10.1, frame_shape=(480, 640), depth_fn=d_est.estimate_proximity)
    tr_reset = v1.tracker.update(box, timestamp=0.0, frame_shape=(480, 640), depth_fn=d_est.estimate_proximity)
    assert tr_reset[0].track_age_frames == 1 and tr_reset[0].delta_depth == 0.0

    reset_flag = pipe.push(ModelEvent("vision", 0.0, np.ones(128, dtype=np.float32) * 0.2, 0.90, [{"class": "car", "confidence": 0.90}]))
    assert reset_flag is True and pipe.infer(0.0).alert is not None

    speaker.close(timeout=5)
    assert speaker.diagnostics()["preempted_count"] >= 1


def test_dashboard_api_fusion_and_websocket_replay_expose_5_stage_trace():
    client = TestClient(app)
    resp = client.post(
        "/api/fusion/infer",
        json={
            "vision_feature": [0.1] * 128,
            "audio_feature": [0.05] * 2048,
            "gesture_feature": [0.0] * 128,
            "timestamp": 12.5,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "pipeline_trace" in data
    assert set(data["pipeline_trace"].keys()) == {
        "vision_summary",
        "audio_summary",
        "gesture_summary",
        "alignment_and_fusion",
        "decision_and_output",
    }

    with client.websocket_connect("/ws/replay/session-multimodal-01") as ws:
        step0 = ws.receive_json()
        assert step0["step_index"] == 0
        assert "fusion_output" in step0 and "decision_engine_output" in step0
        ws.send_json({"command": "stop"})
