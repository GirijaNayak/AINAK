"""Unit & readiness tests for stereo cue WAV panning, SAPI5 speech rescue, V2 Demo Mode routing, and technical honesty."""
from __future__ import annotations

import wave
from pathlib import Path
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ainak.audio_output.speech import render_stereo_cue_wav
from ainak.interfaces.dashboard.app import app, service
from ainak.models.factory import get_active_versions, get_fusion_transformer
from ainak.runtime.config_loader import load_alerts_config
from verify_speech_audio import synthesize_sapi_speech_wav, verify_speech_wav


def test_render_stereo_cue_wav_pcm_balance(tmp_path: Path) -> None:
    alerts_cfg = load_alerts_config()
    assert alerts_cfg["speech"]["stereo_cue_playback"] is False

    left_wav = tmp_path / "cue_left.wav"
    center_wav = tmp_path / "cue_center.wav"
    right_wav = tmp_path / "cue_right.wav"

    res_l = render_stereo_cue_wav("left", left_wav)
    res_c = render_stereo_cue_wav("center", center_wav)
    res_r = render_stereo_cue_wav("right", right_wav)

    assert res_c["abs_rms_diff"] == 0.0
    assert res_c["rendering_mode"] == "stereo_panning_only"
    assert res_l["rms_left"] > res_l["rms_right"]
    assert res_r["rms_right"] > res_r["rms_left"]

    # Read actual 16-bit PCM frames back from WAV files to verify physical waveform symmetry/polarity
    def _channel_rms(wav_file: Path) -> tuple[float, float, np.ndarray, np.ndarray]:
        with wave.open(str(wav_file), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getsampwidth() == 2
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        ch_l = raw[0::2].astype(np.float64) / 32768.0
        ch_r = raw[1::2].astype(np.float64) / 32768.0
        return float(np.sqrt(np.mean(ch_l**2))), float(np.sqrt(np.mean(ch_r**2))), ch_l, ch_r

    l_rms_l, l_rms_r, _, _ = _channel_rms(left_wav)
    c_rms_l, c_rms_r, c_l, c_r = _channel_rms(center_wav)
    r_rms_l, r_rms_r, _, _ = _channel_rms(right_wav)

    assert abs(c_rms_l - c_rms_r) == 0.0
    assert np.array_equal(c_l, c_r)
    assert l_rms_l > l_rms_r * 2.0
    assert r_rms_r > r_rms_l * 2.0


def test_verify_speech_audio_sapi5_and_cue_rescue(tmp_path: Path) -> None:
    wav_path = tmp_path / "sapi_speech.wav"
    synthesize_sapi_speech_wav("Excuse me, watch out, vehicle approaching ahead.", wav_path)
    result = verify_speech_wav(
        wav_path,
        source_kind="offline_tts_synthesized_sapi5",
        backbone=service.get_audio_backbone(),
        classifier=service.get_audio_classifier(),
    )
    assert result["passed"] is True
    assert result["effective_class"] == "speech"
    assert result["rescued_by_audioset"] is True
    assert result["alert_eligible"] is True
    assert "offline" in result["honesty_note"].lower()


def test_v2_demo_mode_factory_and_dashboard_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Default YAML remains v1 when env var unset
    monkeypatch.delenv("AINAK_VERSION", raising=False)
    defaults = get_active_versions()
    assert defaults["vision"] == "v1"
    assert defaults["gesture"] == "v1"
    assert defaults["hazard"] == "v1"

    # Env override selects v2 cleanly
    monkeypatch.setenv("AINAK_VERSION", "v2")
    v2_env = get_active_versions()
    assert all(v2_env[k] == "v2" for k in ("vision", "gesture", "hazard", "fusion"))

    v2_model = get_fusion_transformer(device="cpu", version="v2")
    assert sum(p.numel() for p in v2_model.parameters()) == 608142

    monkeypatch.delenv("AINAK_VERSION", raising=False)
    client = TestClient(app)
    try:
        r_mode = client.post("/api/demo/mode", json={"version": "v2"})
        assert r_mode.status_code == 200
        assert r_mode.json()["active_version"] == "v2"
        assert r_mode.json()["v2_checkpoints_ready"] is True

        # Verify V2 fusion route accepts 256-D vision + 2048-D audio + 128-D gesture
        r_fus = client.post(
            "/api/fusion/infer",
            json={
                "version": "v2",
                "vision_feature": [0.05] * 256,
                "audio_feature": [0.02] * 2048,
                "gesture_feature": [0.01] * 128,
                "timestamp": 100.0,
            },
        )
        assert r_fus.status_code == 200
        payload = r_fus.json()
        assert payload["version"] == "v2"
        assert payload["architecture"] == "V2MultimodalTransformer"
        assert "scenario" in payload["interpreted_prediction"]
        assert len(payload["pipeline_trace"]) == 5
    finally:
        service.set_demo_version("v1")


def test_technical_honesty_disclosures() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    model_cards = (ROOT / "docs" / "MODEL_CARDS.md").read_text(encoding="utf-8")
    milestones = (ROOT / "docs" / "DEVELOPMENT_MILESTONES.md").read_text(encoding="utf-8")
    decision_tsx = (ROOT / "frontend" / "src" / "components" / "views" / "DecisionView.tsx").read_text(encoding="utf-8")

    assert "Bidirectional" not in model_cards
    assert "Bidirectional" not in milestones
    assert "within 2 meters" not in readme
    assert "5 meters ahead" not in readme
    assert "within 2 meters" not in decision_tsx
    assert "608,142" in readme
    assert "360" in readme
    assert "stereo" in readme.lower()

    models_status = service.get_models_status()
    assert models_status["gesture"]["bidirectional"] is False
    assert "Bidirectional" not in models_status["gesture"]["model_name"]
