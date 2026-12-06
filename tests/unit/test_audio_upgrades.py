"""Unit tests for Phase 1 AI AINAK Audio precision, noise immunity, and cue rescue upgrades."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf

from ainak.models.audio.classifier import (
    PannsCNN14,
    analyze_audio_signal,
    prepare_audio_window,
    resample_mono_audio,
)
from ainak.models.audio.config_loader import build_audio_category_lookup, load_audio_config
from ainak.models.audio.downstream_classifier import DownstreamAudioClassifier

ROOT = Path(__file__).resolve().parent.parent.parent


def test_audio_config_and_50_class_contract_intact():
    cfg = load_audio_config()
    assert cfg["preprocessing"]["quiet_rms_floor"] >= 0.001
    assert cfg["stationary_noise"]["enabled"] is True
    assert cfg["audioset_cue_rescue"]["enabled"] is True

    lookup = build_audio_category_lookup(cfg)
    assert lookup["car_horn"]["group"] == "safety_critical"
    assert lookup["car_horn"]["min_hits"] == 1
    assert lookup["engine"]["group"] == "chronic_background"
    assert lookup["engine"]["suppress_alerts"] is True

    clf = DownstreamAudioClassifier(ROOT / "artifacts" / "audio" / "downstream_mlp.pt", device="cpu")
    assert clf.num_classes == 50
    _, _, _, ev = clf.predict_embedding(np.zeros(2048, dtype=np.float32), timestamp=0.0)
    assert ev.feature.shape == (2048,)


def test_dc_offset_removal_resampling_and_two_tier_silence_gate():
    t = np.arange(16000, dtype=np.float32) / 32000.0
    dc_biased = (0.25 + 0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    clean_x, stats = analyze_audio_signal(dc_biased, sample_rate=32000, remove_dc=True)
    assert abs(stats.dc_offset - 0.25) < 0.01
    assert abs(float(np.mean(clean_x))) < 1e-4
    assert stats.is_dc_only is False

    # Pure DC signal becomes silent after DC removal while prepare_audio_window remains intact
    clipped = prepare_audio_window(np.full(8000, 2.0, dtype=np.float32), 32000)
    assert clipped.max() == 1.0
    _, dc_stats = analyze_audio_signal(np.full(8000, 0.5, dtype=np.float32), sample_rate=32000, remove_dc=True)
    assert dc_stats.is_dc_only is True

    # Stereo 16 kHz -> Mono 32 kHz resampling helper
    stereo_16k = np.ones((8000, 2), dtype=np.float32) * 0.1
    mono_32k = resample_mono_audio(stereo_16k, orig_sr=16000, target_sr=32000)
    assert mono_32k.ndim == 1 and len(mono_32k) == 16000

    # Tier 2 quiet-room RMS floor suppresses near-silence & quiet hum cleanly
    clf = DownstreamAudioClassifier(ROOT / "artifacts" / "audio" / "downstream_mlp.pt", device="cpu")
    _, quiet_stats = analyze_audio_signal(np.random.default_rng(7).normal(0, 1e-4, 32000).astype(np.float32))
    eff, conf, labels, ev = clf.predict_embedding(
        np.ones(2048, dtype=np.float32), timestamp=1.0, signal_stats=quiet_stats
    )
    assert eff == "silence / ambient"
    assert conf == 0.0
    assert ev.metadata["is_silent"] is True
    assert ev.metadata["alert_eligible"] is False
    assert ev.feature.shape == (2048,)


def test_stationary_noise_suppression_vs_impulsive_onset():
    rng = np.random.default_rng(42)
    t = np.arange(32000, dtype=np.float32) / 32000.0
    steady_fan = np.convolve(rng.normal(0, 0.04, 32000), np.ones(8) / 8.0, mode="same").astype(np.float32)
    _, fan_stats = analyze_audio_signal(steady_fan, sample_rate=32000)

    clf = DownstreamAudioClassifier(ROOT / "artifacts" / "audio" / "downstream_mlp.pt", device="cpu")
    eff, conf, _, ev = clf.predict_embedding(
        np.ones(2048, dtype=np.float32),
        timestamp=0.5,
        signal_stats=fan_stats,
        audioset_scores={"Pink noise": 0.22},
    )
    assert eff == "silence / ambient"
    assert conf == 0.0
    assert ev.metadata["is_stationary_noise"] is True
    assert ev.metadata["alert_eligible"] is False

    # Impulsive horn burst inside 90 Hz hum must NOT be flagged as stationary
    horn_burst = (
        0.02 * np.sin(2 * np.pi * 90 * t)
        + np.where((t > 0.3) & (t < 0.7), 0.35 * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 554 * t)), 0.0)
    ).astype(np.float32)
    _, burst_stats = analyze_audio_signal(horn_burst, sample_rate=32000)
    assert burst_stats.temporal_cv > 0.45
    assert burst_stats.onset_ratio > 2.2

    eff_b, _, _, ev_b = clf.predict_embedding(
        np.zeros(2048, dtype=np.float32),
        timestamp=1.0,
        signal_stats=burst_stats,
        audioset_scores={"Vehicle horn, car horn, honking": 0.65},
    )
    assert ev_b.metadata["is_stationary_noise"] is False
    assert ev_b.metadata["is_impulsive"] is True
    assert eff_b == "car_horn"
    assert ev_b.metadata["rescued_by_audioset"] is True
    assert ev_b.metadata["alert_eligible"] is True


def test_audioset_cue_rescue_for_speech_and_stream_reset_cooldown():
    clf = DownstreamAudioClassifier(ROOT / "artifacts" / "audio" / "downstream_mlp.pt", device="cpu")
    active_stats = {
        "rms": 0.08,
        "dbfs": -21.9,
        "temporal_cv": 0.60,
        "onset_ratio": 2.4,
        "is_dc_only": False,
    }
    emb = np.zeros(2048, dtype=np.float32)

    # 1. Speech rescued via CNN14 AudioSet tag (ESC-50 has no speech class)
    eff_s, conf_s, _, ev_s = clf.predict_embedding(
        emb, timestamp=1.0, signal_stats=active_stats, audioset_scores={"Speech": 0.62}
    )
    assert eff_s == "speech"
    assert conf_s >= 0.60
    assert ev_s.metadata["rescued_by_audioset"] is True
    assert ev_s.metadata["alert_eligible"] is True

    # 2. Repeat speech within 2.0s cooldown suppresses duplicate alert
    eff_s2, _, _, ev_s2 = clf.predict_embedding(
        emb, timestamp=1.5, signal_stats=active_stats, audioset_scores={"Speech": 0.62}
    )
    assert eff_s2 == "speech"
    assert ev_s2.metadata["cooldown_suppressed"] is True
    assert ev_s2.metadata["alert_eligible"] is False

    # 3. Stream reset on non-monotonic timestamp (dt <= 0) clears cooldown
    eff_s3, _, _, ev_s3 = clf.predict_embedding(
        emb, timestamp=0.0, signal_stats=active_stats, audioset_scores={"Speech": 0.62}
    )
    assert eff_s3 == "speech"
    assert ev_s3.metadata["cooldown_suppressed"] is False
    assert ev_s3.metadata["alert_eligible"] is True


def test_real_panns_cnn14_siren_rescue_and_noise_rejection():
    backbone = PannsCNN14(ROOT / "artifacts" / "audio" / "Cnn14_mAP=0.431.pth", device="cpu")
    clf = DownstreamAudioClassifier(ROOT / "artifacts" / "audio" / "downstream_mlp.pt", device="cpu")

    # Real ESC-50 siren clip (5-117118-A-42.wav): baseline MLP misclassified 1s slice as 'wind',
    # upgraded pipeline rescues via CNN14 AudioSet 'Civil defense siren'
    siren_wav, sr = sf.read(
        str(ROOT / "datasets" / "ESC-50" / "ESC-50-master" / "audio" / "5-117118-A-42.wav"),
        dtype="float32",
    )
    siren_32k = resample_mono_audio(siren_wav, sr, 32000)[:32000]
    eff, conf, _, ev = clf.classify_waveform(backbone, siren_32k, sample_rate=32000, timestamp=0.0)
    assert eff == "siren"
    assert conf >= 0.35
    assert ev.metadata["rescued_by_audioset"] is True
    assert ev.metadata["alert_eligible"] is True
    assert ev.feature.shape == (2048,)

    # Real car horn clip (5-179860-A-43.wav) across stream reset (timestamp=0.0 again)
    horn_wav, sr = sf.read(
        str(ROOT / "datasets" / "ESC-50" / "ESC-50-master" / "audio" / "5-179860-A-43.wav"),
        dtype="float32",
    )
    horn_32k = resample_mono_audio(horn_wav, sr, 32000)[:32000]
    eff_h, conf_h, _, ev_h = clf.classify_waveform(backbone, horn_32k, sample_rate=32000, timestamp=0.0)
    assert eff_h == "car_horn"
    assert conf_h > 0.90
    assert ev_h.metadata["alert_eligible"] is True
