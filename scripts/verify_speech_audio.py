"""Verify AI AINAK Speech Detection & AudioSet Cue Rescue.

Mode A (default / offline):
    Uses Windows SAPI5 via ``pyttsx3`` (``save_to_file`` + ``runAndWait``) to generate
    a real spoken-word ``.wav`` clip into an ignored ``outputs/`` path, resamples it
    to 32 kHz mono, and verifies that ``PannsCNN14`` + ``DownstreamAudioClassifier``
    detects ``Speech`` via AudioSet cue rescue and produces an alert-eligible event.

Mode B (``--wav <path>``):
    Accepts any recorded 2-3s human voice ``.wav`` clip to verify ``Speech``
    detection, AudioSet cue rescue, and ``AlertEngine`` routing on real speech.

Honesty note:
    Default mode uses offline Windows SAPI5 TTS-synthesized speech (NOT a live
    microphone human voice recording). Use ``--wav <path>`` with a real
    microphone clip to verify natural human voice performance.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ainak.decision.alert_engine import AlertEngine
from ainak.models.audio.classifier import PannsCNN14, resample_mono_audio
from ainak.models.audio.downstream_classifier import DownstreamAudioClassifier
from ainak.runtime.config_loader import load_alerts_config


def _read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Load PCM WAV file via soundfile (if available) or stdlib wave as float32 mono."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        return arr, int(sr)
    except Exception:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sr = wf.getframerate()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            pcm = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1)
        return pcm.astype(np.float32), int(sr)


def synthesize_sapi_speech_wav(
    text: str,
    output_wav: Path,
    rate_wpm: int = 175,
) -> Path:
    """Synthesize a real spoken-word WAV clip using offline Windows SAPI5 (pyttsx3)."""
    import pyttsx3

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    engine = pyttsx3.init()
    try:
        engine.setProperty("rate", int(rate_wpm))
        engine.setProperty("volume", 1.0)
        engine.save_to_file(text, str(output_wav))
        engine.runAndWait()
    finally:
        try:
            engine.stop()
        except Exception:
            pass
    if not output_wav.is_file() or output_wav.stat().st_size <= 44:
        raise RuntimeError(f"pyttsx3 failed to write non-empty WAV at {output_wav}")
    return output_wav


def verify_speech_wav(
    wav_path: Path,
    *,
    audio_weights: Path = ROOT / "artifacts" / "audio" / "Cnn14_mAP=0.431.pth",
    downstream_weights: Path = ROOT / "artifacts" / "audio" / "downstream_mlp.pt",
    device: str = "cpu",
    source_kind: str = "live_wav_recording",
    backbone: PannsCNN14 | None = None,
    classifier: DownstreamAudioClassifier | None = None,
) -> dict[str, Any]:
    """Run PANNs CNN14 + DownstreamAudioClassifier + AlertEngine check on a speech WAV."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"Speech WAV file not found: {wav_path}")

    waveform, orig_sr = _read_wav_mono(wav_path)
    duration_sec = float(len(waveform) / max(orig_sr, 1))
    wav_32k = resample_mono_audio(waveform, orig_sr, 32000)

    cnn14 = backbone or PannsCNN14(audio_weights, device=device)
    clf = classifier or DownstreamAudioClassifier(downstream_weights, device=device)
    clf.reset_state()

    ts = time.time()
    audioset_tags, bb_event = cnn14.infer(wav_32k, 32000, timestamp=ts)
    eff_class, eff_conf, top_k, ds_event = clf.classify_waveform(
        cnn14, wav_32k, 32000, timestamp=ts, top_k=5
    )

    alerts_cfg = load_alerts_config()
    engine = AlertEngine(config=alerts_cfg)
    obs = {
        "modality": "audio",
        "class": eff_class,
        "confidence": float(eff_conf),
        "timestamp": ts,
    }
    alert = engine.decide([obs], now=ts)
    diag = engine.last_diagnostic

    speech_tag_scores = {
        label: float(round(score, 4))
        for label, score in audioset_tags[:10]
        if "speech" in label.lower() or "narration" in label.lower()
    }
    meta = ds_event.metadata or {}
    rescued = bool(meta.get("rescued_by_audioset", False))
    passed = bool(eff_class == "speech" and meta.get("alert_eligible", False))

    return {
        "passed": passed,
        "source_kind": source_kind,
        "honesty_note": (
            "Offline Windows SAPI5 TTS-synthesized speech (pyttsx3); NOT a live microphone recording."
            if source_kind == "offline_tts_synthesized_sapi5"
            else "User-supplied local WAV recording."
        ),
        "wav_path": str(wav_path),
        "original_sample_rate": int(orig_sr),
        "duration_seconds": round(duration_sec, 3),
        "top_audioset_tags": [
            {"label": label, "score": round(float(score), 4)}
            for label, score in audioset_tags[:5]
        ],
        "speech_related_audioset_tags": speech_tag_scores,
        "downstream_top_k": top_k,
        "effective_class": eff_class,
        "effective_confidence": round(float(eff_conf), 4),
        "rescued_by_audioset": rescued,
        "audioset_cue_label": meta.get("audioset_cue_label"),
        "alert_eligible": bool(meta.get("alert_eligible", False)),
        "alert_triggered": alert is not None,
        "alert": (
            {
                "tier": alert.tier,
                "kind": alert.kind,
                "priority": round(float(alert.priority), 4),
                "text": alert.text,
                "direction": alert.direction,
            }
            if alert is not None
            else {"suppressed_reason": diag.reason if diag else "suppressed"}
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify AI AINAK Speech AudioSet cue rescue using SAPI5 TTS or a real WAV file."
    )
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help="Optional path to a recorded 2-3s human voice WAV clip (Mode B).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "speech_verify.wav",
        help="Ignored output WAV path when synthesizing SAPI5 TTS speech (Mode A).",
    )
    parser.add_argument(
        "--text",
        default="Excuse me, watch out, vehicle approaching ahead.",
        help="Spoken phrase to synthesize in offline Mode A.",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    if args.wav is not None:
        result = verify_speech_wav(
            args.wav,
            device=args.device,
            source_kind="live_wav_recording",
        )
    else:
        wav_path = synthesize_sapi_speech_wav(args.text, args.output)
        result = verify_speech_wav(
            wav_path,
            device=args.device,
            source_kind="offline_tts_synthesized_sapi5",
        )

    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
