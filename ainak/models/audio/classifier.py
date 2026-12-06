"""PANNs CNN14 audio backbone adapter, signal diagnostics, and preprocessing hygiene."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import time
from typing import Any
import numpy as np

from ...runtime.events import ModelEvent
from .config_loader import load_audio_config


@dataclass(frozen=True)
class AudioSignalStats:
    """Lightweight time- and frequency-domain waveform statistics for gating."""

    rms: float
    dbfs: float
    peak: float
    crest_factor: float
    temporal_cv: float
    onset_ratio: float
    spectral_flatness: float
    spectral_crest: float
    dc_offset: float
    is_dc_only: bool


def prepare_audio_window(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Validate mono CNN14 input; sample-rate conversion is explicit at the caller."""
    if sample_rate != 32000:
        raise ValueError("PANNs CNN14 expects mono 32 kHz waveform; resample explicitly before calling")
    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if x.size < sample_rate // 4:
        raise ValueError("audio window is too short (minimum 250 ms)")
    if not np.isfinite(x).all():
        raise ValueError("audio contains NaN or infinite samples")
    x = np.clip(x, -1.0, 1.0)
    if float(np.sqrt(np.mean(x * x))) < 1e-5:
        raise ValueError("audio window is silence; no prediction emitted")
    return x


def resample_mono_audio(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int = 32000,
) -> np.ndarray:
    """Downmix multi-channel audio to mono and resample to target_sr."""
    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1 if x.shape[-1] <= 8 else 0, dtype=np.float32)
    x = x.reshape(-1)
    if orig_sr == target_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    import math
    import scipy.signal

    gcd = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    return scipy.signal.resample_poly(x, up, down).astype(np.float32)


def analyze_audio_signal(
    waveform: np.ndarray,
    sample_rate: int = 32000,
    remove_dc: bool = True,
    frame_ms: float = 25.0,
) -> tuple[np.ndarray, AudioSignalStats]:
    """Remove DC offset cleanly and compute fast time/spectral signal diagnostics."""
    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    x = np.clip(x, -1.0, 1.0)
    dc_offset = float(np.mean(x)) if x.size else 0.0
    if remove_dc and x.size:
        x = np.clip(x - dc_offset, -1.0, 1.0).astype(np.float32)

    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    dbfs = float(20.0 * np.log10(max(rms, 1e-9)))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    crest_factor = peak / max(rms, 1e-9)
    is_dc_only = rms < 1e-5

    frame_len = max(1, int((frame_ms / 1000.0) * sample_rate))
    n_frames = x.size // frame_len
    if n_frames >= 2:
        frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        mean_f = float(np.mean(frame_rms))
        med_f = float(np.median(frame_rms))
        temporal_cv = float(np.std(frame_rms) / max(mean_f, 1e-9))
        onset_ratio = float(np.max(frame_rms) / max(med_f, 1e-9))
    else:
        temporal_cv = 0.0
        onset_ratio = 1.0

    # Lightweight spectral flatness & crest on bounded slice (<= 8192 samples)
    if x.size >= 64:
        seg = x[: min(x.size, 8192)]
        mag_sq = np.abs(np.fft.rfft(seg)) ** 2 + 1e-12
        mean_pow = float(np.mean(mag_sq))
        spectral_flatness = float(np.exp(np.mean(np.log(mag_sq))) / max(mean_pow, 1e-12))
        spectral_crest = float(np.max(mag_sq) / max(mean_pow, 1e-12))
    else:
        spectral_flatness = 1.0
        spectral_crest = 1.0

    stats = AudioSignalStats(
        rms=rms,
        dbfs=dbfs,
        peak=peak,
        crest_factor=crest_factor,
        temporal_cv=temporal_cv,
        onset_ratio=onset_ratio,
        spectral_flatness=spectral_flatness,
        spectral_crest=spectral_crest,
        dc_offset=dc_offset,
        is_dc_only=is_dc_only,
    )
    return x, stats


class PannsCNN14:
    """Adapter for the AudioSet CNN14 (32 kHz) PANNs release and canonical preprocessing."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cpu",
        config_path: str | Path | None = None,
    ):
        self.path = Path(checkpoint)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"PANNs CNN14 checkpoint missing: {self.path}. Run `python -m ainak.interfaces.cli acquire audio`."
            )
        try:
            # panns-inference 0.1.1 shells out to Unix wget for labels. Point its standard cache at
            # our already acquired local official AudioSet CSV and suppress that broken Windows fallback.
            panns_home = self.path.parent / "panns-home"
            labels_file = panns_home / "panns_data" / "class_labels_indices.csv"
            if not labels_file.is_file():
                raise FileNotFoundError(
                    f"AudioSet class labels missing: {labels_file}. Re-run `python -m ainak.interfaces.cli acquire audio --allow-large`."
                )
            numba_cache = self.path.parent / "numba-cache"
            numba_cache.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("NUMBA_CACHE_DIR", str(numba_cache.resolve()))
            old_profile = os.environ.get("USERPROFILE")
            os.environ["USERPROFILE"] = str(panns_home)
            try:
                from panns_inference import AudioTagging, labels as panns_labels
            finally:
                if old_profile is None:
                    os.environ.pop("USERPROFILE", None)
                else:
                    os.environ["USERPROFILE"] = old_profile
        except ImportError as exc:
            raise RuntimeError("Install panns-inference to use CNN14") from exc
        try:
            self.model = AudioTagging(checkpoint_path=str(self.path), device=device)
        except Exception as exc:
            raise RuntimeError(f"CNN14 checkpoint failed panns_inference compatibility validation: {exc}") from exc

        self.labels = list(panns_labels)
        cfg = load_audio_config(config_path)
        self.config = cfg
        prep_cfg = cfg.get("preprocessing", {})
        noise_cfg = cfg.get("stationary_noise", {})
        self.dc_offset_removal = bool(prep_cfg.get("dc_offset_removal", True))
        self.frame_ms = float(noise_cfg.get("frame_ms", 25.0))

        # Pre-index AudioSet labels referenced by cue rescue & stationary noise suppression
        label_to_idx = {str(name): idx for idx, name in enumerate(self.labels)}
        tracked_names: set[str] = set(noise_cfg.get("suppressed_audioset_tags", []) or [])
        cues = (cfg.get("audioset_cue_rescue", {}) or {}).get("cues", {}) or {}
        for cue_cfg in cues.values():
            if isinstance(cue_cfg, dict):
                tracked_names.update(cue_cfg.get("labels", []) or [])
        self._tracked_audioset_indices: dict[str, int] = {
            name: label_to_idx[name] for name in tracked_names if name in label_to_idx
        }

    def infer(
        self,
        waveform: np.ndarray,
        sample_rate: int = 32000,
        timestamp: float | None = None,
    ) -> tuple[list[tuple[str, float]], ModelEvent]:
        now = time.time() if timestamp is None else float(timestamp)
        x = prepare_audio_window(waveform, sample_rate)
        start = time.perf_counter()

        clean_x, stats = analyze_audio_signal(
            x,
            sample_rate=sample_rate,
            remove_dc=self.dc_offset_removal,
            frame_ms=self.frame_ms,
        )
        # Preserve non-zero waveform for CNN14 when input was valid AC or intentional constant
        infer_wave = clean_x if not stats.is_dc_only else x

        clipwise, embedding = self.model.inference(infer_wave[None, :])
        probs = np.asarray(clipwise).reshape(-1)
        emb = np.asarray(embedding).reshape(-1).astype(np.float32)
        if len(probs) != len(self.labels):
            raise RuntimeError(
                f"class-map mismatch: model returned {len(probs)} scores, labels contain {len(self.labels)}"
            )

        ranked = sorted(
            ((str(self.labels[i]), float(probs[i])) for i in range(len(probs))),
            key=lambda pair: pair[1],
            reverse=True,
        )
        audioset_scores = {name: score for name, score in ranked[:25]}
        for name, idx in self._tracked_audioset_indices.items():
            audioset_scores[name] = float(probs[idx])

        latency = (time.perf_counter() - start) * 1000.0
        event = ModelEvent(
            modality="audio",
            timestamp=now,
            feature=emb,
            confidence=ranked[0][1] if ranked else 0.0,
            labels=[{"class": n, "confidence": s} for n, s in ranked[:10]],
            available=True,
            latency_ms=latency,
            metadata={
                "signal_stats": asdict(stats),
                "audioset_scores": audioset_scores,
            },
        )
        return ranked, event
