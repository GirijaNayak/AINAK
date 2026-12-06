"""Downstream classifier and inference module for PANNs CNN14 audio embeddings."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict
from pathlib import Path
import time
from typing import Any
import numpy as np
import torch
from torch import nn

from ...runtime.events import ModelEvent
from .classifier import AudioSignalStats, analyze_audio_signal, resample_mono_audio
from .config_loader import build_audio_category_lookup, load_audio_config


class AudioMLP(nn.Module):
    """Downstream Multi-Layer Perceptron trained on 2,048-D PANNs embeddings."""

    def __init__(self, input_dim: int = 2048, hidden_dim: int = 256, num_classes: int = 50, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownstreamAudioClassifier:
    """Inference wrapper for trained downstream environmental sound classifier.

    Features:
    - Config-driven per-category confidence calibration & top-1/top-2 margin gating.
    - Quiet-room RMS/dBFS silence floor & stationary background-noise suppression.
    - CNN14 AudioSet cue rescue for safety threats & speech (without altering 50-class MLP).
    - Impulsive onset fast-path vs. continuous EMA temporal smoothing & persistence.
    - Per-class alert cooldown & automatic stream-reset on non-monotonic/gapped timestamps.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cpu",
        confidence_threshold: float | None = None,
        smoothing_window: int | None = None,
        config_path: str | Path | None = None,
    ):
        self.device = device
        cfg = load_audio_config(config_path)
        self.config = cfg

        prep_cfg = cfg.get("preprocessing", {})
        noise_cfg = cfg.get("stationary_noise", {})
        smooth_cfg = cfg.get("temporal_smoothing", {})
        robust_cfg = cfg.get("noise_robustness", {})
        rescue_cfg = cfg.get("audioset_cue_rescue", {})

        self._explicit_conf_override = confidence_threshold is not None
        self.confidence_threshold = float(
            confidence_threshold
            if confidence_threshold is not None
            else robust_cfg.get("uncertainty_threshold", 0.35)
        )
        self.smoothing_window = int(
            smoothing_window
            if smoothing_window is not None
            else smooth_cfg.get("smoothing_window", robust_cfg.get("temporal_smoothing_window", 3))
        )

        # Quiet-room & stationary-noise parameters
        self.quiet_rms_floor = float(prep_cfg.get("quiet_rms_floor", 0.002))
        self.quiet_dbfs_floor = float(prep_cfg.get("quiet_dbfs_floor", -54.0))
        self.stationary_noise_enabled = bool(noise_cfg.get("enabled", True))
        self.max_temporal_cv = float(noise_cfg.get("max_temporal_cv", 0.12))
        self.max_onset_ratio = float(noise_cfg.get("max_onset_ratio", 1.25))
        self.adaptive_floor_alpha = float(noise_cfg.get("adaptive_floor_alpha", 0.20))
        self.min_snr_ratio_above_floor = float(noise_cfg.get("min_snr_ratio_above_floor", 1.4))
        self.suppressed_audioset_tags = {
            str(t).lower().strip() for t in (noise_cfg.get("suppressed_audioset_tags") or [])
        }

        # Temporal smoothing & onset parameters
        self.ema_alpha = float(smooth_cfg.get("ema_alpha", 0.65))
        self.max_gap_seconds = float(smooth_cfg.get("max_gap_seconds", 2.5))
        self.impulsive_onset_ratio = float(smooth_cfg.get("impulsive_onset_ratio", 2.2))
        self.impulsive_temporal_cv = float(smooth_cfg.get("impulsive_temporal_cv", 0.45))

        # Per-category & AudioSet rescue policies
        self._category_lookup = build_audio_category_lookup(cfg)
        self._rescue_enabled = bool(rescue_cfg.get("enabled", True))
        self._rescue_override_chronic = bool(rescue_cfg.get("override_chronic_background", True))
        self._rescue_cues = rescue_cfg.get("cues", {}) or {}

        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Downstream audio checkpoint missing: {path}")

        payload = torch.load(path, map_location=device, weights_only=False)
        self.classes = payload["classes"]
        self.model_type = payload.get("model_type", "mlp")
        self.num_classes = len(self.classes)

        if self.model_type == "mlp":
            self.model = AudioMLP(
                input_dim=payload.get("input_dim", 2048),
                hidden_dim=payload.get("hidden_dim", 256),
                num_classes=self.num_classes,
                dropout=payload.get("dropout", 0.2),
            ).to(device)
            self.model.load_state_dict(payload["state_dict"])
            self.model.eval()
        else:
            raise ValueError(f"Unsupported downstream model type: {self.model_type}")

        self._history: deque[np.ndarray] = deque(maxlen=max(1, self.smoothing_window))
        self._ema_probs: np.ndarray | None = None
        self._last_timestamp: float | None = None
        self._last_candidate_class: str | None = None
        self._hit_counts: dict[str, int] = {}
        self._last_alert_ts: dict[str, float] = {}
        self._bg_rms_floor: float | None = None

    def reset_state(self) -> None:
        """Reset temporal smoothing, persistence hits, cooldowns, and background floor."""
        self._history.clear()
        self._ema_probs = None
        self._last_timestamp = None
        self._last_candidate_class = None
        self._hit_counts.clear()
        self._last_alert_ts.clear()
        self._bg_rms_floor = None

    @staticmethod
    def _coerce_stats(signal_stats: AudioSignalStats | dict[str, Any] | None) -> dict[str, Any] | None:
        if signal_stats is None:
            return None
        if isinstance(signal_stats, AudioSignalStats):
            return asdict(signal_stats)
        return dict(signal_stats)

    @staticmethod
    def _coerce_audioset_scores(
        audioset_scores: dict[str, float] | list[tuple[str, float]] | None,
    ) -> dict[str, float]:
        if not audioset_scores:
            return {}
        if isinstance(audioset_scores, dict):
            return {str(k).lower().strip(): float(v) for k, v in audioset_scores.items()}
        return {str(k).lower().strip(): float(v) for k, v in audioset_scores}

    def _silent_response(
        self,
        vec: np.ndarray,
        now: float,
        start: float,
        *,
        is_stationary: bool,
        stats_dict: dict[str, Any] | None,
    ) -> tuple[str, float, list[dict[str, Any]], ModelEvent]:
        top_k_list = [{"class": "silence / ambient", "confidence": 1.0}]
        latency = (time.perf_counter() - start) * 1000.0
        event = ModelEvent(
            modality="audio",
            timestamp=now,
            feature=vec.reshape(-1),
            confidence=0.0,
            labels=top_k_list,
            available=True,
            latency_ms=latency,
            metadata={
                "top_class": "silence / ambient",
                "effective_class": "silence / ambient",
                "is_silent": True,
                "is_stationary_noise": is_stationary,
                "is_uncertain": False,
                "is_impulsive": False,
                "rescued_by_audioset": False,
                "calibration_accepted": False,
                "alert_eligible": False,
                "cooldown_suppressed": False,
                "raw_confidence": 0.0,
                "smoothed_confidence": 0.0,
                "smoothing_window_size": len(self._history),
                "signal_stats": stats_dict,
            },
        )
        return "silence / ambient", 0.0, top_k_list, event

    def _find_audioset_cue(self, score_map: dict[str, float]) -> tuple[str | None, float, str | None]:
        if not self._rescue_enabled or not score_map:
            return None, 0.0, None
        best_cue = None
        best_score = 0.0
        best_tag = None
        for cue_name, cue_cfg in self._rescue_cues.items():
            if not isinstance(cue_cfg, dict):
                continue
            min_score = float(cue_cfg.get("min_score", 0.25))
            for label in cue_cfg.get("labels", []) or []:
                score = score_map.get(str(label).lower().strip(), 0.0)
                if score >= min_score and score > best_score:
                    best_score = score
                    best_cue = str(cue_name)
                    best_tag = str(label)
        return best_cue, float(best_score), best_tag

    def predict_embedding(
        self,
        embedding: np.ndarray,
        timestamp: float | None = None,
        top_k: int = 5,
        signal_stats: AudioSignalStats | dict[str, Any] | None = None,
        audioset_scores: dict[str, float] | list[tuple[str, float]] | None = None,
    ) -> tuple[str, float, list[dict[str, Any]], ModelEvent]:
        """Classify a 2,048-dimensional PANNs embedding with noise & calibration gates."""
        now = time.time() if timestamp is None else float(timestamp)
        start = time.perf_counter()

        vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if vec.shape[1] != 2048:
            raise ValueError(f"Expected 2048-D embedding, got {vec.shape[1]}")

        # Timestamp & stream-reset guard
        if self._last_timestamp is not None:
            dt = now - self._last_timestamp
            if dt <= 0.0 or dt > self.max_gap_seconds:
                self.reset_state()
        self._last_timestamp = now

        stats_dict = self._coerce_stats(signal_stats)
        as_scores = self._coerce_audioset_scores(audioset_scores)
        is_impulsive = False

        if stats_dict is not None:
            rms = float(stats_dict.get("rms", 0.0))
            dbfs = float(stats_dict.get("dbfs", -120.0))
            t_cv = float(stats_dict.get("temporal_cv", 1.0))
            onset = float(stats_dict.get("onset_ratio", 2.0))
            is_dc_only = bool(stats_dict.get("is_dc_only", False))

            # Tier 2 quiet-room / near-silence gate
            if is_dc_only or rms < self.quiet_rms_floor or dbfs < self.quiet_dbfs_floor:
                return self._silent_response(vec, now, start, is_stationary=False, stats_dict=stats_dict)

            is_impulsive = bool(onset >= self.impulsive_onset_ratio or t_cv >= self.impulsive_temporal_cv)

            # Stationary background-noise immunity (fan/HVAC/steady tone)
            if self.stationary_noise_enabled:
                flat_envelope = t_cv < self.max_temporal_cv and onset < self.max_onset_ratio
                top_as_tag = max(as_scores.items(), key=lambda kv: kv[1])[0] if as_scores else ""
                suppressed_tag = top_as_tag in self.suppressed_audioset_tags and t_cv < (self.max_temporal_cv * 1.4)
                near_bg_floor = (
                    self._bg_rms_floor is not None
                    and rms < self._bg_rms_floor * self.min_snr_ratio_above_floor
                    and not is_impulsive
                    and t_cv < 0.20
                )
                if flat_envelope or suppressed_tag or near_bg_floor:
                    if self._bg_rms_floor is None:
                        self._bg_rms_floor = rms
                    else:
                        a = self.adaptive_floor_alpha
                        self._bg_rms_floor = (1.0 - a) * self._bg_rms_floor + a * min(rms, self._bg_rms_floor * 2.0)
                    return self._silent_response(vec, now, start, is_stationary=True, stats_dict=stats_dict)
                elif self._bg_rms_floor is None and rms < 0.05:
                    self._bg_rms_floor = rms

        with torch.no_grad():
            x = torch.from_numpy(vec).to(self.device)
            logits = self.model(x)
            raw_probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        raw_top_idx = int(np.argmax(raw_probs))
        raw_top_class = self.classes[raw_top_idx]
        raw_top_conf = float(raw_probs[raw_top_idx])
        raw_policy = self._category_lookup.get(raw_top_class.lower(), {})

        # Impulsive safety/onset fast-path avoids diluting sudden alerts across prior quiet frames
        if is_impulsive and (raw_policy.get("group") == "safety_critical" or raw_top_conf >= 0.70):
            smoothed_probs = raw_probs.copy()
            self._ema_probs = raw_probs.copy()
        elif self._ema_probs is None:
            smoothed_probs = raw_probs.copy()
            self._ema_probs = smoothed_probs
        else:
            smoothed_probs = self.ema_alpha * raw_probs + (1.0 - self.ema_alpha) * self._ema_probs
            self._ema_probs = smoothed_probs

        self._history.append(raw_probs)

        ranked_indices = np.argsort(smoothed_probs)[::-1]
        top_idx = int(ranked_indices[0])
        second_idx = int(ranked_indices[1]) if len(ranked_indices) > 1 else top_idx
        top_class = self.classes[top_idx]
        top_conf = float(smoothed_probs[top_idx])
        margin = float(top_conf - smoothed_probs[second_idx]) if second_idx != top_idx else top_conf

        top_k_list = [
            {"class": self.classes[i], "confidence": float(smoothed_probs[i])}
            for i in ranked_indices[:top_k]
        ]

        default_policy = {
            "group": "contextual_foreground",
            "confidence": self.confidence_threshold,
            "min_margin": 0.08,
            "min_hits": 1,
            "cooldown_seconds": 3.0,
            "severity": "informational",
            "suppress_alerts": False,
        }

        candidate_class = top_class
        candidate_conf = top_conf
        candidate_margin = margin
        rescued_by_audioset = False
        audioset_cue_label = None

        mlp_policy = self._category_lookup.get(top_class.lower(), default_policy)
        mlp_uncertain = (top_conf < mlp_policy["confidence"]) or (margin < mlp_policy["min_margin"] and top_conf < 0.85)

        cue_name, cue_score, cue_tag = self._find_audioset_cue(as_scores)
        if cue_name is not None:
            should_rescue = (
                mlp_uncertain
                or cue_name == "speech"
                or (self._rescue_override_chronic and mlp_policy["group"] == "chronic_background")
            )
            if should_rescue:
                rescued_by_audioset = True
                audioset_cue_label = cue_tag
                candidate_class = cue_name
                candidate_conf = float(max(cue_score, top_conf if top_class == cue_name else 0.0))
                candidate_margin = float(max(0.15, cue_score - 0.10))
                top_k_list = [{"class": candidate_class, "confidence": candidate_conf, "source": "audioset_cue_rescue"}] + [
                    item for item in top_k_list if item["class"] != candidate_class
                ]
                top_k_list = top_k_list[:top_k]

        policy = self._category_lookup.get(candidate_class.lower(), default_policy)
        if self._explicit_conf_override:
            req_conf = max(policy["confidence"], self.confidence_threshold)
        elif policy["group"] == "safety_critical":
            req_conf = policy["confidence"]
        else:
            req_conf = max(policy["confidence"], self.confidence_threshold)

        req_margin = float(policy["min_margin"])
        eff_min_hits = 1 if (is_impulsive and candidate_conf >= 0.70 and policy["group"] != "chronic_background") else int(policy["min_hits"])

        if candidate_class == self._last_candidate_class:
            hits = self._hit_counts.get(candidate_class, 0) + 1
        else:
            self._hit_counts.clear()
            hits = 1
        self._hit_counts[candidate_class] = hits
        self._last_candidate_class = candidate_class

        conf_ok = candidate_conf >= req_conf
        margin_ok = (candidate_margin >= req_margin) or (candidate_conf >= 0.85)
        hits_ok = hits >= eff_min_hits
        calibration_accepted = bool(conf_ok and margin_ok and hits_ok)

        is_uncertain = not calibration_accepted
        effective_class = "uncertain" if is_uncertain else candidate_class

        cooldown_sec = float(policy["cooldown_seconds"])
        last_alert = self._last_alert_ts.get(effective_class)
        cooldown_suppressed = bool(
            calibration_accepted and last_alert is not None and (now - last_alert) < cooldown_sec
        )
        alert_eligible = bool(
            calibration_accepted and (not policy["suppress_alerts"]) and (not cooldown_suppressed)
        )
        if alert_eligible:
            self._last_alert_ts[effective_class] = now

        latency = (time.perf_counter() - start) * 1000.0
        returned_conf = candidate_conf if rescued_by_audioset else top_conf

        event = ModelEvent(
            modality="audio",
            timestamp=now,
            feature=vec.reshape(-1),
            confidence=returned_conf,
            labels=top_k_list,
            available=True,
            latency_ms=latency,
            metadata={
                "top_class": candidate_class,
                "mlp_top_class": top_class,
                "effective_class": effective_class,
                "is_silent": False,
                "is_stationary_noise": False,
                "is_uncertain": is_uncertain,
                "is_impulsive": is_impulsive,
                "rescued_by_audioset": rescued_by_audioset,
                "audioset_cue_label": audioset_cue_label,
                "category_group": policy["group"],
                "severity": policy["severity"],
                "confidence_margin": round(candidate_margin, 4),
                "persistence_hits": hits,
                "required_hits": eff_min_hits,
                "calibration_accepted": calibration_accepted,
                "cooldown_suppressed": cooldown_suppressed,
                "alert_eligible": alert_eligible,
                "raw_confidence": raw_top_conf,
                "smoothed_confidence": returned_conf,
                "smoothing_window_size": len(self._history),
                "signal_stats": stats_dict,
            },
        )

        return effective_class, returned_conf, top_k_list, event

    def classify_waveform(
        self,
        backbone: Any,
        waveform: np.ndarray,
        sample_rate: int = 32000,
        timestamp: float | None = None,
        top_k: int = 5,
    ) -> tuple[str, float, list[dict[str, Any]], ModelEvent]:
        """End-to-end preprocessing, CNN14 feature extraction, and calibrated classification."""
        now = time.time() if timestamp is None else float(timestamp)
        mono_32k = resample_mono_audio(waveform, sample_rate, target_sr=32000)
        clean_x, stats = analyze_audio_signal(
            mono_32k,
            sample_rate=32000,
            remove_dc=bool(self.config.get("preprocessing", {}).get("dc_offset_removal", True)),
            frame_ms=float(self.config.get("stationary_noise", {}).get("frame_ms", 25.0)),
        )
        if stats.is_dc_only or stats.rms < self.quiet_rms_floor or stats.dbfs < self.quiet_dbfs_floor:
            return self._silent_response(
                np.zeros(2048, dtype=np.float32),
                now,
                time.perf_counter(),
                is_stationary=False,
                stats_dict=asdict(stats),
            )
        ranked, bb_event = backbone.infer(clean_x, sample_rate=32000, timestamp=now)
        return self.predict_embedding(
            bb_event.feature,
            timestamp=now,
            top_k=top_k,
            signal_stats=bb_event.metadata.get("signal_stats", stats),
            audioset_scores=bb_event.metadata.get("audioset_scores", ranked[:25]),
        )
