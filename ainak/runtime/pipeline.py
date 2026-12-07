from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import torch

from ..audio_output.speech import LocalSpeech
from ..decision.alert_engine import Alert, AlertEngine
from ..models.fusion.transformer import MultimodalTransformer
from .config_loader import load_alerts_config, load_fusion_config
from .events import ModelEvent
from .synchronization import TemporalSynchronizer


@dataclass
class PipelineResult:
    timestamp: float
    contributing_modalities: tuple[str, ...]
    transformer_used: bool
    context: list[float] | None
    priority: float
    confidence: float
    alert_type: str
    alert: Alert | None
    modality_contributions: list[float] | None = None
    fusion_attempted: bool = False
    fusion_error: str | None = None
    fusion_checkpoint_id: str | None = None
    selected_window_timestamps: tuple[float, ...] = ()
    modality_validity: dict[str, bool] = field(default_factory=dict)
    feature_dimensions: dict[str, int | None] = field(default_factory=dict)
    decision_reason: str | None = None
    stream_resets: int = 0


class MultimodalPipeline:
    """Fuse timestamped branch features without treating an untrained model as ready."""

    def __init__(
        self,
        fusion: MultimodalTransformer | None,
        trained: bool = False,
        device: str = "cpu",
        stale_after: float | None = None,
        window: float | None = None,
        alert_engine: AlertEngine | None = None,
        speech: Any = None,
        sequence_length: int | None = None,
        lookback_seconds: float | None = None,
        checkpoint_metadata: dict[str, Any] | None = None,
        blocked_reason: str | None = None,
        _test_only_allow_untrained: bool = False,
        *,
        auto_reset_on_stream_switch: bool | None = None,
        fusion_config: dict[str, Any] | None = None,
        alerts_config: dict[str, Any] | None = None,
    ):
        self.fusion_config = fusion_config if fusion_config is not None else load_fusion_config()
        self.alerts_config = alerts_config if alerts_config is not None else load_alerts_config()
        align_cfg = self.fusion_config.get("temporal_alignment", {}) or {}
        model_cfg = self.fusion_config.get("model", {}) or {}

        resolved_stale = float(stale_after if stale_after is not None else align_cfg.get("max_feature_age_seconds", 1.5))
        resolved_window = float(window if window is not None else align_cfg.get("temporal_window_seconds", 1.5))
        resolved_seq_len = int(sequence_length if sequence_length is not None else model_cfg.get("sequence_length", 8))
        resolved_lookback = float(lookback_seconds if lookback_seconds is not None else align_cfg.get("lookback_seconds", 8.0))
        resolved_auto_reset = bool(
            auto_reset_on_stream_switch
            if auto_reset_on_stream_switch is not None
            else align_cfg.get("auto_reset_on_stream_switch", True)
        )

        if trained and fusion is None:
            raise ValueError("trained=True requires a loaded fusion model")
        if trained and not _test_only_allow_untrained:
            if not isinstance(checkpoint_metadata, dict) or checkpoint_metadata.get("verified_trained") is not True:
                raise ValueError("trained fusion requires metadata verified by the real-data checkpoint loader")
            split = checkpoint_metadata.get("recording_split", {})
            groups = [split.get(name) for name in ("train", "validation", "test")] if isinstance(split, dict) else []
            if (
                checkpoint_metadata.get("trained_on_real_data") is not True
                or not isinstance(checkpoint_metadata.get("checkpoint_id"), str)
                or not checkpoint_metadata["checkpoint_id"].startswith("sha256:")
                or not isinstance(checkpoint_metadata.get("training_manifest_sha256"), str)
                or len(checkpoint_metadata["training_manifest_sha256"]) != 64
                or len(groups) != 3
                or any(not isinstance(value, list) or not value for value in groups)
                or any(
                    not isinstance(checkpoint_metadata.get(key), int) or checkpoint_metadata[key] < 1
                    for key in ("training_examples", "validation_examples", "test_examples")
                )
            ):
                raise ValueError("fusion checkpoint metadata is incomplete or lacks held-out real-data provenance")
            sets = [set(value) for value in groups]
            if any(sets[left] & sets[right] for left, right in ((0, 1), (0, 2), (1, 2))):
                raise ValueError("fusion checkpoint participant/session splits overlap")
        if resolved_seq_len < 1 or resolved_lookback <= 0:
            raise ValueError("sequence_length and lookback_seconds must be positive")
        if (
            not math.isfinite(resolved_stale)
            or resolved_stale <= 0
            or not math.isfinite(resolved_window)
            or resolved_window <= 0
        ):
            raise ValueError("staleness and synchronization windows must be finite and positive")

        self.fusion = fusion
        self.trained = bool(trained)
        self.device = device
        self.checkpoint_metadata = checkpoint_metadata or {}
        self.checkpoint_id = self.checkpoint_metadata.get("checkpoint_id")
        self.blocked_reason = blocked_reason or "trained fusion checkpoint unavailable"
        self.sequence_length = resolved_seq_len
        self.lookback_seconds = resolved_lookback
        self.sync = TemporalSynchronizer(
            resolved_stale,
            resolved_window,
            max_gap_seconds=float(align_cfg.get("max_gap_seconds", 3.0)),
            auto_reset_on_stream_switch=resolved_auto_reset,
            config=self.fusion_config,
        )
        self.alerts = alert_engine if alert_engine is not None else AlertEngine(config=self.alerts_config)
        self.speech = speech
        self.invocation_attempts = 0
        self.successful_invocations = 0
        self.failed_invocations = 0
        self.stream_resets = 0
        if self.fusion is not None:
            self.fusion.eval()

    def push(self, event: ModelEvent) -> bool:
        reset_occurred = self.sync.push(event)
        if reset_occurred:
            self.alerts.reset()
            self.stream_resets += 1
        return reset_occurred

    def _emit_speech(self, alert: Alert | None) -> None:
        if alert is None or self.speech is None:
            return
        prio = int(round(alert.priority * 100))
        if isinstance(self.speech, LocalSpeech):
            self.speech.say(alert.text, priority=prio, zone=alert.direction)
        else:
            self.speech.say(alert.text, priority=prio)

    def _fallback_result(
        self,
        timestamp: float,
        present: dict[str, ModelEvent],
        observations: list[dict[str, Any]],
        reason: str | None = None,
        *,
        attempted: bool = False,
        window_timestamps: tuple[float, ...] = (),
        modality_validity: dict[str, bool] | None = None,
        feature_dimensions: dict[str, int | None] | None = None,
    ) -> PipelineResult:
        # Decide fallback alert strictly once here (never pre-mutated before fusion check)
        alert = self.alerts.decide(observations, timestamp) if present else None
        self._emit_speech(alert)
        diag_reason = self.alerts.last_diagnostic.reason if self.alerts.last_diagnostic else "no_actionable_event"
        return PipelineResult(
            timestamp,
            tuple(sorted(present)),
            False,
            None,
            0.0,
            0.0,
            "fallback" if alert else "none",
            alert,
            fusion_attempted=attempted,
            fusion_error=reason,
            fusion_checkpoint_id=self.checkpoint_id,
            selected_window_timestamps=window_timestamps,
            modality_validity=modality_validity or {},
            feature_dimensions=feature_dimensions or {},
            decision_reason=diag_reason if present else "no_fresh_modalities",
            stream_resets=self.stream_resets,
        )

    def infer(self, timestamp: float) -> PipelineResult:
        if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("inference timestamp must be finite nonnegative session seconds")
        ts = float(timestamp)
        frame = self.sync.align(ts)
        present = {
            name: event
            for name, event in frame.events.items()
            if event is not None and event.available
        }
        observations: list[dict[str, Any]] = []
        for modality, event in present.items():
            for item in event.labels:
                observations.append({**item, "timestamp": event.timestamp, "modality": modality})

        if not self.trained or self.fusion is None:
            reason = self.blocked_reason if not self.trained else "fusion model unavailable"
            return self._fallback_result(ts, present, observations, reason)
        if not present:
            return self._fallback_result(
                ts,
                present,
                observations,
                "no_fresh_modalities: all observations are missing, unavailable, future-dated, or stale",
            )

        order = ("vision", "audio", "gesture")
        history = self.sync.history(ts, self.sequence_length, self.lookback_seconds)
        window_timestamps = tuple(item.timestamp for item in history)
        modality_validity = {
            name: any(item.events[name] is not None and item.events[name].available for item in history)
            for name in order
        }
        feature_dimensions: dict[str, int | None] = {name: None for name in order}
        features: dict[str, list[torch.Tensor]] = {name: [] for name in order}
        mask = torch.zeros(1, len(history), len(order), dtype=torch.bool, device=self.device)
        relative_times = []

        for time_index, aligned in enumerate(history):
            relative_times.append(aligned.timestamp - history[0].timestamp)
            for modality_index, name in enumerate(order):
                event = aligned.events[name]
                expected = self.fusion.projections[name][0].in_features
                if event is None or not event.available:
                    features[name].append(torch.zeros(expected, dtype=torch.float32))
                    continue
                try:
                    values = np.asarray(event.feature, dtype=np.float32)
                except Exception as exc:
                    reason = f"invalid_{name}_feature: cannot convert feature to a numeric vector ({type(exc).__name__}: {exc})"
                    return self._fallback_result(
                        ts,
                        present,
                        observations,
                        reason,
                        window_timestamps=window_timestamps,
                        modality_validity=modality_validity,
                        feature_dimensions=feature_dimensions,
                    )
                if values.ndim != 1 or values.size != expected:
                    reason = f"invalid_{name}_feature_shape: expected [{expected}], got {list(values.shape)}"
                    return self._fallback_result(
                        ts,
                        present,
                        observations,
                        reason,
                        window_timestamps=window_timestamps,
                        modality_validity=modality_validity,
                        feature_dimensions=feature_dimensions,
                    )
                if not np.isfinite(values).all():
                    reason = f"invalid_{name}_feature_values: feature contains NaN or Inf"
                    return self._fallback_result(
                        ts,
                        present,
                        observations,
                        reason,
                        window_timestamps=window_timestamps,
                        modality_validity=modality_validity,
                        feature_dimensions=feature_dimensions,
                    )
                feature_dimensions[name] = int(values.size)
                features[name].append(torch.from_numpy(values.copy()))
                mask[0, time_index, modality_index] = True

        if not bool(mask.any()):
            return self._fallback_result(
                ts,
                present,
                observations,
                "no_valid_modalities_in_selected_fusion_window",
                window_timestamps=window_timestamps,
                modality_validity=modality_validity,
                feature_dimensions=feature_dimensions,
            )

        feature_tensors = {
            name: torch.stack(values).unsqueeze(0).to(self.device)
            for name, values in features.items()
        }
        times = torch.tensor([relative_times], dtype=torch.float32, device=self.device)
        self.invocation_attempts += 1
        try:
            with torch.no_grad():
                out = self.fusion(feature_tensors, mask, times)
            if not all(hasattr(out, name) for name in ("context", "priority", "confidence", "alert_logits", "modality_contributions")):
                raise TypeError("fusion forward returned an incompatible output object")
            self.successful_invocations += 1
        except Exception as exc:
            self.failed_invocations += 1
            reason = f"transformer_forward_failed: {type(exc).__name__}: {exc}"
            return self._fallback_result(
                ts,
                present,
                observations,
                reason,
                attempted=True,
                window_timestamps=window_timestamps,
                modality_validity=modality_validity,
                feature_dimensions=feature_dimensions,
            )

        idx = int(out.alert_logits[0].argmax().item())
        alert_type = ("none", "informational", "caution", "urgent")[idx]
        learned = {
            "trained": True,
            "priority": float(out.priority[0]),
            "confidence": float(out.confidence[0]),
            "alert_type": alert_type,
        }
        # Decide exactly once using fused predictions + active observations
        alert = self.alerts.decide(observations, ts, fusion=learned)
        self._emit_speech(alert)
        decision_reason = self.alerts.last_diagnostic.reason if self.alerts.last_diagnostic else None

        contributing = tuple(name for name in order if modality_validity[name])
        return PipelineResult(
            ts,
            contributing,
            True,
            out.context[0].cpu().tolist(),
            learned["priority"],
            learned["confidence"],
            alert_type,
            alert,
            out.modality_contributions[0].cpu().tolist(),
            fusion_attempted=True,
            fusion_checkpoint_id=self.checkpoint_id,
            selected_window_timestamps=window_timestamps,
            modality_validity=modality_validity,
            feature_dimensions=feature_dimensions,
            decision_reason=decision_reason,
            stream_resets=self.stream_resets,
        )
