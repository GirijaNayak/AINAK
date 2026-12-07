from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

from .config_loader import load_fusion_config
from .events import ModelEvent


@dataclass
class SynchronizedFrame:
    timestamp: float
    events: dict[str, ModelEvent | None]


class TemporalSynchronizer:
    """Retains the newest observation per modality and masks stale/out-of-window inputs."""

    def __init__(
        self,
        stale_after_seconds: float | None = None,
        window_seconds: float | None = None,
        *,
        max_gap_seconds: float | None = None,
        auto_reset_on_stream_switch: bool = False,
        config: dict[str, Any] | None = None,
    ):
        cfg = config if config is not None else load_fusion_config()
        align_cfg = cfg.get("temporal_alignment", {}) or {}
        stale = float(stale_after_seconds if stale_after_seconds is not None else align_cfg.get("max_feature_age_seconds", 1.5))
        win = float(window_seconds if window_seconds is not None else align_cfg.get("temporal_window_seconds", 1.5))
        gap = float(max_gap_seconds if max_gap_seconds is not None else align_cfg.get("max_gap_seconds", 3.0))

        if stale <= 0 or win <= 0 or gap <= 0:
            raise ValueError("time limits must be positive")
        self.stale_after_seconds = stale
        self.window_seconds = win
        self.max_gap_seconds = gap
        self.auto_reset_on_stream_switch = bool(auto_reset_on_stream_switch)
        self.last_reset_reason: str | None = None
        self.reset_count: int = 0
        self._last_global_timestamp: float | None = None
        self._events: dict[str, deque[ModelEvent]] = {k: deque(maxlen=128) for k in ("vision", "audio", "gesture")}

    def push(self, event: ModelEvent) -> bool:
        """Push timestamped ModalityEvent. Returns True if stream-switch reset occurred."""
        if event.modality not in self._events:
            raise ValueError(f"unknown modality {event.modality}")
        if not isinstance(event.timestamp, (int, float)) or not math.isfinite(event.timestamp) or event.timestamp < 0:
            raise ValueError("event timestamp must be finite nonnegative session seconds")
        if not isinstance(event.confidence, (int, float)) or not math.isfinite(event.confidence) or not 0 <= event.confidence <= 1:
            raise ValueError("event confidence must be finite and in [0,1]")
        if not isinstance(event.latency_ms, (int, float)) or not math.isfinite(event.latency_ms) or event.latency_ms < 0:
            raise ValueError("event latency_ms must be finite and nonnegative")

        ts = float(event.timestamp)
        queue = self._events[event.modality]
        mod_non_monotonic = bool(queue and ts < queue[-1].timestamp)
        global_non_monotonic = self._last_global_timestamp is not None and ts < self._last_global_timestamp
        gap_exceeded = (
            self._last_global_timestamp is not None
            and (ts - self._last_global_timestamp) > self.max_gap_seconds
        )

        reset_occurred = False
        if self.auto_reset_on_stream_switch and (mod_non_monotonic or global_non_monotonic or gap_exceeded):
            reason = "non_monotonic_timestamp" if (mod_non_monotonic or global_non_monotonic) else "stream_gap_exceeded"
            self.clear()
            self.last_reset_reason = reason
            self.reset_count += 1
            reset_occurred = True
        elif mod_non_monotonic:
            raise ValueError("events must arrive in nondecreasing timestamp order per modality")
        else:
            self.last_reset_reason = None

        self._events[event.modality].append(event)
        self._last_global_timestamp = ts if self._last_global_timestamp is None else max(self._last_global_timestamp, ts)
        return reset_occurred

    def align(self, timestamp: float) -> SynchronizedFrame:
        if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("alignment timestamp must be finite nonnegative session seconds")
        ts = float(timestamp)
        max_age = min(self.stale_after_seconds, self.window_seconds)
        aligned: dict[str, ModelEvent | None] = {}
        for name, queue in self._events.items():
            candidate = next((e for e in reversed(queue) if e.timestamp <= ts), None)
            if candidate is None or (ts - candidate.timestamp) > max_age:
                aligned[name] = None
            else:
                aligned[name] = candidate
        return SynchronizedFrame(ts, aligned)

    def history(self, timestamp: float, max_steps: int = 8, lookback_seconds: float = 8.) -> list[SynchronizedFrame]:
        """Return timestamp anchors with modality observations aligned independently."""
        if max_steps < 1 or lookback_seconds <= 0:
            raise ValueError("max_steps and lookback_seconds must be positive")
        ts = float(timestamp)
        cutoff = ts - lookback_seconds
        anchors = sorted({
            event.timestamp
            for queue in self._events.values()
            for event in queue
            if cutoff <= event.timestamp <= ts
        })
        anchors.append(ts)
        anchors = sorted(set(anchors))[-max_steps:]
        return [self.align(anchor) for anchor in anchors]

    def clear(self) -> None:
        for queue in self._events.values():
            queue.clear()
        self._last_global_timestamp = None

