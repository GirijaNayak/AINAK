from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from ..audio_output.speech import compute_stereo_pan
from ..runtime.config_loader import load_alerts_config

_DEFAULT_SILENT_LABELS = frozenset({
    "nothing detected", "nothing", "none", "neutral", "idle",
    "uncertain", "silence", "ambient", "gated", "unknown",
})

_DESCRIPTION_MAP = {
    "car": "Vehicle",
    "sedan": "Vehicle",
    "suv": "Vehicle",
    "taxi": "Vehicle",
    "truck": "Large vehicle",
    "delivery truck": "Large vehicle",
    "pickup truck": "Large vehicle",
    "bus": "Bus",
    "city bus": "Bus",
    "school bus": "Bus",
    "motorcycle": "Motorcycle",
    "scooter": "Scooter",
    "bicycle": "Bicycle",
    "person": "Person",
    "pedestrian": "Pedestrian",
    "siren": "Siren",
    "car_horn": "Car horn",
    "horn": "Car horn",
    "alarm": "Alarm",
    "fire": "Fire hazard",
    "pothole": "Pothole",
    "stairs": "Stairs",
    "curb": "Curb",
    "speech": "Nearby speech",
}

_SCENARIO_PHRASES = {
    "VEHICLE_APPROACHING": "Vehicle approaching",
    "VEHICLE_CROSSING_PATH": "Vehicle crossing path",
    "PEDESTRIAN_IN_PATH": "Pedestrian in path",
    "PATH_OBSTRUCTION": "Path obstruction",
    "TERRAIN_DROP_AHEAD": "Step or drop ahead",
    "FIRE_HAZARD": "Fire hazard",
}


@dataclass
class Alert:
    text: str
    priority: float
    timestamp: float
    sources: tuple[str, ...]
    kind: str
    fallback: bool = False
    direction: str = "center"
    tier: str = "caution"
    pan_gains: tuple[float, float] = field(default_factory=lambda: (0.707107, 0.707107))
    suppression_reason: str | None = None


@dataclass(frozen=True)
class DecisionDiagnostic:
    emitted: bool
    reason: str
    tier: str
    priority: float
    direction: str
    pan: dict[str, Any]
    suppressed_count: int


class AlertEngine:
    """Config-driven alert policy with hysteresis, per-tier cooldown, urgent preemption, and directional phrasing."""

    PRIORITY = {
        "person": 0.45,
        "pedestrian": 0.48,
        "car": 0.75,
        "truck": 0.80,
        "bus": 0.75,
        "bicycle": 0.65,
        "motorcycle": 0.70,
        "siren": 0.95,
        "car_horn": 0.88,
        "alarm": 0.90,
        "vehicle": 0.80,
        "fire": 0.95,
        "pothole": 0.72,
        "stairs": 0.70,
        "curb": 0.62,
        "speech": 0.55,
        "stop": 0.70,
        "pointing": 0.40,
        "waving": 0.25,
    }

    def __init__(
        self,
        min_confidence: float | None = None,
        cooldown_seconds: float | None = None,
        stale_seconds: float | None = None,
        persistence: int | None = None,
        *,
        config: dict[str, Any] | None = None,
    ):
        self.config = config if config is not None else load_alerts_config()
        priorities_cfg = self.config.get("priorities", {}) or {}
        hyst_cfg = self.config.get("hysteresis", {}) or {}
        supp_cfg = self.config.get("suppression", {}) or {}
        speech_cfg = self.config.get("speech", {}) or {}

        caution_cfg = priorities_cfg.get("caution", {}) or {}
        self.min_confidence = float(
            min_confidence if min_confidence is not None else caution_cfg.get("min_confidence", 0.50)
        )
        self._explicit_cooldown = cooldown_seconds is not None
        self.cooldown_seconds = float(
            cooldown_seconds if cooldown_seconds is not None else caution_cfg.get("cooldown_seconds", 5.0)
        )
        self.stale_seconds = float(
            stale_seconds if stale_seconds is not None else supp_cfg.get("stale_seconds", 3.0)
        )
        self.persistence = int(
            persistence if persistence is not None else hyst_cfg.get("min_persistence", 1)
        )

        self.urgent_enter = float(hyst_cfg.get("urgent_enter", 0.70))
        self.urgent_exit = float(hyst_cfg.get("urgent_exit", 0.60))
        self.caution_enter = float(hyst_cfg.get("caution_enter", 0.40))
        self.caution_exit = float(hyst_cfg.get("caution_exit", 0.30))
        self.urgent_override_priority = float(supp_cfg.get("urgent_override_priority", 0.68))
        self.urgent_preemption_delta = float(supp_cfg.get("urgent_preemption_delta", 0.20))
        self.spatial_cue_prefix = bool(speech_cfg.get("spatial_cue_prefix", True))
        self.pan_strength = float(speech_cfg.get("stereo_pan_strength", 0.85))

        self.tier_cooldowns = {
            "urgent": float((priorities_cfg.get("immediate_attention", {}) or {}).get("cooldown_seconds", 2.0)),
            "caution": float((priorities_cfg.get("caution", {}) or {}).get("cooldown_seconds", 5.0)),
            "gesture": float((priorities_cfg.get("gesture_feedback", {}) or {}).get("cooldown_seconds", 3.0)),
            "informational": float((priorities_cfg.get("informational", {}) or {}).get("cooldown_seconds", 10.0)),
            "uncertain": float((priorities_cfg.get("uncertain", {}) or {}).get("cooldown_seconds", 15.0)),
        }
        self.silent_labels = {
            str(item).lower().strip()
            for item in (self.config.get("silent_labels") or _DEFAULT_SILENT_LABELS)
        } | _DEFAULT_SILENT_LABELS

        self._last: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._active_tier: str = "none"
        self._last_global_ts: float | None = None
        self._last_global_priority: float = 0.0
        self._last_global_tier: str = "none"
        self.suppressed_count: int = 0
        self.last_diagnostic: DecisionDiagnostic | None = None

    def reset(self) -> None:
        """Reset cooldowns, persistence counts, and tier hysteresis state (e.g. on stream switch)."""
        self._last.clear()
        self._counts.clear()
        self._active_tier = "none"
        self._last_global_ts = None
        self._last_global_priority = 0.0
        self._last_global_tier = "none"

    def _resolve_tier_with_hysteresis(self, priority: float, fusion_alert_type: str | None = None) -> str:
        if self._active_tier == "urgent":
            if priority >= self.urgent_exit or fusion_alert_type == "urgent":
                self._active_tier = "urgent"
                return "urgent"
        elif priority >= self.urgent_enter or (fusion_alert_type == "urgent" and priority >= self.urgent_exit):
            self._active_tier = "urgent"
            return "urgent"

        if self._active_tier == "caution":
            if priority >= self.caution_exit or fusion_alert_type == "caution":
                self._active_tier = "caution"
                return "caution"
        elif priority >= self.caution_enter or (fusion_alert_type == "caution" and priority >= self.caution_exit):
            self._active_tier = "caution"
            return "caution"

        if priority >= 0.20 or fusion_alert_type == "informational":
            self._active_tier = "informational"
            return "informational"

        self._active_tier = "none"
        return "none"

    @staticmethod
    def _extract_spatial_hint(item: dict[str, Any]) -> tuple[str | None, float | None]:
        zone = item.get("horizontal_zone") or item.get("zone") or item.get("direction")
        cx = item.get("center_x")
        if cx is None and isinstance(item.get("bbox_xyxy"), (list, tuple)) and len(item["bbox_xyxy"]) == 4:
            # If caller supplied normalized [0..1] bbox, infer center_x
            x1, _, x2, _ = [float(v) for v in item["bbox_xyxy"]]
            if 0.0 <= x1 <= 1.0 and 0.0 <= x2 <= 1.0:
                cx = 0.5 * (x1 + x2)
        if cx is not None and not math.isfinite(float(cx)):
            cx = None
        return (str(zone).lower().strip() if zone else None), (None if cx is None else float(cx))

    @staticmethod
    def _format_alert_text(
        *,
        label: str,
        source: str,
        tier: str,
        direction: str,
        has_spatial_cue: bool,
        spatial_prefix: bool,
        scenario: str | None = None,
    ) -> str:
        clean_label = str(label).lower().strip()
        if scenario and scenario in _SCENARIO_PHRASES:
            core = _SCENARIO_PHRASES[scenario]
        elif source == "audio":
            desc = _DESCRIPTION_MAP.get(clean_label, clean_label.replace("_", " ").capitalize())
            core = f"{desc} sound detected"
        elif source == "gesture":
            desc = _DESCRIPTION_MAP.get(clean_label, clean_label.replace("_", " ").capitalize())
            core = f"{desc} gesture detected"
        elif source == "fusion":
            desc = _DESCRIPTION_MAP.get(clean_label, clean_label.replace("_", " ").capitalize())
            core = f"{desc} alert" if clean_label not in {"none", "caution", "urgent", "informational"} else "Multimodal hazard detected"
        else:
            desc = _DESCRIPTION_MAP.get(clean_label, clean_label.replace("_", " ").capitalize())
            core = f"{desc} detected"

        if spatial_prefix and has_spatial_cue:
            if direction in ("left", "right"):
                return f"{direction.capitalize()}: {core}"
            if direction == "center" and "ahead" not in core.lower():
                return f"{core} ahead"
        return core

    def decide(
        self,
        observations: list[dict[str, Any]],
        now: float,
        fusion: dict[str, Any] | None = None,
    ) -> Alert | None:
        ts_now = float(now)
        candidates: list[tuple[float, str, str, str | None, float | None, bool]] = []

        for item in observations:
            ts = float(item.get("timestamp", ts_now))
            conf = float(item.get("confidence", 0.0))
            label = str(item.get("class", item.get("label", "unknown"))).lower().strip()
            if not label or label in self.silent_labels:
                continue
            if not math.isfinite(conf) or ts_now - ts > self.stale_seconds or ts > ts_now or conf < self.min_confidence:
                continue
            base_pri = float(item.get("priority", self.PRIORITY.get(label, 0.25)))
            priority = max(0.0, min(1.0, base_pri * conf if "priority" not in item else base_pri))
            if priority >= 0.25:
                zone, cx = self._extract_spatial_hint(item)
                has_spatial = zone is not None or cx is not None
                candidates.append((priority, label, str(item.get("modality", "unknown")), zone, cx, has_spatial))

        fusion_alert_type: str | None = None
        fusion_scenario: str | None = None
        if fusion and fusion.get("trained", False):
            fusion_alert_type = str(fusion.get("alert_type", "none")).lower().strip()
            fusion_scenario = str(fusion.get("scenario", "")).strip() or None
            f_pri = max(0.0, min(1.0, float(fusion.get("priority", 0.0))))
            f_conf = max(0.0, min(1.0, float(fusion.get("confidence", 1.0))))
            fusion_score = f_pri * f_conf
            # Carry strongest spatial hint from observations into fusion candidate if present
            best_obs_zone = candidates[0][3] if candidates else None
            best_obs_cx = candidates[0][4] if candidates else None
            best_obs_has_sp = candidates[0][5] if candidates else False
            if candidates:
                top_obs = max(candidates, key=lambda c: c[0])
                best_obs_zone, best_obs_cx, best_obs_has_sp = top_obs[3], top_obs[4], top_obs[5]

            if fusion_alert_type not in self.silent_labels and (
                fusion_score >= self.caution_exit or fusion_alert_type == "urgent"
            ):
                fusion_label = max(candidates, key=lambda c: c[0])[1] if candidates else fusion_alert_type
                candidates.append((
                    fusion_score,
                    fusion_label,
                    "fusion",
                    best_obs_zone,
                    best_obs_cx,
                    best_obs_has_sp,
                ))

        if not candidates:
            self._active_tier = "none"
            center_pan = compute_stereo_pan(zone="center", pan_strength=self.pan_strength)
            self.last_diagnostic = DecisionDiagnostic(
                emitted=False,
                reason="no_actionable_event",
                tier="none",
                priority=0.0,
                direction="center",
                pan=center_pan,
                suppressed_count=self.suppressed_count,
            )
            return None

        priority, label, source, zone, cx, has_spatial = max(candidates, key=lambda c: c[0])
        tier = self._resolve_tier_with_hysteresis(priority, fusion_alert_type)
        pan_info = compute_stereo_pan(zone=zone, horizontal_pos=cx, pan_strength=self.pan_strength)

        if tier == "none":
            self.suppressed_count += 1
            self.last_diagnostic = DecisionDiagnostic(
                emitted=False,
                reason="below_hysteresis_threshold",
                tier=tier,
                priority=priority,
                direction=pan_info["direction"],
                pan=pan_info,
                suppressed_count=self.suppressed_count,
            )
            return None

        key = f"{source}:{label}"
        self._counts[key] = self._counts.get(key, 0) + 1
        if self._counts[key] < self.persistence:
            self.suppressed_count += 1
            self.last_diagnostic = DecisionDiagnostic(
                emitted=False,
                reason="awaiting_persistence",
                tier=tier,
                priority=priority,
                direction=pan_info["direction"],
                pan=pan_info,
                suppressed_count=self.suppressed_count,
            )
            return None

        eff_cooldown = (
            self.cooldown_seconds
            if self._explicit_cooldown
            else self.tier_cooldowns.get("gesture" if source == "gesture" else tier, self.cooldown_seconds)
        )
        last_same_ts = self._last.get(key, -1e9)
        is_urgent_escalation = (
            (tier == "urgent" or priority >= self.urgent_override_priority)
            and self._last_global_tier != "urgent"
            and (priority - self._last_global_priority) >= self.urgent_preemption_delta
        )

        # Suppress duplicate same-key alert inside its cooldown (urgent escalation only preempts lower-priority different alerts)
        if (ts_now - last_same_ts) < eff_cooldown:
            self.suppressed_count += 1
            self.last_diagnostic = DecisionDiagnostic(
                emitted=False,
                reason="cooldown_active",
                tier=tier,
                priority=priority,
                direction=pan_info["direction"],
                pan=pan_info,
                suppressed_count=self.suppressed_count,
            )
            return None

        if (
            not is_urgent_escalation
            and self._last_global_ts is not None
            and (ts_now - self._last_global_ts) < min(eff_cooldown, 1.0)
            and priority <= self._last_global_priority
        ):
            self.suppressed_count += 1
            self.last_diagnostic = DecisionDiagnostic(
                emitted=False,
                reason="lower_priority_global_cooldown",
                tier=tier,
                priority=priority,
                direction=pan_info["direction"],
                pan=pan_info,
                suppressed_count=self.suppressed_count,
            )
            return None

        self._last[key] = ts_now
        self._last_global_ts = ts_now
        self._last_global_priority = priority
        self._last_global_tier = tier

        text = self._format_alert_text(
            label=label,
            source=source,
            tier=tier,
            direction=pan_info["direction"],
            has_spatial_cue=has_spatial,
            spatial_prefix=self.spatial_cue_prefix,
            scenario=fusion_scenario if source == "fusion" else None,
        )
        kind = "urgent" if tier == "urgent" or priority >= 0.70 else ("caution" if tier == "caution" else "informational")
        alert = Alert(
            text=text,
            priority=priority,
            timestamp=ts_now,
            sources=(source,),
            kind=kind,
            fallback=(source != "fusion"),
            direction=pan_info["direction"],
            tier=tier,
            pan_gains=(pan_info["left_gain"], pan_info["right_gain"]),
        )
        self.last_diagnostic = DecisionDiagnostic(
            emitted=True,
            reason="urgent_preemption" if is_urgent_escalation else "emitted",
            tier=tier,
            priority=priority,
            direction=pan_info["direction"],
            pan=pan_info,
            suppressed_count=self.suppressed_count,
        )
        return alert
