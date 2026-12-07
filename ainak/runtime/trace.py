"""Unified end-to-end trace builder for AI AINAK replay and dashboard diagnostics."""
from __future__ import annotations

from typing import Any

from ..audio_output.speech import compute_stereo_pan
from ..decision.alert_engine import Alert, DecisionDiagnostic


def build_step_trace(
    *,
    timestamp: float,
    vision_event: dict[str, Any] | None = None,
    audio_event: dict[str, Any] | None = None,
    gesture_event: dict[str, Any] | None = None,
    modality_mask: dict[str, bool] | None = None,
    modality_ages_sec: dict[str, float | None] | None = None,
    fusion_output: dict[str, Any] | None = None,
    transformer_used: bool = False,
    alert: Alert | None = None,
    decision_diag: DecisionDiagnostic | None = None,
    pan_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured 5-stage trace capturing perception, alignment/fusion, decision, and audio pan."""
    v_pred = (vision_event or {}).get("prediction", {}) or {}
    v_dets = list(v_pred.get("detections", []) or [])
    top_det = v_dets[0] if v_dets else {}
    vision_summary = {
        "active": bool((modality_mask or {}).get("vision", vision_event is not None)),
        "detection_count": len(v_dets),
        "track_ids": [d.get("track_id") for d in v_dets if d.get("track_id") is not None],
        "top_class": top_det.get("class"),
        "relative_proximity": top_det.get("relative_depth") if top_det.get("relative_depth") is not None else v_pred.get("relative_proximity"),
        "spatial_zone": top_det.get("horizontal_zone") or v_pred.get("spatial_zone"),
        "hazard_band": top_det.get("hazard_level") or v_pred.get("hazard_band"),
        "feature_shape": [int((vision_event or {}).get("feature_dimensions", 0))] if vision_event else None,
    }

    a_pred = (audio_event or {}).get("prediction", {}) or {}
    a_top = list(a_pred.get("top_classes", []) or [])
    audio_summary = {
        "active": bool((modality_mask or {}).get("audio", audio_event is not None)),
        "top_label": a_pred.get("top_class") or (a_top[0].get("class") if a_top else None),
        "cue_rescue_triggered": bool(a_pred.get("cue_rescue_triggered", False)),
        "is_silent": bool(a_pred.get("is_silent", False)),
        "stationary_noise_suppressed": bool(a_pred.get("stationary_noise_suppressed", False)),
        "feature_shape": [int((audio_event or {}).get("feature_dimensions", 0))] if audio_event else None,
    }

    g_pred = (gesture_event or {}).get("prediction", {}) or {}
    g_top = list(g_pred.get("top_classes", []) or [])
    gesture_summary = {
        "active": bool((modality_mask or {}).get("gesture", gesture_event is not None)),
        "top_label": g_pred.get("top_class") or (g_top[0].get("class") if g_top else None),
        "threshold_accepted": bool(g_pred.get("threshold_accepted", False)),
        "gated": bool(g_pred.get("gated", False)),
        "gate_reasons": list(g_pred.get("gate_reasons", []) or []),
        "feature_shape": [int((gesture_event or {}).get("feature_dimensions", 0))] if gesture_event else None,
    }

    f_out = fusion_output or {}
    alignment_and_fusion = {
        "timestamp_seconds": float(timestamp),
        "modality_mask": dict(modality_mask or {"vision": False, "audio": False, "gesture": False}),
        "modality_ages_seconds": dict(modality_ages_sec or {}),
        "transformer_used": bool(transformer_used),
        "scenario": f_out.get("scenario"),
        "priority": f_out.get("priority"),
        "alert_tier": f_out.get("alert_type"),
        "modality_contributions": f_out.get("modality_contributions"),
    }

    resolved_pan = pan_info
    if resolved_pan is None:
        if decision_diag is not None:
            resolved_pan = decision_diag.pan
        elif alert is not None:
            resolved_pan = compute_stereo_pan(zone=alert.direction)
        else:
            resolved_pan = compute_stereo_pan(zone="center")

    decision_and_output = {
        "emitted": alert is not None,
        "reason": decision_diag.reason if decision_diag is not None else ("emitted" if alert is not None else "no_actionable_event"),
        "spoken_text": alert.text if alert is not None else None,
        "tier": alert.tier if alert is not None else (decision_diag.tier if decision_diag is not None else "none"),
        "direction": alert.direction if alert is not None else resolved_pan["direction"],
        "pan_gains": {
            "left_gain": resolved_pan["left_gain"],
            "right_gain": resolved_pan["right_gain"],
            "rendering_mode": resolved_pan["rendering_mode"],
        },
    }

    return {
        "vision_summary": vision_summary,
        "audio_summary": audio_summary,
        "gesture_summary": gesture_summary,
        "alignment_and_fusion": alignment_and_fusion,
        "decision_and_output": decision_and_output,
    }
