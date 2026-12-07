from __future__ import annotations

import heapq
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..runtime.config_loader import load_alerts_config


def compute_stereo_pan(
    zone: str | None = None,
    horizontal_pos: float | None = None,
    *,
    pan_strength: float = 0.85,
) -> dict[str, Any]:
    """Compute grounded L/R stereo panning gains (not 3D HRTF or head-tracked binaural).

    Guarantees strictly equal left and right gains (left_gain == right_gain) for center events.
    """
    strength = float(max(0.0, min(1.0, pan_strength)))
    direction = "center"
    raw_offset = 0.0

    if horizontal_pos is not None and math.isfinite(float(horizontal_pos)):
        norm_pos = max(0.0, min(1.0, float(horizontal_pos)))
        raw_offset = (norm_pos - 0.5) * 2.0  # [-1.0 (left), +1.0 (right)]
        if abs(raw_offset) < 0.08:
            raw_offset = 0.0
            direction = "center"
        elif raw_offset < 0.0:
            direction = "left"
        else:
            direction = "right"
    elif zone is not None:
        z = str(zone).lower().strip()
        if z == "left":
            raw_offset = -1.0
            direction = "left"
        elif z == "right":
            raw_offset = 1.0
            direction = "right"
        else:
            raw_offset = 0.0
            direction = "center"

    pan = raw_offset * strength
    if pan == 0.0:
        equal_gain = round(math.sqrt(0.5), 6)
        left_gain = equal_gain
        right_gain = equal_gain
    else:
        angle = (pan + 1.0) * math.pi / 4.0
        left_gain = round(float(math.cos(angle)), 6)
        right_gain = round(float(math.sin(angle)), 6)

    return {
        "direction": direction,
        "pan": round(float(pan), 4),
        "left_gain": left_gain,
        "right_gain": right_gain,
        "balanced_center": left_gain == right_gain,
        "rendering_mode": "stereo_panning_only",
        "note": "Left/right stereo panning only; not 3D HRTF or head-tracked binaural rendering.",
    }


def render_stereo_cue_wav(
    direction: str | None = "center",
    output_path: str | Path | None = None,
    *,
    horizontal_pos: float | None = None,
    pan_strength: float = 0.85,
    duration_sec: float = 0.30,
    sample_rate: int = 22050,
    freq_hz: float = 660.0,
) -> dict[str, Any]:
    """Render a short 16-bit PCM stereo directional earcon WAV using pure NumPy + stdlib wave.

    Guarantees ``abs(rms_left - rms_right) == 0.0`` when resolved direction is ``"center"``,
    ``rms_left > rms_right`` for ``"left"``, and ``rms_right > rms_left`` for ``"right"``.
    Uses left/right stereo panning only (not 3D HRTF or head-tracked binaural rendering).
    """
    if duration_sec <= 0 or sample_rate < 8000:
        raise ValueError("duration_sec must be > 0 and sample_rate >= 8000")

    pan_info = compute_stereo_pan(
        zone=direction,
        horizontal_pos=horizontal_pos,
        pan_strength=pan_strength,
    )
    n_samples = max(64, int(round(float(duration_sec) * int(sample_rate))))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    fade = min(n_samples // 6, max(16, int(0.015 * sample_rate)))
    env = np.ones(n_samples, dtype=np.float64)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / float(fade)))
    env[:fade] = ramp
    env[-fade:] = ramp[::-1]

    mono = 0.45 * env * (
        0.75 * np.sin(2.0 * np.pi * float(freq_hz) * t)
        + 0.25 * np.sin(2.0 * np.pi * (float(freq_hz) * 1.5) * t)
    )
    left_f = mono * float(pan_info["left_gain"])
    right_f = mono * float(pan_info["right_gain"])

    left_i16 = np.clip(np.round(left_f * 32767.0), -32768, 32767).astype(np.int16)
    right_i16 = np.clip(np.round(right_f * 32767.0), -32768, 32767).astype(np.int16)

    rms_left = float(np.sqrt(np.mean((left_i16.astype(np.float64) / 32768.0) ** 2)))
    rms_right = float(np.sqrt(np.mean((right_i16.astype(np.float64) / 32768.0) ** 2)))
    abs_rms_diff = abs(rms_left - rms_right)

    written_path: str | None = None
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        interleaved = np.empty(n_samples * 2, dtype=np.int16)
        interleaved[0::2] = left_i16
        interleaved[1::2] = right_i16
        with wave.open(str(target), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(interleaved.tobytes())
        written_path = str(target)

    return {
        "direction": pan_info["direction"],
        "pan": pan_info["pan"],
        "left_gain": pan_info["left_gain"],
        "right_gain": pan_info["right_gain"],
        "balanced_center": pan_info["balanced_center"],
        "rendering_mode": "stereo_panning_only",
        "note": pan_info["note"],
        "sample_rate": int(sample_rate),
        "channels": 2,
        "num_frames": int(n_samples),
        "rms_left": round(rms_left, 6),
        "rms_right": round(rms_right, 6),
        "abs_rms_diff": round(abs_rms_diff, 8),
        "output_path": written_path,
    }


def _play_stereo_cue_nonblocking(wav_path: Path) -> bool:
    """Best-effort async stereo cue WAV playback on Windows without blocking speech worker."""
    try:
        import winsound

        winsound.PlaySound(
            str(wav_path),
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
        )
        return True
    except Exception:
        return False


class _Pyttsx3Backend:
    name = "pyttsx3"

    def __init__(self, rate: int, voice: str | None, volume: float = 1.0):
        import pyttsx3

        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)
        self.engine.setProperty("volume", max(0.0, min(1.0, float(volume))))
        if voice:
            self.engine.setProperty("voice", voice)

    def speak(self, text: str) -> None:
        self.engine.say(text)
        self.engine.runAndWait()

    def close(self) -> None:
        self.engine.stop()


class _SystemSpeechBackend:
    """Windows .NET System.Speech fallback for machines where pyttsx3/SAPI5 fails."""

    name = "powershell-system.speech"

    def __init__(self, voice: str | None):
        self.executable = shutil.which("powershell.exe") or shutil.which("powershell")
        if not self.executable:
            raise RuntimeError("Windows PowerShell is unavailable")
        probe = (
            "Add-Type -AssemblyName System.Speech; "
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$v=@($s.GetInstalledVoices() | Where-Object {$_.Enabled} | ForEach-Object {$_.VoiceInfo.Name}); "
            "$s.Dispose(); if($v.Count -lt 1){exit 4}; 'AINAK_READY'"
        )
        result = subprocess.run(
            [self.executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", probe],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode != 0 or "AINAK_READY" not in result.stdout:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"System.Speech initialization failed: {detail or result.returncode}")
        self.voice = voice

    def speak(self, text: str) -> None:
        # Pass alert content through environment variables; never interpolate it as PowerShell code.
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "if($env:AINAK_SPEECH_VOICE){$s.SelectVoice($env:AINAK_SPEECH_VOICE)}; "
            "$s.Speak($env:AINAK_SPEECH_TEXT); $s.Dispose(); exit 0"
        )
        env = os.environ.copy()
        env["AINAK_SPEECH_TEXT"] = text
        env["AINAK_SPEECH_VOICE"] = self.voice or ""
        result = subprocess.run(
            [self.executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"System.Speech playback failed: {detail or result.returncode}")

    def close(self) -> None:
        return None


class LocalSpeech:
    """Nonblocking, prioritized local speech queue with duplicate suppression, stale expiry, and urgent preemption."""

    def __init__(
        self,
        rate: int | None = None,
        voice: str | None = None,
        *,
        queue_capacity: int | None = None,
        duplicate_suppression_seconds: float | None = None,
        max_age_seconds: float | None = None,
        urgent_preempt_priority: int | None = None,
        config: dict[str, Any] | None = None,
        _backend_factories: list[Callable[[], Any]] | None = None,
    ):
        cfg = config if config is not None else load_alerts_config()
        speech_cfg = cfg.get("speech", {}) or {}
        supp_cfg = cfg.get("suppression", {}) or {}

        resolved_rate = int(rate if rate is not None else speech_cfg.get("rate_wpm", 180))
        resolved_capacity = int(queue_capacity if queue_capacity is not None else supp_cfg.get("max_queue_depth", 5))
        resolved_dup = float(
            duplicate_suppression_seconds
            if duplicate_suppression_seconds is not None
            else speech_cfg.get("duplicate_suppression_seconds", 2.0)
        )
        resolved_max_age = float(max_age_seconds if max_age_seconds is not None else speech_cfg.get("max_age_seconds", 4.0))
        resolved_preempt = int(
            urgent_preempt_priority
            if urgent_preempt_priority is not None
            else speech_cfg.get("urgent_preempt_priority", 75)
        )
        volume = float(speech_cfg.get("volume", 1.0))

        if resolved_capacity < 1 or resolved_dup < 0 or resolved_max_age < 0:
            raise ValueError("queue_capacity must be positive and timing thresholds nonnegative")

        self.config = cfg
        self.rate, self.voice = resolved_rate, voice
        self.queue_capacity = resolved_capacity
        self.duplicate_suppression_seconds = resolved_dup
        self.max_age_seconds = resolved_max_age
        self.urgent_preempt_priority = resolved_preempt
        self.pan_strength = float(speech_cfg.get("stereo_pan_strength", 0.85))
        self.spatial_cue_prefix = bool(speech_cfg.get("spatial_cue_prefix", True))
        self.stereo_cue_playback = bool(speech_cfg.get("stereo_cue_playback", False))
        self._cue_temp_path = Path(tempfile.gettempdir()) / "ainak_stereo_cue.wav"

        self._backend_factories = _backend_factories or [
            lambda: _Pyttsx3Backend(resolved_rate, voice, volume=volume),
            lambda: _SystemSpeechBackend(voice),
        ]
        self._condition = threading.Condition()
        # Heap entries: (-priority, sequence, enqueued_monotonic, text, pan_info)
        self._queue: list[tuple[int, int, float, str, dict[str, Any] | None]] = []
        self._sequence = 0
        self._recent_text: dict[str, float] = {}
        self._closing = False
        self.backend_name: str | None = None
        self.backend_error: str | None = None
        self.backend_warnings: list[str] = []
        self.backend_ready = False
        self.spoken_count = 0
        self.deduplicated_count = 0
        self.dropped_count = 0
        self.dropped_stale_count = 0
        self.preempted_count = 0
        self.last_pan: dict[str, Any] | None = None
        self._worker = threading.Thread(target=self._run, name="ainak-speech", daemon=True)
        self._worker.start()

    def say(
        self,
        text: str,
        priority: int = 0,
        *,
        pan: dict[str, Any] | None = None,
        zone: str | None = None,
        horizontal_pos: float | None = None,
    ) -> bool:
        if not isinstance(text, str) or not text.strip():
            return False
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError("speech priority must be an integer; higher values are more urgent")

        pan_info = pan
        if pan_info is None and (zone is not None or horizontal_pos is not None):
            pan_info = compute_stereo_pan(zone=zone, horizontal_pos=horizontal_pos, pan_strength=self.pan_strength)

        normalized = " ".join(text.casefold().split())
        now = time.monotonic()
        with self._condition:
            if self._closing or self.backend_error is not None:
                return False
            last = self._recent_text.get(normalized)
            if (
                last is not None
                and now - last < self.duplicate_suppression_seconds
                and priority < self.urgent_preempt_priority
            ):
                self.deduplicated_count += 1
                return False
            self._recent_text[normalized] = now
            self._recent_text = {
                key: stamp
                for key, stamp in self._recent_text.items()
                if now - stamp < max(self.duplicate_suppression_seconds * 4, 30.0)
            }

            # Urgent alerts flush queued non-urgent stale chatter immediately
            if priority >= self.urgent_preempt_priority and self._queue:
                kept = [entry for entry in self._queue if -entry[0] >= self.urgent_preempt_priority]
                removed = len(self._queue) - len(kept)
                if removed > 0:
                    self._queue = kept
                    heapq.heapify(self._queue)
                    self.dropped_count += removed
                    self.preempted_count += removed

            self._sequence += 1
            item = (-priority, self._sequence, now, text.strip(), pan_info)
            if len(self._queue) >= self.queue_capacity:
                lowest_index = max(range(len(self._queue)), key=lambda index: self._queue[index][0])
                queued_lowest_priority = -self._queue[lowest_index][0]
                if priority <= queued_lowest_priority:
                    self.dropped_count += 1
                    return False
                self._queue.pop(lowest_index)
                heapq.heapify(self._queue)
                self.dropped_count += 1
            heapq.heappush(self._queue, item)
            if pan_info is not None:
                self.last_pan = pan_info
            self._condition.notify()
            return True

    def _run(self) -> None:
        backend = None
        for factory in self._backend_factories:
            try:
                backend = factory()
                self.backend_name = getattr(backend, "name", type(backend).__name__)
                self.backend_ready = True
                break
            except Exception as exc:
                self.backend_warnings.append(f"{getattr(factory, '__name__', 'backend')}: {type(exc).__name__}: {exc}")
        if backend is None:
            self.backend_error = "; ".join(self.backend_warnings) or "no local speech backend is configured"
            with self._condition:
                self.dropped_count += len(self._queue)
                self._queue.clear()
                self._condition.notify_all()
            return
        try:
            while True:
                with self._condition:
                    while not self._queue and not self._closing:
                        self._condition.wait()
                    if not self._queue and self._closing:
                        break
                    neg_prio, _, enqueued_at, text, pan_info = heapq.heappop(self._queue)
                item_priority = -neg_prio
                if (
                    item_priority < self.urgent_preempt_priority
                    and self.max_age_seconds > 0
                    and (time.monotonic() - enqueued_at) > self.max_age_seconds
                ):
                    with self._condition:
                        self.dropped_stale_count += 1
                        self.dropped_count += 1
                    continue
                if pan_info is not None:
                    self.last_pan = pan_info
                    if self.stereo_cue_playback:
                        try:
                            render_stereo_cue_wav(
                                direction=pan_info.get("direction", "center"),
                                output_path=self._cue_temp_path,
                                pan_strength=self.pan_strength,
                            )
                            _play_stereo_cue_nonblocking(self._cue_temp_path)
                        except Exception:
                            pass
                try:
                    backend.speak(text)
                    self.spoken_count += 1
                except Exception as exc:
                    self.backend_error = f"{type(exc).__name__}: {exc}"
                    with self._condition:
                        self.dropped_count += len(self._queue)
                        self._queue.clear()
                        self._closing = True
                        self._condition.notify_all()
                    break
        finally:
            try:
                backend.close()
            except Exception as exc:
                self.backend_warnings.append(f"backend cleanup: {type(exc).__name__}: {exc}")

    def close(self, timeout: float = 35.) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._worker.join(timeout=max(0., timeout))
        if self._worker.is_alive():
            self.backend_error = self.backend_error or "speech worker did not finish before shutdown timeout"

    def diagnostics(self) -> dict:
        return {
            "backend": self.backend_name,
            "backend_ready": self.backend_ready,
            "spoken_count": self.spoken_count,
            "deduplicated_count": self.deduplicated_count,
            "dropped_count": self.dropped_count,
            "dropped_stale_count": self.dropped_stale_count,
            "preempted_count": self.preempted_count,
            "last_pan": self.last_pan,
            "stereo_cue_playback": self.stereo_cue_playback,
            "backend_error": self.backend_error,
            "backend_warnings": list(self.backend_warnings),
            "worker_stopped": not self._worker.is_alive(),
        }
