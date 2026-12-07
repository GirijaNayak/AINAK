# AI AINAK — Pre-Demo Readiness & Verification Report

- **Generated (UTC):** `2026-12-07T18:07:30.925699+00:00`
- **Overall Status:** **PASS** (`6/6` checks passed in `24.09s`)
- **V1 Checkpoint Status:** Loadable (`configs/version_config.yaml` defaults to `v1` for backward compatibility)
- **V2 Demo Mode (`--version v2` / `AINAK_VERSION=v2`):** Routed end-to-end (`V2MultimodalTransformer`, `608,142` params, `5/5` trace stages)

## Verification Breakdown

| Check | Result | Time (s) | Key Evidence |
|---|---|---:|---|
| 1. V1 & V2 Checkpoints Loadable | PASS | 6.318 | V1 + V2 weights verified (`608,142` V2 fusion params) |
| 2. Spoken-Word Speech Cue Rescue | PASS | 0.769 | `effective_class=speech`, `conf=0.531`, `cue=Speech` (offline SAPI5 TTS) |
| 3. ESC-50 Hazards & Noise Rejection | PASS | 0.581 | `car_horn` (0.9991) & `siren` (0.9664) alert; quiet hum & fan noise silent |
| 4. Stereo L/C/R Cue WAV Polarity | PASS | 0.006 | Center `|RMS_L - RMS_R| = 0.0`, L (`0.241872` > `0.028627`), R (`0.241872` > `0.028627`) |
| 5. V2 Demo Mode End-to-End Trace | PASS | 14.706 | Scenario `VEHICLE_APPROACHING`, `5/5` trace stages |
| 6. `.gitignore` Push Safety | PASS | 1.71 | `[sync_gitignore] scanned=4388 unignored_flagged=0 gitignore_updated=False untracked_now=0 tracked_risks_remaining=0` |

## Honest Technical Scope & Viva Disclosures

- Speech verification defaults to offline Windows SAPI5 TTS audio; use scripts/verify_speech_audio.py --wav <clip.wav> for live human voice.
- Directional audio cues use stereo left/right panning only (not 3D HRTF or head-tracked binaural rendering).
- Depth/looming/hazard outputs are relative monocular proxies and heuristic scores, not metric distance (meters), speed (km/h), or collision probability.
- V2 Transformer metrics (100.00% scenario accuracy, 78.12% alert accuracy, 0.8053 Macro-F1, 0.0932 MAE) come from the 360-example dataset (180/116/64 split).
- Wearable glasses hardware integration and haptic actuators are future work.
