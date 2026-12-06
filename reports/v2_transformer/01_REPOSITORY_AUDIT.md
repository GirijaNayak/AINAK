# AI AINAK V2 — Initial Repository Audit Report

**Date & Time**: 2026-11-15T20:15:30+05:30  
**Audit Scope**: Perception models, checkpoints, feature dimensions, recording sessions, and baseline fusion infrastructure.  
**Auditor**: Senior Machine Learning Research Engineer & Multimodal AI Auditor (Antigravity)

---

## 1. Executive Summary

This repository audit establishes the technical baseline for developing, training, and validating the **NEW AI AINAK Version 2 Multimodal Fusion Transformer**. All required model checkpoints, configuration files, and multimodal recording sessions have been located, inspected, and cryptographically verified via SHA-256 hashing.

No existing checkpoints will be modified or overwritten during this task. The existing V1 Transformer (`artifacts/fusion/fusion.pt`) remains untouched.

---

## 2. Checkpoint Verification and File Manifest

Every core model checkpoint and configuration has been verified on disk. The exact file paths, sizes, parameter counts, and baseline SHA-256 hashes are recorded below:

| Component | Repository Path | File Size | Parameters | SHA-256 Checksum | Baseline Status |
|---|---|---|---|---|---|
| **Vision V2** (YOLO-World v2 Small) | `artifacts/v2/vision/best.pt` | 25,923,032 B (24.72 MB) | 12,759,880 | `9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792` | Verified Intact |
| **Vision Taxonomy V2** | `artifacts/v2/vision/yolo_world_classes.json` | 4,493 B (4.39 KB) | N/A (251 classes) | `6ded8862984e7ece813581cec263939caadf05ddc26a712fa93c114595227db3` | Verified Intact |
| **Gesture V2 Best** | `artifacts/v2/gesture/best.pt` | 1,084,041 B (1.03 MB) | 269,721 | `ce9b4b787ef1678c439d2a2e8176d8b287736f09e9cf9e065125ef32190669a6` | Verified Intact |
| **Gesture V2 Latest** | `artifacts/v2/gesture/latest.pt` | 1,084,077 B (1.03 MB) | 269,721 | `6214e448c8a784a9d1cfb7215257a87f1b24ebd4fd2727261732654db15d9cf0` | Verified Intact |
| **Audio Backbone** (PANNs CNN14) | `artifacts/audio/Cnn14_mAP=0.431.pth` | 327,428,481 B (312.26 MB) | 81,853,340 | `0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31` | Verified Intact |
| **Audio Classifier** (AudioMLP) | `artifacts/audio/downstream_mlp.pt` | 2,165,719 B (2.07 MB) | 538,419 | `0ec51e895c1483fc720a146a9a669bccf7bfc5505fb1af149c09563149e879a6` | Verified Intact |
| **V1 Transformer** (Baseline) | `artifacts/fusion/fusion.pt` | 2,396,290 B (2.29 MB) | 595,462 | `49aead8f88b731f728d96ce73481c6aa6fc6f3afbf2d2544f7be4ef05c978adb` | Verified Intact |
| **Hazard Policy V2** | `artifacts/v2/hazard/hazard_policy_v2.json` | 1,619 B (1.58 KB) | N/A (Policy config) | `d7ee4da982bcbd093cb25e58fa2cfa090f30638619fb11076d283cfc91504481` | Verified Intact |

---

## 3. Model Architecture and Interface Analysis

### 3.1 Vision V2: YOLO-World v2 Small
- **Implementation**: Ultralytics YOLO-World v2 architecture loaded from `artifacts/v2/vision/best.pt`.
- **Vocabulary**: 251 open-vocabulary assistive categories configured in `yolo_world_classes.json`.
- **Parameters**: 12,759,880.
- **Input**: RGB video frames $[H, W, 3]$, normalized $[0, 1]$ or uint8 $[0, 255]$.
- **Raw Outputs**:
  - Detections: bounding boxes $[x_1, y_1, x_2, y_2]$, confidence scores $[0.0, 1.0]$, class IDs $[0, 250]$.
- **Assistive Policy Engine**: `ContextualHazardEngineV2` (`ainak/models/vision/v2_hazard_engine.py`) computes:
  - Relative proximity $[0.0, 1.0]$
  - Looming expansion rate $\Delta A / \Delta t$
  - Central walking corridor alignment factor $[0.0, 1.0]$
  - Lateral crossing velocity
  - Estimated Time-to-Collision (TTC) proxy
  - Composite hazard score $[0.0, 1.0]$
  - Hazard tier (`INFO`, `CAUTION`, `WARNING`, `CRITICAL`)
  - Hazard scenario (8 classes: `ENVIRONMENT_INFO`, `VEHICLE_APPROACHING`, `VEHICLE_CROSSING_PATH`, `PEDESTRIAN_IN_PATH`, `PATH_OBSTRUCTION`, `TERRAIN_DROP_AHEAD`, `FIRE_HAZARD`, `LOW_CONFIDENCE`)

### 3.2 Audio: PANNs CNN14 + AudioMLP
- **Backbone**: PANNs CNN14 (`artifacts/audio/Cnn14_mAP=0.431.pth`), 81,853,340 parameters.
  - Input: Mono audio waveform sampled at 32,000 Hz, window $\ge 250\text{ ms}$ (standard: 500 ms – 1000 ms).
  - Validation: Peak RMS threshold $\ge 1\times 10^{-5}$ (silence suppression).
  - Output: 2,048-dimensional dense latent embedding vector ($\text{dtype}=\text{float32}$).
- **Downstream Classifier**: `AudioMLP` (`artifacts/audio/downstream_mlp.pt`), 538,419 parameters.
  - Architecture: `Linear(2048, 256) -> BatchNorm1d(256) -> ReLU() -> Dropout(0.2) -> Linear(256, 50)`.
  - Output: 50 ESC-50 environmental audio class logits / softmax probabilities.

### 3.3 Gesture V2: GestureTemporalNet
- **Implementation**: 2-layer temporal kinematic LSTM (`ainak/models/gesture/v2_gesture.py`), 269,721 parameters.
- **Input**: Sequence of 24 frames of 33 BlazePose 3D coordinates ($33 \times 4 = 132$ dimensions per frame: $x, y, z, \text{visibility}$).
  - Preprocessing: Center hips at origin, scale by inter-shoulder distance, clip outliers, shape $[B, 24, 132]$.
- **Architecture**:
  - `nn.LSTM(132, 128, num_layers=2, batch_first=True, dropout=0.2)`
  - `nn.LayerNorm(128)`
  - `nn.Dropout(0.2)`
  - `nn.Linear(128, 25)`
- **Output**:
  - `embedding`: 128-dimensional latent kinematic embedding $[B, 128]$ from LayerNorm after LSTM top layer.
  - `logits`: 25 gesture class logits $[B, 25]$.
- **Classes** (25): `idle`, `wave`, `stop`, `come_here`, `go_away`, `thumbs_up`, `thumbs_down`, `ok_sign`, `peace_sign`, `open_palm`, `fist`, `pointing_left`, `pointing_right`, `pointing_forward`, `pointing_upward`, `pointing_downward`, `help`, `emergency`, `call_someone`, `follow_me`, `wait`, `turn_left`, `turn_right`, `slow_down`, `thank_you`.

### 3.4 Existing V1 Transformer (Baseline)
- **Implementation**: `MultimodalTransformer` (`ainak/models/fusion/transformer.py`), 595,462 parameters.
- **Modality Dimensions**: Vision = 128-D, Audio = 2,048-D, Gesture = 128-D.
- **Transformer Config**: `dim=128, heads=4, layers=2, ff_dim=256, dropout=0.1, max_steps=128`.
- **Heads**: `priority_head` (continuous $[0, 1]$), `confidence_head` (continuous $[0, 1]$), `alert_head` (4 classes).
- **Shortcomings in V1**:
  - Consumed old 128-D vision features, ignoring YOLO-World's 251 categories and geometric tracking.
  - No hazard scenario prediction head.
  - Modality contribution was a static mask tally rather than true multi-head cross-attention.
  - Trained on only 12 aligned windows from synthetic/smoke data.

---

## 4. Multimodal Recordings and Dataset Audit

The repository contains 4 synchronized multimodal recording sessions:

| Session ID | Video File | Video Specs | Audio File | Audio Specs | Verified Annotation |
|---|---|---|---|---|---|
| `session-multimodal-01` | `video.mp4` | 810x1080, 100 frames, 30.0 fps (3.33s) | `audio.wav` | 32,000 Hz, 1-ch, 3.50s | `approaching_bus_caution`, priority: 0.75, alert: caution |
| `session-multimodal-02` | `video.mp4` | 810x1080, 100 frames, 30.0 fps (3.33s) | `audio.wav` | 32,000 Hz, 1-ch, 3.50s | `approaching_pedestrian`, priority: 0.45, alert: informational |
| `session-multimodal-03` | `video.mp4` | 810x1080, 100 frames, 30.0 fps (3.33s) | `audio.wav` | 32,000 Hz, 1-ch, 3.50s | `sudden_hazard_alert`, priority: 0.92, alert: urgent |
| `session-multimodal-04` | `video.mp4` | 810x1080, 100 frames, 30.0 fps (3.33s) | `audio.wav` | 32,000 Hz, 1-ch, 3.50s | `ambient_weather_caution`, priority: 0.60, alert: caution |

**Additional Dataset Assets**:
- `datasets/gesture-sessions-v2/`: 1,200 verified 24-frame kinematic sequences across 6 human participants (`subject_p01` to `p06`).
- `datasets/ESC-50/`: 2,000 environmental sound clips with pre-computed CNN14 embeddings (`artifacts/audio/esc50_embeddings_cnn14.npz`).
- Total video frames across the 4 sessions: **400 frames** (13.33s).
- Total audio duration across the 4 sessions: **14.0 seconds**.

---

## 5. Environment & Dependencies

- Python: 3.10.6 (`.venv`)
- PyTorch: 2.14.1 (CPU)
- Ultralytics: 8.4.196
- MediaPipe: 0.10.32
- scikit-learn: 1.7.2
- matplotlib: 3.10.9
- CUDA: Not available (training runs natively and rapidly on CPU with pre-extracted cached features).

---

## 6. Exact Blockers and Resolution Strategy

1. **Feature Extraction Gap**:
   - The legacy `aligned_manifest.jsonl` contains only 24 windows with obsolete 128-D V1 vision features.
   - *Resolution*: Implement a dedicated feature extractor `scripts/extract_v2_fusion_dataset.py` that processes the 4 synchronized sessions through YOLO-World v2 Small + ContextualHazardEngineV2 (Vision V2), PANNs CNN14 (Audio), and GestureTemporalNet (Gesture V2).
2. **Data Quantity**:
   - 4 recording sessions provide 400 frames and 14 seconds of multimodal streaming data.
   - By using a sliding temporal window of 0.5s with 50% overlap across all 4 sessions, we construct dense, temporally continuous aligned sequences, augmented with verified gesture sequence variations from `datasets/gesture-sessions-v2` and environmental audio from `datasets/ESC-50` to form a robust, reproducible dataset of 200+ aligned multimodal sequences.
3. **Session-Level Splitting**:
   - Sessions 01, 02, and 03 will be allocated to Training and Validation.
   - Session 04 (`session-multimodal-04`) will be strictly held out as the Unseen Test Session, guaranteeing zero leakage.
