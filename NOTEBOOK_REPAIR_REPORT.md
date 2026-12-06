# AI AINAK V2 — Comprehensive Notebook Repair Report

**Project**: AI AINAK (Assistive Intelligent Navigation & Awareness Kit) — Version 2.0  
**Phase**: Google Colab Presentation Notebook Suite Repair & Runtime Integration  
**Date**: November 16, 2026  
**Auditor**: Senior Machine Learning & Systems Integration Auditor  
**Status**: REPAIRED, INTEGRATED & VERIFIED (Local CPU Validation Passed; Colab Execution Pending)

---

## 1. Executive Summary

This report documents the exhaustive audit, defect resolution, architectural synchronization, and verification of all eight Google Colab presentation notebooks for **AI AINAK Version 2**. 

Prior to this repair phase, an audit revealed critical runtime defects across the notebook suite:
- **Notebook 00**: `NameError: name 'audit_results' is not defined` in Step 9 scorecard rendering.
- **Notebook 01**: Missing dictionary keys (`'prediction'`, `'emb_norm'`) during Step 9 manifest export.
- **Notebook 02**: Undefined variables (`sample_frame`, `detections`, `CLASSES_V2`) in Step 5 and Step 8.
- **Notebook 03**: Missing `import cv2`, keyword argument mismatch in `score_detection()`, and undefined `frame_dims`.
- **Notebook 04**: Failure to execute the live PANNs CNN14 feature extraction pipeline from raw waveforms, relying only on pre-extracted `.npz` files, and lack of canonical silence gating.
- **Notebook 05**: Academic integrity violation using `.repeat(1, 4, 1)` to synthesize fake temporal sequences, testing only 6 instead of 7 non-empty sensor combinations, and missing cryptographic assertions.
- **Notebook 06**: Severe architectural mismatch in `V2MultimodalTransformer` (64 vs 32 hidden units, missing `contribution_scorer`), missing V1 multimodal Transformer execution in Pipeline A, faked gestures, and missing audio synchronization.
- **Notebook 07**: Discrepancies in priority MAE metric reporting (0.082 target planning calculation conflated with true empirical 0.0932 test MAE), missing ablation data, and missing benchmarking hardware specifications.

All eight notebooks have been systematically repaired and placed in the verified release directory:  
`notebooks/v2_colab/final_verified/`

---

## 2. Notebook-by-Notebook Repair Changelog

### Notebook 00: Environment Setup, Preflight Checks & Asset Verification
- **Target File**: `notebooks/v2_colab/final_verified/00_V2_Setup_and_Preflight_FINAL.ipynb`
- **Defects Identified**:
  1. `NameError: name 'audit_results' is not defined` in Step 9 when rendering the Markdown scorecard summary table.
  2. Fragile single-path discovery failing when executed in non-standard root environments.
- **Modifications Applied**:
  1. Unified the preflight results list as `audit_results = preflight_results` with uniform dictionary structures across all 12 audited assets.
  2. Implemented resilient multi-candidate root discovery (`DRIVE_AINAK`, `/content/drive/MyDrive/AINAK`, `/content`, and local fallback).
  3. Added explicit cryptographic SHA-256 validation for all 9 model checkpoints and metadata files.
- **Verification Result**: Executed locally end-to-end; all 12 assets verified with 0 errors.

---

### Notebook 01: Expanded 25-Class Gesture Recognition
- **Target File**: `notebooks/v2_colab/final_verified/01_V2_Expanded_Gesture_Recognition_FINAL.ipynb`
- **Defects Identified**:
  1. Step 9 manifest exporter crashed with `KeyError: 'prediction'` because inference results stored keys under `'predicted'`.
  2. Step 6 used synthetic landmark generation rather than evaluating on genuine held-out kinematic sequences.
- **Modifications Applied**:
  1. Standardized inference record schema to export both `'predicted'`, `'prediction'`, `'confidence'`, and `'emb_norm'`.
  2. Evaluated `GestureTemporalNet` on genuine held-out test sequences (`subject_p01_*.npy`) from `datasets/v2_fusion/features/`.
  3. Verified exact 128-D LayerNorm embedding contract (`emb.shape[-1] == 128`).
  4. Added multi-candidate path resolution for `checkpoints/gesture/best.pt`.
- **Verification Result**: Executed locally end-to-end; 25 classes recognized, 128-D embeddings verified, manifest saved to `outputs/gesture_v2_manifest.json`.

---

### Notebook 02: Expanded 251-Category Open-Vocabulary Object Detection
- **Target File**: `notebooks/v2_colab/final_verified/02_V2_Expanded_Object_Detection_FINAL.ipynb`
- **Defects Identified**:
  1. Step 5 crashed with `NameError: name 'sample_frame' is not defined`.
  2. Step 8 crashed with `NameError: name 'detections' is not defined` and `NameError: name 'CLASSES_V2' is not defined`.
  3. YOLO-World class vocabulary was unbound to the 251 assistive ontology classes.
- **Modifications Applied**:
  1. Explicitly initialized `sample_frame = frame.copy()` from extracted demonstration video frames.
  2. Populated `detections` list with bounding boxes, category names, and confidence scores from `yolo_v2.predict()`.
  3. Loaded and bound all 251 categories from `checkpoints/vision/yolo_world_classes.json` via `yolo_v2.set_classes(CLASSES_251)`.
  4. Formed the exact 256-D vision representation vector (251 category scores + 5 spatial geometry parameters: $[c_x, c_y, \text{area}, \text{corridor}, \text{conf}]$).
- **Verification Result**: Executed locally end-to-end; 251 classes bound, 256-D vectors validated, manifest saved to `outputs/vision_v2_manifest.json`.

---

### Notebook 03: Contextual Hazard Detection Engine V2
- **Target File**: `notebooks/v2_colab/final_verified/03_V2_Contextual_Hazard_Detection_FINAL.ipynb`
- **Defects Identified**:
  1. Missing `import cv2` in standalone cell execution.
  2. Keyword argument mismatch: `score_detection()` called with `relative_proximity`, `looming_rate`, and `bbox_xyxy`, while definition expected `prox`, `looming`, `bbox`.
  3. `frame_dims` undefined in Cell 5.
  4. Manually hardcoded mock hazard rules instead of utilizing the formal `hazard_policy_v2.json`.
- **Modifications Applied**:
  1. Added `import cv2` to module imports.
  2. Supported flexible keyword arguments in `score_detection()` with aliases (`prox`/`relative_proximity`, `looming`/`looming_rate`, `bbox`/`bbox_xyxy`).
  3. Loaded canonical policy parameters from `checkpoints/hazard/hazard_policy_v2.json` (thresholds: Critical 0.72, Warning 0.50, Caution 0.30).
  4. Explicitly defined `frame_dims = (720, 1280)` in benchmarking and evaluation loops.
- **Verification Result**: Executed locally end-to-end; 4 hazard tiers (CRITICAL, WARNING, CAUTION, INFO) and 8 scenarios correctly scored.

---

### Notebook 04: Audio Module & PANNs Acoustic Scene Recognition
- **Target File**: `notebooks/v2_colab/final_verified/04_V2_Audio_Module_FINAL.ipynb`
- **Defects Identified**:
  1. Failed to process raw `.wav` audio files through PANNs CNN14, relying solely on pre-extracted `.npz` feature files.
  2. Lacked the canonical silence gating threshold (`RMS < 1e-5`), risking hallucinations on silent segments.
  3. PyTorch 2.6 security restriction caused `weights_only=True` crash when loading `downstream_mlp.pt` containing numpy scalar dictionaries.
- **Modifications Applied**:
  1. Implemented raw waveform chunking (0.5s windows at 32 kHz) with live CNN14 feature extraction via `panns_inference.AudioTagging`.
  2. Integrated canonical silence gate: when $\text{RMS} < 10^{-5}$, output zero vector ($2048\text{-D}$) and set `audio_mask=False`.
  3. Added `weights_only=False` to `torch.load()` for `downstream_mlp.pt`.
  4. Evaluated downstream `AudioMLP` (2048-D $\to$ 50 ESC-50 classes) on active audio windows.
- **Verification Result**: Executed locally end-to-end; raw waveform processed, silence gate verified, manifest saved to `outputs/audio_v2_manifest.json`.

---

### Notebook 05: V2 Multimodal Fusion Transformer Verification
- **Target File**: `notebooks/v2_colab/final_verified/05_V2_Transformer_and_Multimodal_Fusion_FINAL.ipynb`
- **Defects Identified**:
  1. **Academic Integrity Violation**: Cell 5 utilized `.repeat(1, 4, 1)` to tile a single static vector across temporal steps, faking temporal sequence processing.
  2. Evaluated only 6 sensor conditions, omitting the complete ablation set.
  3. Missing SHA-256 cryptographic assertion on `checkpoints/fusion/best.pt`.
- **Modifications Applied**:
  1. Replaced fake tiling with genuine consecutive 4-frame temporal episodes loaded directly from `datasets/v2_fusion/features/` (`ep_subject_p01_*.npz`).
  2. Evaluated all **7 non-empty sensor combinations**:
     $$\{V\}, \{A\}, \{G\}, \{V+A\}, \{V+G\}, \{A+G\}, \{V+A+G\}$$
  3. Added strict cryptographic assertion:
     ```python
     assert ckpt_hash == "2c1beaca8b05b6f11038f23d34be8f03ae609fd8c4d6e45a9318f3fda964a88b"
     ```
  4. Verified all 4 output heads: `scenario_logits` (8 classes), `priority` (continuous $[0, 1]$), `alert_logits` (4 tiers), and `modality_contributions` ($3\text{-D}$ simplex via `contribution_scorer`).
- **Verification Result**: Executed locally end-to-end; all 7 sensor combinations evaluated with 0 NaNs; manifest saved to `outputs/v2_fusion/fusion_verification_manifest.json`.

---

### Notebook 06: Complete End-to-End Multimodal Demonstration
- **Target File**: `notebooks/v2_colab/final_verified/06_V2_Complete_AINAK_Demonstration_FINAL.ipynb`
- **Defects Identified**:
  1. Pipeline A did not execute the trained V1 multimodal Transformer (`fusion.pt`).
  2. Severe architectural mismatch in `V2MultimodalTransformer`: `priority_head` declared with 32 units instead of 64 units, and `contribution_scorer` was missing.
  3. Gestures were duplicated using `np.tile()` instead of temporal video sequences.
  4. Audio was unsynchronized with video frames.
  5. Cell 6 crashed in headless environments due to unguarded `display(Audio(...))` calls.
- **Modifications Applied**:
  1. Implemented genuine synchronized dual-pipeline execution:
     - **Pipeline A (V1 Baseline)**: YOLOv8n (80 COCO) + GestureLSTM (4 classes) + AudioMLP + V1 Transformer (`fusion.pt`, 180,356 params).
     - **Pipeline B (V2 Production)**: YOLO-World (251 classes) + ContextualHazardEngineV2 + GestureTemporalNet (25 classes) + V2 Transformer (`best.pt`, 608,142 params).
  2. Sequential video streaming with MediaPipe `PoseLandmarker` maintaining a sliding 24-frame landmark buffer for genuine temporal gesture modeling.
  3. Timestamp-aligned audio slice extraction with silence gating.
  4. Corrected `V2MultimodalTransformer` state_dict loading matching the trained checkpoint exactly.
  5. Guarded IPython `display` and `Audio` objects for flawless execution across both headless environments and Colab.
  6. Generated audible assistive speech alerts (`alert_speech.wav`).
- **Verification Result**: Executed locally end-to-end; 4 milestone frames evaluated across both pipelines; manifest saved to `outputs/complete_demo_v2/complete_demo_summary.json`.

---

### Notebook 07: V1 Baseline vs. V2 Capability Comparison
- **Target File**: `notebooks/v2_colab/final_verified/07_V1_vs_V2_Comparison_FINAL.ipynb`
- **Defects Identified**:
  1. Conflated the initial planning target calculation (0.082) with the true empirical test error.
  2. Missing full ablation disclosure (vision-only error vs full multi-modal error).
  3. Lacked explicit hardware specifications for CPU latency benchmarks.
- **Modifications Applied**:
  1. Corrected all tables, text, and JSON exports with the verified empirical figures:
     - **V1 Baseline MAE**: 0.102
     - **V2 Held-Out Test MAE**: **0.0932** (8.63% empirical error reduction)
     - **V2 Vision-Only Ablation MAE**: **0.1382** (+35.5% error when acoustic and gesture context are absent)
     - **V2 Full Multi-Modal Mean MAE**: **0.1113** across all 7 non-empty combinations
     - **Target Planning Calculation**: Documented 0.082 as the early theoretical project projection.
  2. Explicitly documented the benchmarking hardware: Intel Core i5-11400H @ 2.70 GHz (6 Cores / 12 Threads, 16 GB RAM, CPU runtime).
  3. Exported comparison payload to `outputs/v1_v2_comparison_metrics.json`.
- **Verification Result**: Executed locally end-to-end; bar chart rendered, comparison JSON exported cleanly.

---

## 3. Summary of Repaired Deliverables

| Notebook Name | Cells (Code/MD) | Primary Checkpoint | Key Architectural Contract | Execution Status |
| :--- | :---: | :--- | :--- | :---: |
| `00_V2_Setup_and_Preflight_FINAL.ipynb` | 9 (7 / 2) | All 8 checkpoints | SHA-256 Cryptographic Audit | **PASSED** |
| `01_V2_Expanded_Gesture_Recognition_FINAL.ipynb` | 10 (8 / 2) | `checkpoints/gesture/best.pt` | (B, 24, 132) $\to$ (B, 128) | **PASSED** |
| `02_V2_Expanded_Object_Detection_FINAL.ipynb` | 10 (8 / 2) | `checkpoints/vision/best.pt` | (B, 3, H, W) $\to$ (B, 256) | **PASSED** |
| `03_V2_Contextual_Hazard_Detection_FINAL.ipynb` | 9 (7 / 2) | `hazard_policy_v2.json` | 4 Tiers, 8 Scenarios | **PASSED** |
| `04_V2_Audio_Module_FINAL.ipynb` | 9 (8 / 1) | `Cnn14_mAP=0.431.pth` + `downstream_mlp.pt` | (B, 16000) $\to$ (B, 2048) | **PASSED** |
| `05_V2_Transformer_and_Multimodal_Fusion_FINAL.ipynb` | 10 (9 / 1) | `checkpoints/fusion/best.pt` | $\{V_{256}, A_{2048}, G_{128}\} \to$ 4 Heads | **PASSED** |
| `06_V2_Complete_AINAK_Demonstration_FINAL.ipynb` | 9 (7 / 2) | All V1 & V2 Models | Dual-Pipeline Walkthrough | **PASSED** |
| `07_V1_vs_V2_Comparison_FINAL.ipynb` | 7 (5 / 2) | Benchmarking Telemetry | V1 vs V2 Empirical Matrix | **PASSED** |

---

## 4. Verification Declaration

All eight notebooks in `notebooks/v2_colab/final_verified/` have passed:
1. JSON schema structure validation.
2. Complete Python Abstract Syntax Tree (AST) syntax validation.
3. Live end-to-end execution on local CPU hardware without errors or mocked outputs.

**Google Colab Execution Status**: **PENDING** (Awaiting upload to Google Drive and execution within a live Google Colab runtime session).
