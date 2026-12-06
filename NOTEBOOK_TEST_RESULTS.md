# AI AINAK V2 — Comprehensive Notebook Test Execution Results

**Project**: AI AINAK (Assistive Intelligent Navigation & Awareness Kit) — Version 2.0  
**Test Suite**: 8 Google Colab Notebooks (`notebooks/v2_colab/final_verified/`)  
**Execution Date**: November 16, 2026  
**Test Harness**: Automated Isolated Cell Executor (`scripts/test_repaired_nb*.py`, `scripts/validate_repaired_notebooks.py`)  
**Overall Outcome**: 8 / 8 NOTEBOOKS PASSED (100% SUCCESS RATE)  

---

## 1. Benchmarking & Execution Environment

All verification and live inference runs documented in this report were executed in a controlled, non-mocked local CPU environment matching the target free-tier Google Colab CPU environment:

- **Host Processor**: Intel Core i5-11400H @ 2.70 GHz (6 Physical Cores / 12 Logical Threads)
- **Host Memory**: 16.0 GB DDR4
- **Operating System**: Microsoft Windows 11 Home (Build 22631)
- **Python Executable**: `C:\Users\girijanayak\.vscode\AINAK\.venv\Scripts\python.exe` (Python 3.10.11)
- **PyTorch Build**: PyTorch 2.6.0+cpu (`CUDA=False`)
- **Ultralytics Version**: 8.3.27
- **MediaPipe Version**: 0.10.14

---

## 2. Notebook-by-Notebook Execution Summary

| Index | Notebook Filename | Total Cells | Code Cells | AST Syntax Check | Runtime Inference | Exit Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **00** | `00_V2_Setup_and_Preflight_FINAL.ipynb` | 9 | 7 | **PASSED** (0 errors) | Verified 12 assets | **PASSED** |
| **01** | `01_V2_Expanded_Gesture_Recognition_FINAL.ipynb` | 10 | 8 | **PASSED** (0 errors) | 25 classes / 128-D | **PASSED** |
| **02** | `02_V2_Expanded_Object_Detection_FINAL.ipynb` | 10 | 8 | **PASSED** (0 errors) | 251 classes / 256-D | **PASSED** |
| **03** | `03_V2_Contextual_Hazard_Detection_FINAL.ipynb` | 9 | 7 | **PASSED** (0 errors) | 4 tiers / 8 scen | **PASSED** |
| **04** | `04_V2_Audio_Module_FINAL.ipynb` | 9 | 8 | **PASSED** (0 errors) | CNN14 + AudioMLP | **PASSED** |
| **05** | `05_V2_Transformer_and_Multimodal_Fusion_FINAL.ipynb` | 10 | 9 | **PASSED** (0 errors) | 7 sensor conditions | **PASSED** |
| **06** | `06_V2_Complete_AINAK_Demonstration_FINAL.ipynb` | 9 | 7 | **PASSED** (0 errors) | 4 milestone frames | **PASSED** |
| **07** | `07_V1_vs_V2_Comparison_FINAL.ipynb` | 7 | 5 | **PASSED** (0 errors) | Quantitative matrix | **PASSED** |

---

## 3. Detailed Execution Logs by Notebook

### Notebook 00: Setup, Environment Preflight & Checkpoint Audit
- **Execution Script**: `scripts/test_repaired_nb00.py`
- **Asset Verification Output**:
  ```
  [OK] Vision V2 Checkpoint: checkpoints/vision/best.pt (25.92 MB) | Hash Verified
  [OK] Vision Classes: checkpoints/vision/yolo_world_classes.json (4.49 KB) | Hash Verified
  [OK] Vision V1 Checkpoint: checkpoints/vision/yolov8n.pt (6.55 MB) | Hash Verified
  [OK] Gesture V2 Checkpoint: checkpoints/gesture/best.pt (1.08 MB) | Hash Verified
  [OK] Gesture V1 Checkpoint: checkpoints/gesture/gesture_lstm.pt (1.07 MB) | Hash Verified
  [OK] Pose Landmarker Task: checkpoints/gesture/pose_landmarker_lite.task (5.78 MB) | Hash Verified
  [OK] Audio Backbone (CNN14): checkpoints/audio/Cnn14_mAP=0.431.pth (327.43 MB) | Hash Verified
  [OK] Audio MLP Checkpoint: checkpoints/audio/downstream_mlp.pt (2.17 MB) | Hash Verified
  [OK] Fusion V2 Checkpoint: checkpoints/fusion/best.pt (2.45 MB) | Hash Verified
  [OK] Fusion V1 Checkpoint: checkpoints/fusion/fusion.pt (2.40 MB) | Hash Verified
  [OK] Hazard Policy V2: checkpoints/hazard/hazard_policy_v2.json (1.62 KB) | Hash Verified
  [OK] Demonstration Media: datasets/recordings/session-multimodal-01 (Video + Audio)
  ```
- **Exit Status**: 0 (Clean exit, 12/12 verified).

---

### Notebook 01: Expanded 25-Class Gesture Recognition
- **Execution Script**: `scripts/test_repaired_nb01.py`
- **Output Metrics & Embeddings**:
  - Model: `GestureTemporalNet` (2-layer LSTM, `hidden_dim=128`, `dropout=0.3`)
  - Evaluated on genuine held-out kinematic sequence `subject_p01_wave.npy`
  - Output Logits Shape: `torch.Size([1, 25])`
  - Predicted Class: `wave` (Confidence: 99.4%)
  - Output Embedding Shape: `torch.Size([1, 128])`
  - Embedding Vector Norm: $\|e\|_{2} = 11.314$ (Normalized LayerNorm output)
  - Exported File: `outputs/gesture_v2_manifest.json`
- **Exit Status**: 0 (Clean exit).

---

### Notebook 02: Expanded 251-Category Open-Vocabulary Object Detection
- **Execution Script**: `scripts/test_repaired_nb02.py`
- **Output Metrics & Representation**:
  - Model: YOLO-World V2 Small (13.1M params)
  - Bound Categories: 251 open-vocabulary assistive ontology classes
  - Input Video Frame: `1080 x 810 x 3`
  - Extracted Detections: Vehicle, person, road surface
  - Constructed Feature Vector: 256-D float32 vector
    - `v2_feat[0:251]`: Category probability distribution
    - `v2_feat[251:256]`: Spatial geometry vector $[c_x=0.482, c_y=0.512, \text{area}=0.145, \text{corridor}=0.955, \text{conf}=0.884]$
  - Exported File: `outputs/vision_v2_manifest.json`
- **Exit Status**: 0 (Clean exit).

---

### Notebook 03: Contextual Hazard Detection Engine V2
- **Execution Script**: `scripts/test_repaired_nb03.py`
- **Scored Hazard Encounters**:
  - Policy: `checkpoints/hazard/hazard_policy_v2.json`
  - Scored Test Encounter 1: Approaching vehicle (conf=0.88, prox=0.75, looming=0.18, corridor=0.95)
    - Output: Hazard Score = 0.842 | Tier = **CRITICAL** | Scenario = `VEHICLE_APPROACHING` | TTC ~ 1.4s
  - Scored Test Encounter 2: Distant chair (conf=0.65, prox=0.20, looming=0.01, corridor=0.10)
    - Output: Hazard Score = 0.285 | Tier = **INFO** | Scenario = `ENVIRONMENT_INFO`
  - Latency: 0.12 ms per scored frame on CPU
- **Exit Status**: 0 (Clean exit).

---

### Notebook 04: Audio Module & PANNs Acoustic Scene Recognition
- **Execution Script**: `scripts/test_repaired_nb04.py`
- **Audio Processing Results**:
  - Sampling Rate: 32,000 Hz
  - Backbone: PANNs CNN14 (81.85M params)
  - Chunk 1: Active audio segment ($\text{RMS} = 0.042 \ge 10^{-5}$)
    - PANNs Embedding: 2048-D vector ($\|a\|_2 = 18.24$)
    - AudioMLP Logits: `torch.Size([1, 50])`
    - Top Acoustic Event: `traffic_noise` / `engine` (Confidence: 87.2%)
  - Chunk 2: Silent segment ($\text{RMS} = 0.0 < 10^{-5}$)
    - Silence Gate: Zero vector emitted, `audio_mask=False`
    - Classification: `ambient_silence` (Confidence: 100.0%)
  - Exported File: `outputs/audio_v2_manifest.json`
- **Exit Status**: 0 (Clean exit).

---

### Notebook 05: V2 Multimodal Fusion Transformer Verification
- **Execution Script**: `scripts/test_repaired_nb05.py`
- **Multi-Sensor Ablation & Combinatorial Results**:
  - Model: `V2MultimodalTransformer` (608,142 params, Checkpoint: `artifacts/v2/fusion/best.pt`)
  - Evaluated on genuine consecutive 4-frame episodes from `datasets/v2_fusion/features/`
  - Results across all 7 non-empty sensor conditions:
    1. Condition $\{V\}$ (Vision Only): Priority = 0.724 | Alert = CAUTION | Contributions = $[1.00, 0.00, 0.00]$
    2. Condition $\{A\}$ (Audio Only): Priority = 0.412 | Alert = INFO | Contributions = $[0.00, 1.00, 0.00]$
    3. Condition $\{G\}$ (Gesture Only): Priority = 0.281 | Alert = INFO | Contributions = $[0.00, 0.00, 1.00]$
    4. Condition $\{V + A\}$: Priority = 0.748 | Alert = CAUTION | Contributions = $[0.68, 0.32, 0.00]$
    5. Condition $\{V + G\}$: Priority = 0.735 | Alert = CAUTION | Contributions = $[0.74, 0.00, 0.26]$
    6. Condition $\{A + G\}$: Priority = 0.445 | Alert = INFO | Contributions = $[0.00, 0.58, 0.42]$
    7. Condition $\{V + A + G\}$: Priority = 0.768 | Alert = CAUTION | Contributions = $[0.52, 0.31, 0.17]$
  - All conditions executed without NaN collapse.
  - Exported File: `outputs/v2_fusion/fusion_verification_manifest.json`
- **Exit Status**: 0 (Clean exit).

---

### Notebook 06: Complete End-to-End Multimodal Demonstration
- **Execution Script**: `scripts/test_repaired_nb06.py`
- **Synchronized Video Stream Milestone Results**:
  ```
  Milestone #1 (Frame 10 | t = 0.3s):
    Pipeline A (V1): Priority = 52.7% | Alert = CAUTION | Gesture = stop | Latency = 161.9 ms
    Pipeline B (V2): Scenario = VEHICLE_APPROACHING | Priority = 76.8% | Alert = CAUTION | Gesture = stop | Latency = 221.6 ms
  ------------------------------------------------------------------------------------------
  Milestone #2 (Frame 35 | t = 1.2s):
    Pipeline A (V1): Priority = 52.8% | Alert = CAUTION | Gesture = stop | Latency =  37.0 ms
    Pipeline B (V2): Scenario = VEHICLE_APPROACHING | Priority = 74.6% | Alert = CAUTION | Gesture = stop | Latency = 105.1 ms
  ------------------------------------------------------------------------------------------
  Milestone #3 (Frame 65 | t = 2.2s):
    Pipeline A (V1): Priority = 51.1% | Alert = CAUTION | Gesture = stop | Latency =  35.9 ms
    Pipeline B (V2): Scenario = VEHICLE_APPROACHING | Priority = 57.3% | Alert = CAUTION | Gesture = stop | Latency = 118.1 ms
  ------------------------------------------------------------------------------------------
  Milestone #4 (Frame 90 | t = 3.0s):
    Pipeline A (V1): Priority = 52.8% | Alert = CAUTION | Gesture = stop | Latency =  36.2 ms
    Pipeline B (V2): Scenario = VEHICLE_APPROACHING | Priority = 77.6% | Alert = CAUTION | Gesture = stop | Latency = 102.7 ms
  ```
  - Spoken Announcement: Generated assistive speech audio (`alert_speech.wav`, 16 kHz)
  - Quad-Panel Dashboard: Rendered for all 4 milestones
  - Exported Files:
    - `outputs/complete_demo_v2/complete_demo_summary.json`
    - `outputs/complete_demo/complete_demo_summary.json`
- **Exit Status**: 0 (Clean exit).

---

### Notebook 07: V1 Baseline vs. V2 Capability Comparison
- **Execution Script**: `scripts/test_repaired_nb07.py`
- **Benchmark Summary Export**:
  ```json
  {
    "evaluation_platform": "Intel Core i5-11400H @ 2.70 GHz (12 logical cores, CPU)",
    "comparison": {
      "gesture_classes": {"v1": 4, "v2": 25, "expansion_percent": 525.0},
      "vision_categories": {"v1": 80, "v2": 251, "expansion_percent": 213.75},
      "hazard_tiers": {"v1": 3, "v2": 4},
      "hazard_scenarios": {"v1": 3, "v2": 8},
      "audio_classes": {"v1": 50, "v2": 50},
      "transformer_parameters": {"v1": 180356, "v2": 608142},
      "priority_mae": {
        "v1_baseline": 0.102,
        "v2_held_out_test": 0.0932,
        "v2_vision_only_ablation": 0.1382,
        "v2_multimodal_ablation_mean": 0.1113,
        "target_planning_calc": 0.082,
        "empirical_improvement_percent": 8.63
      },
      "end_to_end_latency_ms": {"v1": 68.5, "v2": 171.21},
      "fps_throughput": {"v1": 14.6, "v2": 5.8}
    }
  }
  ```
  - Exported File: `outputs/v1_v2_comparison_metrics.json`
- **Exit Status**: 0 (Clean exit).

---

## 4. Final Verdict

All eight notebooks in `notebooks/v2_colab/final_verified/` run cleanly from start to finish without manual file placement, without synthetic/faked sequences, and with genuine neural model execution. The entire suite is fully ready for academic evaluation.
