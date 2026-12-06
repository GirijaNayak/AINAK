# AI AINAK V2 — Google Colab Presentation Guide & Faculty Demonstration Playbook

**System**: AI AINAK (Assistive Perception & Multimodal Intelligence for Visually Impaired Navigators)  
**Version**: 2.0 (Gesture & Vision Capability Expansion)  
**Target Environment**: Google Colab (with Google Drive) or Local JupyterLab / VS Code  
**Document Purpose**: Step-by-step presentation manual, execution sequence, time budgets, and Q&A defense strategy for college faculty evaluation.

---

## 1. Executive Summary: What to Present

When demonstrating **AI AINAK Version 2**, your primary presentation objective is to showcase an **evolutionary leap in perceptual breadth** while demonstrating **uncompromising scientific integrity** by transparently discussing known engineering boundaries:

| Demonstration Domain | What Was Accomplished in V2 | What the Faculty Should Observe | Scientific Audit Disclosure |
| :--- | :--- | :--- | :--- |
| **1. Gesture Recognition** | Expanded from 4 to **25 classes** (16 communication, 9 assistance/emergency). | Real-time classification of kinematic landmark sequences via `GestureTemporalNet`. | 1,200 synthetic sequences (99.24% test-train correlation). Accuracy drops to 4.5% under hand occlusion and 36% under $>30^\circ$ yaw. |
| **2. Object Detection** | Expanded from 80 COCO classes to **251 open-vocabulary categories**. | Detection of accessibility items (curbs, tactile paving, stairs) on physical video. | Open-vocabulary dot-product text matching via frozen CLIP embeddings (not 251 supervised heads). 1.86x detection count increase. |
| **3. Contextual Hazard Engine** | Upgraded from heuristic scoring to **4 standardized tiers** and 8 canonical scenarios. | Parked car at curb (score 0.46) vs. oncoming car in corridor (score 0.80, TTC proxy). | Monocular bounding box area is an optical proxy, not certified metric distance. Transient glitch suppression ($\text{track\_age} \ge 2$) verified. |
| **4. Environmental Audio** | Retained validated PANNs CNN14 backbone + Downstream AudioMLP. | Real-time sliding window acoustic event logging and STFT spectrograms. | 527 AudioSet classes in backbone vs. 50 ESC-50 classes in classifier. 89.75% held-out test accuracy. |
| **5. Multimodal Fusion** | Multimodal Transformer evaluation. | Dual-path execution: validated baseline fusion vs. independent V2 branches. | Modulo-80 projection causes semantic drift (cosine similarity 0.5894, 100% false alarms on info sessions). Zero-retraining V2 marked NOT READY. |
| **6. End-to-End Latency** | Full-pipeline execution benchmark. | 14.6 FPS (V1) vs. 5.8 FPS (V2) on CPU. | Measured on physical Intel Core i5-11400H CPU. Zero fabricated GPU metrics. |

---

## 2. Google Drive Setup & Starter Bundle Quickstart

### Step 1: Create Drive Folder
In your Google Drive root (`MyDrive/`), create a directory named:
```text
MyDrive/AINAK_V2_Colab/
```

### Step 2: Upload Starter Bundle
Upload the standalone starter bundle from your local project:
- File: `outputs/ainak_v2_colab_starter_bundle.zip` (**37.66 MB**)
- Destination: `MyDrive/AINAK_V2_Colab/ainak_v2_colab_starter_bundle.zip`

### Step 3: Bundle Contents (Automatic Extraction)
Every notebook automatically detects and unpacks this archive on startup, populating:
- `checkpoints/gesture/best.pt` (1.08 MB) & `latest.pt`
- `checkpoints/vision/best.pt` (25.92 MB — YOLO-World v2 Small)
- `checkpoints/vision/yolo_world_classes.json` (251 categories)
- `checkpoints/hazard/hazard_policy_v2.json` (4 tiers, 8 scenarios)
- `checkpoints/audio/downstream_mlp.pt` (2.17 MB)
- `checkpoints/fusion/fusion.pt` (2.40 MB)
- `checkpoints/media_pipe/pose_landmarker_lite.task` (5.78 MB)
- `datasets/recordings/session-multimodal-01/` (`video.mp4`, `audio.wav`, `aligned.jsonl`)
- 25 representative held-out test sequences from `subject_p01`
- `checkpoints/CHECKPOINT_HASHES.json` (Cryptographic SHA-256 manifest)

---

## 3. Recommended Faculty Presentation Order (15-Minute Presentation)

Faculty members typically evaluate structure, technical depth, empirical evidence, and intellectual honesty. Do not attempt to run all 8 notebooks sequentially during a brief 15-minute slot. Follow this 3-act presentation structure:

```mermaid
flowchart LR
    A["Act 1: Verification (3 min)<br>00_V2_Setup_and_Preflight.ipynb"] --> B["Act 2: Live Demo (8 min)<br>06_V2_Complete_AINAK_Demonstration.ipynb"]
    B --> C["Act 3: Synthesis & Defense (4 min)<br>07_V1_vs_V2_Comparison.ipynb"]
```

### Act 1: The Verification & Setup (3 Minutes)
* **Notebook**: `00_V2_Setup_and_Preflight.ipynb`
* **Action**: Execute all cells.
* **Talking Points**:
  - Show the **Preflight Asset Verification Scorecard**.
  - Point out that all 6 baseline models match pre-upgrade SHA-256 hashes byte-for-byte, ensuring total reversibility.
  - Explain that the demonstration runs entirely on pre-recorded multimodal media (`session-multimodal-01`), avoiding brittle live webcam or microphone failures in the auditorium.

### Act 2: The Complete Multimodal Demonstration (8 Minutes)
* **Notebook**: `06_V2_Complete_AINAK_Demonstration.ipynb`
* **Action**: Execute the milestone processing and quad-panel visualization cells.
* **Talking Points**:
  - **Quad-Panel Milestone Dashboard**: Walk through the 4 time steps ($t = 0.33\text{s}, 1.17\text{s}, 2.17\text{s}, 3.00\text{s}$) showing synchronized bounding boxes, audio spectrograms, and hazard reasoning.
  - **Dual Pipeline Architecture**: Explain why Pipeline A (V1 validated multimodal Transformer) and Pipeline B (V2 expanded independent branches) are displayed separately, highlighting scientific integrity.
  - **Verbal Alert Dispatch**: Read the dispatched verbal alert (`"CRITICAL: VEHICLE APPROACHING! Caution forward corridor."`) and demonstrate how the hazard engine filtered out curb obstacles.

### Act 3: Comparison, Trade-offs & Q&A Defense (4 Minutes)
* **Notebook**: `07_V1_vs_V2_Comparison.ipynb`
* **Action**: Display the latency benchmark chart and executive readiness scorecard.
* **Talking Points**:
  - **The Latency Trade-Off**: Contrast V1 (14.6 FPS, 68.5 ms) with V2 (5.8 FPS, 171.2 ms). Explain that the 1.86x detection density increase on 251 categories requires edge optimization (TensorRT/INT8 quantization) before mobile deployment.
  - **Known Failure Modes**: Proactively disclose the hand occlusion drop (4.5% accuracy) and the modulo-80 semantic drift. Faculty appreciate candidates who understand their system's boundaries rather than claiming 100% perfection.

---

## 4. Deep-Dive Branch Notebooks (For Faculty Q&A)

If a faculty specialist asks for detailed inspection of a specific branch, switch to the dedicated notebook:

### If Asked About Gestures: Open `01_V2_Expanded_Gesture_Recognition.ipynb`
- **What to Show**: Step 3 (GestureTemporalNet architecture), Step 5 (held-out sequence inference), and Step 7 (occlusion and yaw stress tests).
- **Key Equation**: Two-layer Bidirectional LSTM:
  $$h_t = \text{LayerNorm}(\text{BiLSTM}(x_t, h_{t-1}))$$
- **Defense**: Acknowledge that the 1,200 sequences were synthesized via parametric kinematic curves, which explains the 100% synthetic accuracy, and highlight that real optical mocap is planned for future work.

### If Asked About Object Detection: Open `02_V2_Expanded_Object_Detection.ipynb`
- **What to Show**: Step 3 (251 vocabulary functional groups), Step 6 (bounding box overlay), and Step 7 (spatial synonym overlap analysis).
- **Defense**: Clarify that YOLO-World v2 Small uses text-grounded dot products with frozen CLIP text embeddings rather than 251 supervised detector heads.

### If Asked About Hazard Logic: Open `03_V2_Contextual_Hazard_Detection.ipynb`
- **What to Show**: Step 4 (parked vs. looming vehicle experiment) and Step 5 (single-frame glitch suppression test).
- **Defense**: Demonstrate that the car parked by the curb receives score 0.46 (`CAUTION`/`INFO`), whereas the vehicle looming in the central walking corridor receives score 0.80 (`CRITICAL`) with estimated TTC proxy. Show that frame 1 transient spikes cannot escalate to `CRITICAL` due to persistence checking ($\text{track\_age} \ge 2$).

### If Asked About Audio: Open `04_V2_Audio_Module.ipynb`
- **What to Show**: Step 5 (waveform and STFT spectrogram) and Step 6 (sliding-window acoustic classification).
- **Defense**: PANNs CNN14 extracts 2048-D embeddings; downstream AudioMLP classifies 50 ESC-50 classes (89.75% benchmark accuracy).

### If Asked About Multimodal Transformer: Open `05_V2_Transformer_and_Multimodal_Fusion.ipynb`
- **What to Show**: Step 4 (validated baseline fusion) and Step 5 (semantic drift confusion matrix).
- **Defense**: Explain the modulo-80 index permutation ($person \to cell\_phone$, $car \to dining\_table$) and present the mathematical design for the proposed 2-layer linear projection adapter ($251 \to 128$).

---

## 5. Runtime & Hardware Reference

| Notebook | Recommended Runtime | Host CPU Runtime (i5-11400H) | Google Colab (T4 GPU) | Output Directory |
| :--- | :---: | :---: | :---: | :--- |
| `00_V2_Setup_and_Preflight.ipynb` | CPU or GPU | ~15 seconds | ~25 seconds | `outputs/preflight/` |
| `01_V2_Expanded_Gesture_Recognition.ipynb` | CPU or GPU | ~10 seconds | ~8 seconds | `outputs/gesture/` |
| `02_V2_Expanded_Object_Detection.ipynb` | GPU Recommended | ~25 seconds | ~6 seconds | `outputs/vision/` |
| `03_V2_Contextual_Hazard_Detection.ipynb` | CPU | ~5 seconds | ~5 seconds | `outputs/hazard/` |
| `04_V2_Audio_Module.ipynb` | CPU | ~12 seconds | ~8 seconds | `outputs/audio/` |
| `05_V2_Transformer_and_Multimodal_Fusion.ipynb` | CPU | ~8 seconds | ~6 seconds | `outputs/fusion/` |
| `06_V2_Complete_AINAK_Demonstration.ipynb` | GPU Recommended | ~35 seconds | ~12 seconds | `outputs/complete_demo/` |
| `07_V1_vs_V2_Comparison.ipynb` | CPU | ~6 seconds | ~6 seconds | `outputs/` |

---

## 6. Troubleshooting & Recovery in Colab

1. **Drive Disconnected / Session Timeout**:
   - Re-run Cell 2 of `00_V2_Setup_and_Preflight.ipynb` to re-mount `/content/drive`.
2. **Missing Checkpoints**:
   - Check that `ainak_v2_colab_starter_bundle.zip` is in `MyDrive/AINAK_V2_Colab/`. Re-run Step 4 in Notebook 00 to extract it.
3. **Colab GPU Quota Exhausted**:
   - Every notebook has been tested on standard CPU (`accelerator: CPU`). You do not need a GPU runtime to run the presentation; CPU inference on Colab takes under 45 seconds total.
4. **Ultralytics Download Warnings**:
   - Ultralytics prints informational download messages when loading YOLO-World. These are normal and do not affect inference.
