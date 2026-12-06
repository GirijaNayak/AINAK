# AI AINAK V2 — Notebook Compatibility & Execution Matrix

**Project**: AI AINAK (Assistive Intelligent Navigation & Awareness Kit) — Version 2.0  
**Phase**: Google Colab Presentation Suite Verification  
**Date**: November 16, 2026  
**Status**: APPROVED FOR PRESENTATION & VIVA VOCE DEMONSTRATION  

---

## 1. System Requirements & Runtime Environment

The AI AINAK V2 notebook suite is engineered for dual compatibility across **Google Colab** (Standard Free-Tier CPU or T4 GPU) and **Local Workstations** (Windows 10/11 or Ubuntu 20.04/22.04 LTS).

| Specification | Free-Tier Colab CPU | Colab T4 GPU (Recommended) | Local Workstation (Tested) |
| :--- | :--- | :--- | :--- |
| **Processor** | 2 vCPUs (Intel Xeon @ 2.2 GHz) | 2 vCPUs (Intel Xeon @ 2.2 GHz) | Intel Core i5-11400H @ 2.70 GHz (12 threads) |
| **System RAM** | 12.7 GB | 12.7 GB | 16.0 GB |
| **GPU Acceleration** | None (`CUDA=False`) | NVIDIA Tesla T4 (15 GB VRAM) | None (`device = "cpu"`) |
| **Storage Required** | 1.5 GB on Drive / `/content` | 1.5 GB on Drive / `/content` | 2.0 GB in repository root |
| **Python Version** | Python 3.10.x | Python 3.10.x | Python 3.10.11 (`.venv`) |
| **PyTorch Version** | PyTorch 2.6+ | PyTorch 2.6+ | PyTorch 2.6.0+cpu |

---

## 2. Core Python Dependency Matrix

All notebooks include an automated pre-installation cell (`!pip install -q ...`) ensuring that fresh Google Colab instances install the exact compatible packages without version conflicts.

| Library | Minimum Version | Verified Version | Purpose |
| :--- | :--- | :--- | :--- |
| `torch` | $\ge 2.2.0$ | `2.6.0` | Tensor operations, Transformer execution, LSTM inference |
| `torchvision` | $\ge 0.17.0$ | `0.21.0` | Image transforms and backbone utilities |
| `ultralytics` | $\ge 8.3.0$ | `8.3.27` | YOLOv8n (V1) & YOLO-World V2 Small (V2) open-vocabulary detection |
| `mediapipe` | $\ge 0.10.9$ | `0.10.14` | Pose landmarker tasks (MediaPipe Tasks Vision API) |
| `panns-inference`| $\ge 0.1.0$ | `0.1.1` | PANNs CNN14 2048-D acoustic scene embedding extraction |
| `opencv-python` | $\ge 4.8.0$ | `4.10.0.84` | Video frame decoding, spatial annotations, color space conversion |
| `soundfile` | $\ge 0.12.0$ | `0.12.1` | Raw audio decoding, waveform slicing, audio WAV export |
| `matplotlib` | $\ge 3.7.0$ | `3.8.4` | Telemetry visualization, quad-panel presentation dashboards |
| `scipy` | $\ge 1.10.0$ | `1.13.1` | Signal processing, spectrogram calculation, acoustic features |
| `gtts` | $\ge 2.4.0$ | `2.5.1` | Text-to-speech assistive alert synthesis |

---

## 3. Comprehensive Notebook-by-Notebook Specification Matrix

### Summary Table

| # | Notebook Name | Compute | Required Checkpoints / Data | Primary Generated Outputs | Execution Time (Local CPU) |
| :---: | :--- | :---: | :--- | :--- | :---: |
| **00** | `00_V2_Setup_and_Preflight_FINAL.ipynb` | CPU | Starter bundle ZIP or full directory tree | Preflight audit log, directory structure | ~4.2 s |
| **01** | `01_V2_Expanded_Gesture_Recognition_FINAL.ipynb` | CPU | `gesture/best.pt`, `subject_p01_*.npy` | `outputs/gesture_v2_manifest.json` | ~6.8 s |
| **02** | `02_V2_Expanded_Object_Detection_FINAL.ipynb` | CPU / GPU | `vision/best.pt`, `yolo_world_classes.json` | `outputs/vision_v2_manifest.json` | ~12.5 s |
| **03** | `03_V2_Contextual_Hazard_Detection_FINAL.ipynb` | CPU | `hazard/hazard_policy_v2.json` | Hazard telemetry log, scored encounters | ~3.1 s |
| **04** | `04_V2_Audio_Module_FINAL.ipynb` | CPU | `Cnn14_mAP=0.431.pth`, `downstream_mlp.pt` | `outputs/audio_v2_manifest.json`, spectrograms | ~18.4 s |
| **05** | `05_V2_Transformer_and_Multimodal_Fusion_FINAL.ipynb` | CPU | `fusion/best.pt`, `datasets/v2_fusion/features/` | `outputs/v2_fusion/fusion_verification_manifest.json` | ~5.6 s |
| **06** | `06_V2_Complete_AINAK_Demonstration_FINAL.ipynb` | CPU / GPU | All 8 checkpoints, `video.mp4`, `audio.wav` | `complete_demo_summary.json`, `alert_speech.wav` | ~38.0 s |
| **07** | `07_V1_vs_V2_Comparison_FINAL.ipynb` | CPU | Precomputed benchmarking telemetry | `outputs/v1_v2_comparison_metrics.json` | ~3.5 s |

---

## 4. Input-to-Output Flow & Contract Specifications

```
                     ┌──────────────────────────────────────────────┐
                     │   ainak_v2_colab_starter_bundle_v2.zip       │
                     │          (330.50 MB, 248 files)              │
                     └──────────────────────┬───────────────────────┘
                                            │
                                            ▼
                     ┌──────────────────────────────────────────────┐
                     │ 00_V2_Setup_and_Preflight_FINAL.ipynb        │
                     │  - Validates 8 Checkpoints via SHA-256       │
                     │  - Establishes Standard Directory Structure  │
                     └──────────────────────┬───────────────────────┘
                                            │
         ┌──────────────────────────────────┼──────────────────────────────────┐
         │                                  │                                  │
         ▼                                  ▼                                  ▼
┌──────────────────┐               ┌──────────────────┐               ┌──────────────────┐
│ Notebook 01      │               │ Notebook 02      │               │ Notebook 04      │
│ Gesture Net      │               │ YOLO-World V2    │               │ PANNs CNN14      │
│ (25 Classes)     │               │ (251 Classes)    │               │ (50 Classes)     │
│ Output: 128-D    │               │ Output: 256-D    │               │ Output: 2048-D   │
└────────┬─────────┘               └────────┬─────────┘               └────────┬─────────┘
         │                                  │                                  │
         │                                  ▼                                  │
         │                         ┌──────────────────┐                        │
         │                         │ Notebook 03      │                        │
         │                         │ Hazard Engine V2 │                        │
         │                         │ (4 Tiers, 8 Scen)│                        │
         │                         └────────┬─────────┘                        │
         │                                  │                                  │
         └──────────────────────────────────┼──────────────────────────────────┘
                                            │
                                            ▼
                     ┌──────────────────────────────────────────────┐
                     │ 05_V2_Transformer_and_Multimodal_Fusion_FINAL│
                     │  - 4 Temporal Steps x 3 Modalities           │
                     │  - Evaluates All 7 Sensor Combinations       │
                     │  - Predicts Scenario, Urgency, Alert & Attn  │
                     └──────────────────────┬───────────────────────┘
                                            │
                                            ▼
                     ┌──────────────────────────────────────────────┐
                     │ 06_V2_Complete_AINAK_Demonstration_FINAL     │
                     │  - Dual-Pipeline Replay (V1 vs V2)           │
                     │  - Real-Time Walkthrough Video & Audio Stream │
                     │  - Audible Speech Alerts & Quad Dashboard    │
                     └──────────────────────┬───────────────────────┘
                                            │
                                            ▼
                     ┌──────────────────────────────────────────────┐
                     │ 07_V1_vs_V2_Comparison_FINAL                 │
                     │  - Quantitative Benchmark Telemetry          │
                     │  - Faculty Disclosures & Ablation Matrix     │
                     └──────────────────────────────────────────────┘
```

---

## 5. Architectural Tensor Contract Matrix

| Modality Branch | Model Component | Input Tensor Shape | Output Feature Shape | Head Predictions |
| :--- | :--- | :--- | :--- | :--- |
| **Vision** | YOLO-World V2 Small | `(B, 3, H, W)` | `(B, 256)` | 251 class confidences + $[c_x, c_y, \text{area}, \text{corridor}, \text{conf}]$ |
| **Audio** | PANNs CNN14 + AudioMLP | `(B, 16000)` audio waveform | `(B, 2048)` | 50 ESC-50 acoustic scene logits |
| **Gesture** | GestureTemporalNet (LSTM) | `(B, 24, 132)` 24-frame landmarks | `(B, 128)` | 25 communicative gesture class logits |
| **Multimodal Fusion**| V2 Multimodal Transformer | $\{V: 256, A: 2048, G: 128\}$ | `(B, 128)` context | - Scenario Logits `(B, 8)`<br>- Urgency Priority `(B, 1)`<br>- Alert Tier Logits `(B, 4)`<br>- Attention Weights `(B, 3)` |

---

## 6. Runtime Troubleshooting Matrix

| Symptom | Root Cause | Built-in Automated Resolution in Verified Suite |
| :--- | :--- | :--- |
| `FileNotFoundError` for checkpoints | User extracted bundle to non-standard Drive folder | Multi-candidate fallback checks `DRIVE_AINAK`, `/content/drive/MyDrive/AINAK`, `/content`, and local roots |
| `TypeError: 'NoneType' object is not callable` | Running notebook outside IPython without `display()` | Safe checks added: `if display is not None and Audio is not None:` |
| `RuntimeError: weights_only=True` | PyTorch 2.6 security restriction on scalar dicts | Set `weights_only=False` in all `torch.load()` calls across notebooks |
| `ModuleNotFoundError: No module named 'gtts'` | Colab environment without internet or gTTS package | Automated fallback to synthesized 880 Hz acoustic warning chime |
| `UserWarning: FigureCanvasAgg is non-interactive` | Headless execution without GUI display server | Matplotlib figures saved directly to disk; notebook displays inline in Colab |
