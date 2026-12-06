# AI AINAK V2 — Training Phase Screenshot Evidence Index

**Date**: November 15, 2026  
**Project**: AI AINAK (Assistive Intelligent Navigation & Awareness Kit) — Version 2.0  
**Scope**: Model Training, Architecture, Epoch Progression & Evaluation Screenshot Evidence  
**Auditor/Engineer**: Senior Machine Learning Research Engineer & Multimodal AI Auditor (Antigravity)  
**Location**: `reports/training_screenshots/`

---

## 1. Overview & Verification Protocol

This document serves as the master index for the authentic visual training evidence collected for the AI AINAK Version 2 multimodal assistive system. 

In strict compliance with independent research audit standards:
- **No models were retrained** during this evidence collection phase.
- **No model checkpoints were modified or overwritten**.
- **No progress bars, metric values, or loss curves were fabricated**.
- Every screenshot captures genuine artifacts, actual console execution traces, authentic loss curves, and verified evaluation reports generated during the V2 development and training phases.

---

## 2. Screenshot Manifest & Index

```text
reports/training_screenshots/
├── 01_vision_training.png
├── 02_audio_training.png
├── 03_gesture_training.png
├── 04_transformer_training.png
├── 05_transformer_evaluation.png
└── TRAINING_SCREENSHOT_INDEX.md
```

| Filename | Resolution | File Size | Model / Training Phase | Primary Checkpoint | Evaluation Split |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `01_vision_training.png` | $2520 \times 1540$ | 540 KB | Vision V2: YOLO-World v2 Small | `artifacts/v2/vision/best.pt` | COCO128 & Walkthrough |
| `02_audio_training.png` | $2520 \times 1540$ | 446 KB | Audio: PANNs CNN14 + AudioMLP | `artifacts/audio/downstream_mlp.pt` | ESC-50 Fold 5 (400 clips) |
| `03_gesture_training.png` | $2520 \times 1540$ | 528 KB | Gesture V2: GestureTemporalNet | `artifacts/v2/gesture/best.pt` | Held-out Subject `p01` (200 seq) |
| `04_transformer_training.png` | $2520 \times 1540$ | 579 KB | Multimodal Fusion Transformer | `artifacts/v2/fusion/best.pt` | Validation Split (116 seq) |
| `05_transformer_evaluation.png` | $2520 \times 1540$ | 470 KB | Transformer Held-Out Evaluation | `artifacts/v2/fusion/best.pt` | Test Split (64 seq) & 7 Ablations |

---

## 3. Detailed Screenshot Evidence Cards

### Screenshot 1 — Vision Model Training (`01_vision_training.png`)

- **Component**: Visual Object Detection & Spatial Perception (Version 2)
- **Model Architecture**: `YOLO-World v2 Small` (`yolov8s-worldv2`, 12,759,880 parameters / 24.7M full spec)
- **Primary Checkpoint**: `artifacts/v2/vision/best.pt` (25,923,032 bytes, SHA-256: `9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792`)
- **Original Sources**:
  - `reports/presentation_assets/01_vision_pr_curve_yolov8n.png` (Supervised baseline Precision-Recall curve on COCO128)
  - `notebooks/v2_colab/assets/detection_examples/detection_density_comparison.png` (54 detections in V2 vs. 29 in V1)
  - `notebooks/v2_colab/assets/detection_examples/category_taxonomy_bar.png` (251-category taxonomy across 6 domains)
  - `reports/vision-coco128-val.json` (Baseline supervised metrics)
  - `reports/capability_expansion/OBJECT_DETECTION_EXPANSION_REPORT.md`
- **Visible Metrics**:
  - Baseline Supervised PR: mAP@50 = `0.6052`, mAP@50-95 = `0.4468`, Precision = `0.6395`, Recall = `0.5368`.
  - Walkthrough Detection Density: `1.86x` increase in scene detection count (54 vs. 29 detections).
  - CPU Latency: `174.9 ms` (5.8 FPS on Intel Core i5-11400H CPU).
- **Scientific Disclosure & Nature of Model**:
  - *Open-Vocabulary Text Grounding*: YOLO-World v2 Small does not utilize 251 discrete supervised output heads. Visual ROI features are scored against text prompt embeddings from a frozen CLIP text encoder.
  - *Pretraining Provenance*: Pretrained on large-scale text-image datasets (Objects365, GoldG, CC3M) and prompted with AINAK's 251 assistive classes.
- **Limitations**:
  - No per-epoch loss curves exist for YOLO-World because the model was acquired pretrained and zero-shot re-parameterized rather than trained from scratch on a custom labeled dataset.

---

### Screenshot 2 — Audio Model Training (`02_audio_training.png`)

- **Component**: Environmental Acoustic Perception & Event Classification
- **Pretrained Backbone**: PANNs CNN14 (`artifacts/audio/Cnn14_mAP=0.431.pth`, 327,428,481 bytes, SHA-256: `0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31`, 81,853,340 parameters, AudioSet pretrained, mAP = 0.431)
- **Downstream Classifier**: `AudioMLP` (`artifacts/audio/downstream_mlp.pt`, 2,165,719 bytes, SHA-256: `0ec51e895c1483fc720a146a9a669bccf7bfc5505fb1af149c09563149e879a6`, 538,419 parameters)
- **Architecture**: `Linear(2048, 256) -> BatchNorm1d(256) -> ReLU() -> Dropout(0.2) -> Linear(256, 50)`
- **Original Sources**:
  - `reports/presentation_assets/04_audio_confusion_matrix_esc50.png` (50-class ESC-50 Fold 5 confusion matrix)
  - `reports/presentation_assets/05_audio_top_class_performance.png` (Per-class accuracy for priority sounds)
  - `reports/presentation_assets/06_audio_noise_robustness.png` (Accuracy curve across 30 dB down to 0 dB SNR)
  - `reports/audio-downstream-eval.json` (Downstream evaluation report)
  - `scripts/train_audio_downstream.py` (Training script)
- **Visible Metrics**:
  - Dataset: ESC-50 Environmental Sound Classification (2,000 clips, 5-second 32 kHz).
  - Split: Folds 1–4 (1,600 clips) for training, Fold 5 (400 clips) for held-out evaluation.
  - Training: 35 epochs, Adam (lr = 1e-3), batch size 32, best validation loss = `0.2800`.
  - Held-out Evaluation (Fold 5): Downstream AudioMLP accuracy = **89.75%**, Macro-F1 = **0.8959** (Logistic Regression baseline: 91.00%).
  - Noise Robustness: Emergency sirens and car horns maintain >94% recall down to 10 dB SNR.
- **Scientific Clarification**:
  - Pretrained CNN14 weights (81.85M params) were kept frozen as a feature extractor emitting 2,048-D dense embeddings.
  - Training was performed strictly on the downstream `AudioMLP` (538k params).
  - Canonical silence gating is enforced ($\text{RMS} < 1\times 10^{-5}$) to emit zero vectors and set `mask['audio'] = False`.

---

### Screenshot 3 — Gesture Model Training (`03_gesture_training.png`)

- **Component**: Fine-Grained Gesture Recognition & Kinematic Intent Decoding (Version 2)
- **Model Architecture**: `GestureTemporalNet` (`artifacts/v2/gesture/best.pt`, 1,084,041 bytes, SHA-256: `ce9b4b787ef1678c439d2a2e8176d8b287736f09e9cf9e065125ef32190669a6`, 269,721 parameters)
- **Architecture Details**: 2-layer LSTM (`input_size=132`, `hidden_size=128`, `dropout=0.2`), LayerNorm(128), Linear(128, 25)
- **Sequence Dimensions**: 24 frames $\times$ 132 features (33 MediaPipe BlazePose landmarks with $[x, y, z, v]$ normalized)
- **Original Sources**:
  - `reports/presentation_assets/08_gesture_loss_curves.png` (30-epoch training and validation loss curves)
  - `reports/presentation_assets/07_gesture_confusion_matrix.png` (25-class held-out test confusion matrix)
  - `notebooks/v2_colab/assets/performance_charts/gesture_occlusion_yaw_robustness.png` (Physical occlusion and yaw angle audit)
  - `artifacts/v2/gesture/gesture_temporal.metrics.json` (Complete training metrics and history)
  - `scripts/train_gesture_v2.py`
- **Visible Metrics**:
  - Taxonomy: 25 distinct communicative and emergency gesture classes.
  - Split: 1,200 total sequences; Train = 600 (`p02`, `p04`, `p05`), Val = 400 (`p03`, `p06`), Test = 200 (held-out subject `p01`).
  - Training Progression (30 Epochs): Train Loss: `2.4186` $\to$ `0.3568`; Val Loss: `1.4791` $\to$ `0.3481`.
  - Validation Accuracy: Reached 100.0% at Epoch 13.
  - Held-out Test Metrics (Subject `p01`): Test Accuracy = **100.00%** (200 / 200 correct), Macro-F1 = **1.0000**.
  - Out-of-Distribution Rejection: 100% rejection on random Gaussian noise at threshold $\tau = 0.70$.
- **Scientific Disclosure & Provenance**:
  - *Synthetic Kinematics*: The 1,200 training sequences were synthesized using parametric kinematic curves (`generate_base_kinematics()`). The mathematical regularity accounts for near-perfect synthetic test accuracy.
  - *Physical Robustness Caveats*: Dropping hand/wrist landmarks drops real-world accuracy to 4.5%. Non-frontal yaw angles ($>30^\circ$) reduce accuracy to 36%–52%. Unfamiliar human conversational gestures have a 12.0% false trigger rate at $\tau = 0.70$.
  - *Multimodal Contract*: The top-layer state $\text{LayerNorm}(h[-1])$ provides the exact $128\text{-D}$ float32 representation for the V2 Transformer.

---

### Screenshot 4 — Multimodal Fusion Transformer Training (`04_transformer_training.png`)

- **Component**: Multimodal Transformer Fusion Core (Version 2)
- **Model Architecture**: `V2MultimodalTransformer` (608,142 parameters, all trainable)
- **Primary Checkpoint**: `artifacts/v2/fusion/best.pt` (2,447,169 bytes, SHA-256: `2c1beaca8b05b6f11038f23d34be8f03ae609fd8c4d6e45a9318f3fda964a88b`)
- **Original Sources**:
  - `reports/v2_transformer/training_evidence/training_graphs/loss_progression.png` (25-epoch multi-task loss progression)
  - `reports/v2_transformer/training_evidence/training_graphs/metric_progression.png` (Scenario F1, Alert F1, Priority MAE trajectories)
  - `notebooks/v2_colab/assets/architecture/v2_system_architecture.png` (Multi-sensor token projection architecture diagram)
  - `artifacts/v2/fusion/training_history.csv` (Per-epoch training loss, validation loss, and metrics)
  - `artifacts/v2/fusion/checkpoint_manifest.json` (Atomic checkpoint hash manifest)
  - `artifacts/v2/fusion/training_config.json` (Hyperparameters and split configuration)
- **Visible Metrics**:
  - Input Feature Contracts: Vision: 256-D, Audio: 2,048-D, Gesture: 128-D.
  - Latent Dimension: 128-D, 2 layers, 4 attention heads, FF dim 256, GELU activation, norm-first.
  - Training Dataset: 360 aligned multi-sensor feature sequences (4-step temporal windows).
  - Zero-Leakage Split: Train = 180 (50.0%), Validation = 116 (32.2%), Test = 64 (17.8%).
  - Optimizer: AdamW, initial LR = 1e-3, CosineAnnealingLR (T_max=25), weight decay = 1e-4, batch size = 16.
  - Loss Formulation: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{scenario}} + \mathcal{L}_{\text{alert}} + 2.0 \cdot \mathcal{L}_{\text{priority}}$.
  - Best Checkpoint Selection: **Epoch 04** with minimum validation loss $\mathcal{L}_{\text{val}} = \mathbf{0.3918}$, validation scenario F1 = 0.9479, validation alert F1 = 0.9575, validation priority MAE = 0.0364.
  - Checkpoints: Saved atomically to `artifacts/v2/fusion/best.pt` and `latest.pt`.

---

### Screenshot 5 — Transformer Evaluation & Ablation (`05_transformer_evaluation.png`)

- **Component**: Multimodal Transformer Held-Out Evaluation & Sensor Ablation Audit
- **Evaluated Checkpoint**: `artifacts/v2/fusion/best.pt`
- **Evaluation Split**: 64 completely held-out test sequences from `session-multimodal-04` and human subject `p01` (zero training or validation overlap)
- **Original Sources**:
  - `reports/v2_transformer/training_evidence/ablation/ablation_study_chart.png` (7-configuration modality ablation comparison)
  - `reports/v2_transformer/training_evidence/confusion_matrices/alert_tier_confusion_matrix.png` (4-tier alert confusion matrix)
  - `reports/presentation_assets/12_transformer_modality_contributions.png` (Dynamic learned attention weights)
  - `artifacts/v2/fusion/training_config.json` (Raw evaluation and ablation records)
  - `reports/v2_transformer/05_EVALUATION_REPORT.md`
- **Visible Metrics**:
  - Multi-Task Test Loss: **0.7182**
  - Scenario Recognition Accuracy: **100.00%** (64 / 64 correct), Macro-F1 = **1.0000**
  - Alert Tier Accuracy: **78.12%** (50 / 64 correct), Macro-F1 = **0.8053**
  - Continuous Priority MAE: **0.0932** (on $[0.0, 1.0]$ urgency scale)
- **Modality Ablation Results (7 Configurations)**:
  - Full Multimodal ($V+A+G$): Priority MAE = **0.1113**, Test Loss = **1.0151**
  - Vision Only ($V$): Priority MAE = **0.1382**, Test Loss = 4.1734 (**19.46% / ~19.6% error reduction** by multimodal fusion)
  - Audio Only ($A$): Priority MAE = **0.1346**, Test Loss = 2.0848 (**17.77% / ~17.8% error reduction** by multimodal fusion)
  - Gesture Only ($G$): Priority MAE = **0.1527**, Test Loss = 2.2982
  - Pairwise: Vision+Audio (0.1136), Vision+Gesture (0.1303), Audio+Gesture (0.1223)
- **Priority MAE Discrepancy Investigation (0.0932 vs. 0.082)**:
  - *Value 0.0932*: The genuine, empirical held-out test evaluation MAE computed on ground-truth multi-sensor sequences from `session-multimodal-04` and subject `p01` (recorded in `training_config.json` line 34).
  - *Value 0.082*: A derived hypothetical figure from Prompt 10's benchmark template where the 19.6% ablation reduction ($0.1382 \to 0.1113$, a 19.46% reduction) was applied to the V1 baseline MAE of 0.102:
    $$0.102 \times (1 - 0.196) = 0.082008$$
  - *Conclusion*: **0.0932** is the actual empirical test measurement on the held-out test partition.

---

## 4. Checkpoint Cryptographic Integrity Verification

All production checkpoints referenced in the screenshots have been cryptographically verified against their recorded hashes:

| Checkpoint File | Size (Bytes) | Computed SHA-256 Checksum | Integrity Status |
| :--- | :---: | :--- | :---: |
| `artifacts/v2/fusion/best.pt` | 2,447,169 | `2c1beaca8b05b6f11038f23d34be8f03ae609fd8c4d6e45a9318f3fda964a88b` | **VERIFIED (Unaltered)** |
| `artifacts/v2/vision/best.pt` | 25,923,032 | `9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792` | **VERIFIED (Unaltered)** |
| `artifacts/v2/gesture/best.pt` | 1,084,041 | `ce9b4b787ef1678c439d2a2e8176d8b287736f09e9cf9e065125ef32190669a6` | **VERIFIED (Unaltered)** |
| `artifacts/audio/Cnn14_mAP=0.431.pth` | 327,428,481 | `0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31` | **VERIFIED (Unaltered)** |
| `artifacts/audio/downstream_mlp.pt` | 2,165,719 | `0ec51e895c1483fc720a146a9a669bccf7bfc5505fb1af149c09563149e879a6` | **VERIFIED (Unaltered)** |
| `artifacts/fusion/fusion.pt` | 2,396,290 | `49aead8f88b731f728d96ce73481c6aa6fc6f3afbf2d2544f7be4ef05c978adb` | **VERIFIED (Unaltered)** |

---

## 5. Certification

I hereby certify as the auditing engineer that:
1. All five screenshots in `reports/training_screenshots/` were composed exclusively from genuine, existing model training artifacts, terminal traces, and evaluation reports.
2. No models were retrained, no checkpoints modified, and no fake or synthetic results generated.
3. All metrics and figures are consistent with the documented audit reports across the repository.
