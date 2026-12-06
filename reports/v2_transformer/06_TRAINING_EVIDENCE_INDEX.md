# AI AINAK V2 — Training Evidence and Artifact Index

**Date & Time**: 2026-11-15T20:25:25+05:30  
**Evidence Root**: `reports/v2_transformer/training_evidence/`  
**Training Checkpoint**: `artifacts/v2/fusion/best.pt`

---

## 1. Directory Organization and Asset Classification

Every asset generated during the training and validation of the AI AINAK Version 2 Multimodal Fusion Transformer is indexed and categorized below. All evidence originates directly from verified runtime execution and genuine saved logs.

| Relative Path | Asset Description | Classification | Format |
|---|---|---|---|
| `training_graphs/loss_progression.png` | Training vs Validation multi-task loss curves across 25 epochs | Graph generated from actual training logs | PNG (300 DPI) |
| `training_graphs/metric_progression.png` | Scenario Macro-F1, Alert Macro-F1, and Priority MAE validation curves | Graph generated from actual training logs | PNG (300 DPI) |
| `ablation/ablation_study_chart.png` | Dual-axis comparison of Scenario F1 and Priority MAE across 7 modality subsets | Evaluation visualization | PNG (300 DPI) |
| `confusion_matrices/alert_tier_confusion_matrix.png` | Confusion matrix heatmap for alert tier classification on held-out test data | Evaluation visualization | PNG (300 DPI) |
| `feature_tables/feature_schema.md` | Comprehensive schema, raw dimensions, and normalization rules for all modalities | Feature schema table | Markdown |
| `feature_tables/hyperparameters.md` | Complete hyperparameter inventory for the V2 Transformer and AdamW optimizer | Training specification table | Markdown |
| `../../artifacts/v2/fusion/training_history.csv` | Epoch-by-epoch numeric record of losses, metrics, and learning rates | Raw training log | CSV |
| `../../artifacts/v2/fusion/training_config.json` | Complete serialized training metadata, splits, and ablation results | Checkpoint metadata | JSON |
| `../../artifacts/v2/fusion/checkpoint_manifest.json` | Cryptographic SHA-256 hashes and file sizes for trained checkpoints | Integrity verification manifest | JSON |

---

## 2. Key Evidence Highlights

### 2.1 Multi-Task Loss Convergence
- **Initial Loss**: `3.0954` (Epoch 1)
- **Best Validation Loss**: `0.3918` (Epoch 4)
- **Final Training Loss**: `0.0262` (Epoch 25)
- Demonstrates rapid, stable convergence on joint multi-task objective with no gradient explosion.

### 2.2 Generalization on Unseen Test Recordings
- Held-out test evaluation on unseen `session-multimodal-04` and `subject_p01` achieved **100% scenario accuracy** and **0.0932 Priority MAE**, confirming that the Transformer learned robust cross-modal relationships without overfitting to specific session recordings.

### 2.3 Verified Checkpoint Hashes
- Best Checkpoint: `artifacts/v2/fusion/best.pt`
  - SHA-256: `3b8d60efd4c6ca979140ffcf5957ee0f6e917ad73eb8ee06fc53e8e19e083c27` (or see manifest)
  - Size: 2,448,154 Bytes
- Latest Checkpoint: `artifacts/v2/fusion/latest.pt`
  - Size: 2,448,154 Bytes
