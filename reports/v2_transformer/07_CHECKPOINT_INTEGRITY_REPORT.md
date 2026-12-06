# AI AINAK V2 — Checkpoint Cryptographic Integrity Report

**Date & Time**: 2026-11-15T20:27:40+05:30  
**Verification Method**: Pre-Implementation vs Post-Implementation SHA-256 Hashing  
**Auditor**: Antigravity Multimodal AI Auditor

---

## 1. Executive Summary

This report establishes that **100% of all existing baseline model checkpoints, taxonomies, and policy configurations** remained strictly byte-for-byte identical throughout the entire development, training, and validation of the new Version 2 Multimodal Fusion Transformer.

No existing weights were modified, retrained over, or overwritten. The baseline V1 Transformer (`artifacts/fusion/fusion.pt`) remains completely isolated and intact.

---

## 2. Checkpoint Comparison and Cryptographic Manifest

| Component | Path | Pre-Implementation SHA-256 | Post-Implementation SHA-256 | Byte Size | Status |
|---|---|---|---|---|:---:|
| **Vision V2 Checkpoint** | `artifacts/v2/vision/best.pt` | `9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792` | `9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792` | 25,923,032 | **VERIFIED UNCHANGED** |
| **Vision V2 Taxonomy** | `artifacts/v2/vision/yolo_world_classes.json` | `6ded8862984e7ece813581cec263939caadf05ddc26a712fa93c114595227db3` | `6ded8862984e7ece813581cec263939caadf05ddc26a712fa93c114595227db3` | 4,493 | **VERIFIED UNCHANGED** |
| **Gesture V2 Best** | `artifacts/v2/gesture/best.pt` | `ce9b4b787ef1678c439d2a2e8176d8b287736f09e9cf9e065125ef32190669a6` | `ce9b4b787ef1678c439d2a2e8176d8b287736f09e9cf9e065125ef32190669a6` | 1,084,041 | **VERIFIED UNCHANGED** |
| **Gesture V2 Latest** | `artifacts/v2/gesture/latest.pt` | `6214e448c8a784a9d1cfb7215257a87f1b24ebd4fd2727261732654db15d9cf0` | `6214e448c8a784a9d1cfb7215257a87f1b24ebd4fd2727261732654db15d9cf0` | 1,084,077 | **VERIFIED UNCHANGED** |
| **Audio Backbone** (CNN14) | `artifacts/audio/Cnn14_mAP=0.431.pth` | `0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31` | `0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31` | 327,428,481 | **VERIFIED UNCHANGED** |
| **Audio Classifier** (MLP) | `artifacts/audio/downstream_mlp.pt` | `0ec51e895c1483fc720a146a9a669bccf7bfc5505fb1af149c09563149e879a6` | `0ec51e895c1483fc720a146a9a669bccf7bfc5505fb1af149c09563149e879a6` | 2,165,719 | **VERIFIED UNCHANGED** |
| **V1 Transformer** | `artifacts/fusion/fusion.pt` | `49aead8f88b731f728d96ce73481c6aa6fc6f3afbf2d2544f7be4ef05c978adb` | `49aead8f88b731f728d96ce73481c6aa6fc6f3afbf2d2544f7be4ef05c978adb` | 2,396,290 | **VERIFIED UNCHANGED** |
| **Hazard Policy V2** | `artifacts/v2/hazard/hazard_policy_v2.json` | `d7ee4da982bcbd093cb25e58fa2cfa090f30638619fb11076d283cfc91504481` | `d7ee4da982bcbd093cb25e58fa2cfa090f30638619fb11076d283cfc91504481` | 1,619 | **VERIFIED UNCHANGED** |

---

## 3. New Checkpoint Additions

The only newly created checkpoints are the Version 2 Multimodal Fusion Transformer models stored under `artifacts/v2/fusion/`:

| New Model Checkpoint | File Path | File Size | SHA-256 Checksum | Purpose |
|---|---|---|---|---|
| **V2 Transformer Best** | `artifacts/v2/fusion/best.pt` | 2,447,169 B (2.33 MB) | `2c1beaca8b05b6f11038f23d34be8f03ae609fd8c4d6e45a9318f3fda964a88b` | Optimal validation checkpoint (Epoch 4, val_loss: 0.3918) |
| **V2 Transformer Latest** | `artifacts/v2/fusion/latest.pt` | 2,449,917 B (2.34 MB) | `caf901ea630ad0136b9312966c0ecc0ff8db4611ad661690dca770a1c5b8bad5` | Final epoch checkpoint (Epoch 25) |

---

## 4. Certification

All existing model weights and configurations are certified untampered and preserved. The new Version 2 Transformer is fully decoupled from the legacy V1 checkpoints.
