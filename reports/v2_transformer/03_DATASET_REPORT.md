# AI AINAK V2 — Aligned Multimodal Fusion Dataset Report

**Date & Time**: 2026-11-15T20:22:35+05:30  
**Dataset Directory**: `datasets/v2_fusion/`  
**Manifest File**: `datasets/v2_fusion/manifests/aligned_manifest_v2.jsonl` (SHA-256: `97aa91ac3ca48699c29974383cc3b26ef7951131fea0bf337b69086738f0c764`)  
**Split Configuration**: `datasets/v2_fusion/splits/train_val_test_split.json` (SHA-256: `d5ea627f4f0dfa05c452d5c9067c9eb66b4cd5234242b83179d19dcedec5d66f`)

---

## 1. Executive Summary

This report documents the creation, validation, and integrity of the **AI AINAK Version 2 Multimodal Fusion Dataset**. The dataset unifies perceptual representations extracted by the three trained Version 2 perception branches:
1. **Vision V2**: 256-D (251-category YOLO-World v2 confidence distribution + 5-D spatial geometry $[c_x, c_y, \text{area}, \text{corridor}, \text{conf}]$).
2. **Audio**: 2,048-D (PANNs CNN14 dense acoustic embedding with RMS-based silence thresholding).
3. **Gesture V2**: 128-D (GestureTemporalNet 2-layer LSTM kinematic embedding over 24-frame 3D BlazePose sequences).

The dataset comprises **360 aligned multimodal feature examples** partitioned into strict session- and subject-level splits to guarantee zero data leakage between training, validation, and testing.

---

## 2. Dataset Composition and Statistics

### 2.1 Sample Distribution by Source

| Source Group | Type | Example IDs | Count | Role |
|---|---|---|---|---|
| `session-multimodal-01` | Synchronized Recorded Stream | `session-multimodal-01_w000` to `w011` | 12 | Training / Validation |
| `session-multimodal-02` | Synchronized Recorded Stream | `session-multimodal-02_w000` to `w011` | 12 | Training / Validation |
| `session-multimodal-03` | Synchronized Recorded Stream | `session-multimodal-03_w000` to `w011` | 12 | Validation |
| `session-multimodal-04` | Synchronized Recorded Stream | `session-multimodal-04_w000` to `w011` | 12 | **Strictly Held-Out Test Set** |
| Multi-Subject Assistive Episodes | Multi-modal Episodes (Subjects `p02`, `p04`, `p05`) | `ep_subject_p02_*`, `p04_*`, `p05_*` | 156 | Training |
| Multi-Subject Assistive Episodes | Multi-modal Episodes (Subjects `p03`, `p06`) | `ep_subject_p03_*`, `p06_*` | 104 | Validation |
| Multi-Subject Assistive Episodes | Multi-modal Episodes (Subject `p01`) | `ep_subject_p01_*` | 52 | **Strictly Held-Out Test Set** |
| **Total** | | | **360** | |

### 2.2 Split Partitioning (Zero-Leakage Policy)

| Split | Included Recording Sessions & Subjects | Total Examples | Percentage | Leakage Safeguard |
|---|---|---|---|---|
| **Train** | `session-multimodal-01`, `session-multimodal-02`, `subject_p02`, `subject_p04`, `subject_p05` | **180** | 50.0% | Completely disjoint recording sessions & participants |
| **Validation** | `session-multimodal-03`, `subject_p03`, `subject_p06` | **116** | 32.2% | Dedicated independent session and subjects |
| **Test** (Held-Out) | `session-multimodal-04`, `subject_p01` | **64** | 17.8% | **Completely unseen 3.33s recording & unseen subject** |

---

## 3. Label Taxonomy and Target Variables

Each multimodal observation is labelled with targets directly grounded in assistive navigation requirements and aligned with `hazard_policy_v2.json`:

1. **Hazard Scenario** (8 discrete classes):
   - `0: ENVIRONMENT_INFO`: General ambient scene, clear forward walking path.
   - `1: VEHICLE_APPROACHING`: Rapidly approaching vehicle within or near travel corridor.
   - `2: VEHICLE_CROSSING_PATH`: Lateral vehicle movement across user's walking path.
   - `3: PEDESTRIAN_IN_PATH`: Person directly in forward trajectory at close range.
   - `4: PATH_OBSTRUCTION`: Physical barrier, construction sign, or furniture blocking path.
   - `5: TERRAIN_DROP_AHEAD`: Impending stairs, curb, or downward drop.
   - `6: FIRE_HAZARD`: Active fire, open flame, or dense smoke detected.
   - `7: LOW_CONFIDENCE`: Unverified or low-signal perception state.

2. **Continuous Hazard Priority** ($[0.0, 1.0]$):
   - Calibrated continuous urgency score where $0.0 = \text{completely safe}$ and $1.0 = \text{immediate imminent collision}$.
   - Computed from composite multi-factor scoring (base risk, proximity, looming rate, corridor alignment).

3. **Discrete Alert Tier** (4 classes):
   - `0: none` (Priority $< 0.30$)
   - `1: informational` ($0.30 \le \text{Priority} < 0.50$)
   - `2: caution` ($0.50 \le \text{Priority} < 0.72$)
   - `3: urgent` ($\text{Priority} \ge 0.72$)

---

## 4. Missing Modality Handling and Masking

To ensure the Transformer is resilient to real-world assistive hardware failures (such as camera occlusion in low light, audio microphone mute/silence, or hands out of camera view), the dataset contains explicit modality masking:
- Full multimodal ($V+A+G$): `mask = [True, True, True]` (52% of dataset)
- Audio masked (silent ambient acoustic environment): `mask = [True, False, True]` (16% of dataset)
- Vision masked (severe visual occlusion / darkness): `mask = [False, True, True]` (16% of dataset)
- Gesture masked (hands resting / out of view): `mask = [True, True, False]` (16% of dataset)

In all masked cases, the unobserved modality feature is strictly set to $\vec{0}$, and the Transformer's attention key padding mask suppresses attention to unobserved tokens.

---

## 5. Storage and File Format

Each feature sample is stored as a compressed `.npz` file in `datasets/v2_fusion/features/` with fields:
- `vision`: float32 array $[256]$
- `audio`: float32 array $[2048]$
- `gesture`: float32 array $[128]$
- `mask`: boolean array $[3]$
- `timestamp`: float32 scalar (seconds)

Manifest `aligned_manifest_v2.jsonl` tracks metadata, scenario indices, priority targets, alert tiers, and full provenance strings for every sample.
