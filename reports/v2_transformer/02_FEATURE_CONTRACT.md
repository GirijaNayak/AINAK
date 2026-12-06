# AI AINAK V2 — Modality Feature Contracts Report

**Date & Time**: 2026-11-15T20:16:05+05:30  
**Status**: Verified via Real Checkpoint Execution and Forward Passes  
**Target Architecture**: AI AINAK Version 2 Multimodal Fusion Transformer

---

## 1. Executive Summary

This report establishes and mathematically formalizes the exact feature contracts for the three perceptual branches feeding the new AI AINAK Version 2 Multimodal Fusion Transformer:
1. **Vision V2**: YOLO-World v2 Small with 251-category assistive vocabulary and spatial-contextual geometry (256-D).
2. **Audio**: PANNs CNN14 dense acoustic embedding backbone (2,048-D).
3. **Gesture V2**: GestureTemporalNet 2-layer LSTM kinematic embedding (128-D).

Every dimension, tensor shape, normalization rule, and timestamp association has been validated against real model checkpoints and runtime outputs.

---

## 2. Modality Feature Specification Table

| Modality | Source Model Checkpoint | Actual Feature Representation | Dimension | Preprocessing & Normalization | Temporal Association / Sampling |
|---|---|---|---|---|---|
| **Vision V2** | `artifacts/v2/vision/best.pt` (YOLO-World v2 Small) | Multi-category confidence distribution (251-D) + Top-detection spatial geometry: $[c_x, c_y, \text{area}, \text{corridor}, \text{conf}]$ (5-D) | **256-D** (float32) | Frame resize $(1080 \times 810 \to \text{YOLO})$, bounding box normalization $[0, 1]$, corridor proximity scoring | Frame-level timestamp $t_v$, aggregated over 0.5s sliding window |
| **Audio** | `artifacts/audio/Cnn14_mAP=0.431.pth` (PANNs CNN14) | Dense latent acoustic embedding from global pooling layer | **2,048-D** (float32) | Resample to 32 kHz mono, amplitude clipping $[-1, 1]$, silence verification ($\text{RMS} \ge 1\times 10^{-5}$) | Window-level timestamp $t_a$ (center of 0.5s audio block, 16,000 samples) |
| **Gesture V2** | `artifacts/v2/gesture/best.pt` (GestureTemporalNet) | Latent kinematic state $e = \text{LayerNorm}(h^{(2)}_T)$ from top LSTM layer | **128-D** (float32) | 24 frames of 33 BlazePose 3D landmarks ($33 \times 4 = 132\text{-D}$), centered at hips, scaled by shoulder span, clipped $[-5.0, 5.0]$ | Sequence interval $[t_g - 0.8\text{s}, t_g]$ |

---

## 3. Mathematical Formulation of Feature Contracts

### 3.1 Vision V2 Feature Representation ($D_v = 256$)

Given an RGB frame $I_t \in \mathbb{R}^{H \times W \times 3}$ captured at timestamp $t$:
1. **Detections**: YOLO-World v2 Small outputs $N$ detections $\mathcal{D} = \{(b_i, s_i, c_i)\}_{i=1}^N$, where bounding box $b_i = (x_1, y_1, x_2, y_2)$, confidence $s_i \in [0, 1]$, and class index $c_i \in \{0, \dots, 250\}$.
2. **Semantic Category Distribution ($251\text{-D}$)**:
   $$v_{\text{sem}}[k] = \max_{\{i \mid c_i = k\}} s_i \quad \text{for } k \in \{0, \dots, 250\}$$
   (Defaults to $0.0$ if class $k$ is undetected in frame $I_t$).
3. **Spatial Hazard Geometry ($5\text{-D}$)**:
   For the detection $i^*$ with highest priority/confidence:
   - Normalized horizontal center: $c_x = \frac{x_1 + x_2}{2 W} \in [0, 1]$
   - Normalized vertical center: $c_y = \frac{y_1 + y_2}{2 H} \in [0, 1]$
   - Relative optical area: $A_{\text{rel}} = \frac{(x_2 - x_1)(y_2 - y_1)}{W \cdot H} \in [0, 1]$
   - Central walking corridor alignment factor:
     $$\text{Corridor}(c_x) = \max\left(0.0, 1.0 - \frac{|c_x - 0.5|}{0.4}\right) \in [0, 1]$$
   - Confidence score: $s_{\max} = s_{i^*} \in [0, 1]$.
4. **Concatenation**:
   $$f_{\text{vision}} = \big[v_{\text{sem}}[0], \dots, v_{\text{sem}}[250], c_x, c_y, A_{\text{rel}}, \text{Corridor}(c_x), s_{\max}\big] \in \mathbb{R}^{256}$$

### 3.2 Audio Feature Representation ($D_a = 2,048$)

Given a continuous audio stream $s(t)$ sampled at $f_s = 32,000\text{ Hz}$:
1. **Windowing**: Slices of $W = 16,000$ samples ($0.5\text{ seconds}$) centered at timestamp $t$.
2. **Validation**: Root Mean Square energy:
   $$\text{RMS} = \sqrt{\frac{1}{W}\sum_{n=1}^W s[n]^2}$$
   If $\text{RMS} < 1 \times 10^{-5}$, the audio slice is classified as ambient silence, emitting a zero vector with modality validity mask set to `False`.
3. **Backbone Inference**: The valid waveform is processed through PANNs CNN14:
   $$f_{\text{audio}} = \text{CNN14}(s_{1:W}) \in \mathbb{R}^{2048}$$
   Representing log-mel spectrogram convolutions followed by 6 convolutional blocks and global average/max pooling.

### 3.3 Gesture V2 Feature Representation ($D_g = 128$)

Given a 24-frame temporal pose sequence $P = (p_1, p_2, \dots, p_{24})$ ending at timestamp $t$:
1. **BlazePose Kinematics**: Each pose $p_\tau \in \mathbb{R}^{33 \times 4}$ consists of 33 body landmarks with 3D normalized coordinates $(x, y, z)$ and visibility score $v$.
2. **Kinematic Normalization**:
   $$p'_\tau = \frac{p_\tau[:, :3] - \mu_{\text{hips}}}{\|\text{shoulder}_L - \text{shoulder}_R\|_2}$$
   Zeroing landmarks where visibility $v < 0.2$ and flattening to $x_\tau \in \mathbb{R}^{132}$.
3. **Temporal Net Encoding**: The normalized tensor $X \in \mathbb{R}^{24 \times 132}$ is passed through GestureTemporalNet:
   $$(h_1, \dots, h_{24}) = \text{LSTM}(X)$$
   $$f_{\text{gesture}} = \text{LayerNorm}(h_{24}^{(2)}) \in \mathbb{R}^{128}$$
   Capturing both static hand/arm postures and multi-frame kinematic trajectories.

---

## 4. Modality Synchronization and Temporal Alignment

At each synchronized fusion observation step $k$:
1. The common observation window is defined with duration $\Delta t = 0.5\text{ s}$.
2. Feature vectors are aligned:
   - $f_{\text{vision}}[k] \in \mathbb{R}^{256}$
   - $f_{\text{audio}}[k] \in \mathbb{R}^{2048}$
   - $f_{\text{gesture}}[k] \in \mathbb{R}^{128}$
3. Associated with a binary validity mask $m[k] \in \{0, 1\}^3$ indicating which modalities observed genuine sensor data in that time window.
4. Relative timestamp $\tau[k] = t_k - t_{\text{start}}$ preserves temporal pacing for positional encodings.
