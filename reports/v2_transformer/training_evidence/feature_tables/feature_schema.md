# AI AINAK V2 — Feature Schema and Dimensionality Table

| Modality | Origin Model | Raw Feature Kind | Encoded Dimension | Preprocessing | Normalization |
|---|---|---|---|---|---|
| **Vision V2** | YOLO-World v2 Small (`artifacts/v2/vision/best.pt`) | Multi-category max confidence distribution (251-D) + Top detection spatial geometry $[c_x, c_y, \text{area}, \text{corridor}, \text{conf}]$ (5-D) | **256-D** (float32) | Image resize, box normalization, walking corridor proximity scoring | $[0.0, 1.0]$ |
| **Audio** | PANNs CNN14 (`artifacts/audio/Cnn14_mAP=0.431.pth`) | Dense latent acoustic embedding from global pooling layer | **2,048-D** (float32) | Resample to 32 kHz mono, silence RMS verification ($\ge 1\times 10^{-5}$) | $[-1.0, 1.0]$ amplitude |
| **Gesture V2** | GestureTemporalNet (`artifacts/v2/gesture/best.pt`) | LayerNorm latent state $e = \text{LayerNorm}(h^{(2)}_T)$ from top LSTM layer | **128-D** (float32) | 24 frames of 33 BlazePose 3D coordinates ($33 \times 4 = 132\text{-D}$) | Hip-centered, shoulder-span scaled |
| **Fusion Latent** | `V2MultimodalTransformer` | Latent cross-modal contextual token representations | **128-D** (float32) | Separate linear projections + LayerNorm + GELU + learned modality embedding | LayerNorm(128) |
