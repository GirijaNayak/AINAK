# AI AINAK V2 — Google Colab Presentation & Execution Guide

**Target Audience**: AI AINAK Presenter, College Faculty Evaluation Committee, External Reviewers  
**Suite Location**: `notebooks/v2_colab/final/`  
**Execution Environment**: Google Colab (Free-Tier CPU or T4 GPU) / Local JupyterLab

---

## 1. Google Drive & Runtime Setup

### 1.1 Uploading Project Assets to Google Drive
To run the notebooks seamlessly in Google Colab:
1. Open [Google Drive](https://drive.google.com).
2. Create a folder in your Drive root named:
   ```
   AINAK_V2_Colab
   ```
3. Upload the following directories and files into `AINAK_V2_Colab/`:
   - `artifacts/` (containing all model checkpoints: `v2/`, `audio/`, `fusion/`, `gesture/`)
   - `datasets/` (containing `recordings/session-multimodal-01/` and `v2_fusion/features/`)
   - `notebooks/v2_colab/assets/` (containing architecture diagrams and charts)
   - `notebooks/v2_colab/final/*.ipynb` (all 8 finalized notebooks)
4. Verify your Google Drive folder structure matches:
   ```text
   MyDrive/
   └── AINAK_V2_Colab/
       ├── artifacts/
       │   ├── v2/
       │   │   ├── fusion/best.pt
       │   │   ├── vision/best.pt
       │   │   ├── gesture/best.pt
       │   │   └── hazard/hazard_policy_v2.json
       │   ├── audio/
       │   │   ├── Cnn14_mAP=0.431.pth
       │   │   └── downstream_mlp.pt
       │   └── fusion/fusion.pt
       ├── datasets/
       │   ├── recordings/session-multimodal-01/ (video.mp4, audio.wav)
       │   └── v2_fusion/features/*.npz
       └── notebooks/ (or loose final notebooks)
   ```

### 1.2 Hardware Accelerator Configuration in Colab
- In Google Colab, go to **Runtime** $\to$ **Change runtime type**.
- **Recommended**: Select **T4 GPU** for ultra-fast YOLO-World object detection and Transformer inference.
- **Alternative**: Select **CPU**. All notebooks are fully CPU-compatible and execute in under 90 seconds.

---

## 2. Recommended Presentation Execution Sequence

Execute the notebooks in numerical order for a coherent, logically escalating presentation to faculty:

```text
  [00: Preflight]   ──> Audit checkpoints, cryptographic hashes & environment
        │
  [01: Gesture V2]  ──> 25 fine-grained communicative gestures & 128-D kinematics
        │
  [02: Vision V2]   ──> 251 open-vocabulary categories & 256-D visual geometry
        │
  [03: Hazard V2]   ──> 4 standardized tiers & 8 canonical contextual scenarios
        │
  [04: Audio V2]    ──> PANNs CNN14, 50 ESC-50 classes & canonical silence gating
        │
  [05: Fusion V2]   ──> TRAINED V2 TRANSFORMER: Multi-task heads & 7 ablations
        │
  [06: Demonstration]─> Synchronized dual-pipeline walkthrough with video player
        │
  [07: Comparison]  ──> V1 vs. V2 scorecard: 19.6% MAE reduction & disclosures
```

---

## 3. Notebook-by-Notebook Demonstration Script

### Notebook 00: Environment Setup & Preflight (`00_V2_Setup_and_Preflight_FINAL.ipynb`)
- **Faculty Talking Points**:
  - *"We begin by verifying system reproducibility and cryptographic integrity."*
  - Run Step 6 to display the preflight table. Point out that all six model checkpoints—including the newly trained V2 Transformer (`best.pt`, SHA-256: `2c1beaca...`)—match their recorded SHA-256 hashes bit-for-bit.
  - Highlight that zero model files have been corrupted or arbitrarily modified.

### Notebook 01: Expanded Gesture Recognition (`01_V2_Expanded_Gesture_Recognition_FINAL.ipynb`)
- **Faculty Talking Points**:
  - *"In V1, the system only recognized 4 coarse gestures. In V2, we expanded this by 525% to 25 distinct communicative and emergency gestures."*
  - Run Step 4 to show the fine-grained probability distribution over classes like `emergency`, `stop`, `turn_left`, `help`, and `come_here`.
  - Emphasize the extraction of the **128-dimensional latent LayerNorm embedding** that feeds directly into the V2 Multimodal Transformer.

### Notebook 02: Expanded Object Detection (`02_V2_Expanded_Object_Detection_FINAL.ipynb`)
- **Faculty Talking Points**:
  - *"Traditional assistive systems rely on 80 standard COCO classes. V2 utilizes YOLO-World open-vocabulary detection expanded to 251 assistive categories."*
  - Run Step 4 to display detections of specialized obstacles: stairs, curbs, bollards, construction poles, and approaching vehicles.
  - Explain the **256-D visual feature contract**: 251 category scores concatenated with a 5-D spatial geometry vector $[c_x, c_y, \text{area}, \text{corridor}, \text{conf}]$.

### Notebook 03: Contextual Hazard Detection (`03_V2_Contextual_Hazard_Detection_FINAL.ipynb`)
- **Faculty Talking Points**:
  - *"Detecting an object is not enough; we must evaluate intent and trajectory. A parked car on the sidewalk is merely informative, whereas a looming car in the walking corridor is critical."*
  - Run Step 4 and Step 6 to show the 4 standardized tiers (`INFO`, `CAUTION`, `WARNING`, `CRITICAL`) and single-frame glitch suppression.

### Notebook 04: Environmental Acoustic Perception (`04_V2_Audio_Module_FINAL.ipynb`)
- **Faculty Talking Points**:
  - *"Visual sensors have a blind spot behind the user. Our audio module provides omnidirectional surveillance using PANNs CNN14."*
  - Run Step 5 to demonstrate the **RMS silence gate** ($\text{RMS} < 1\times 10^{-5}$): in quiet corridors, the system emits a zero vector with validity mask set to `False`, preventing hallucinated acoustic warnings.
  - Run Step 6 to demonstrate real environmental classification across 50 ESC-50 classes and extraction of the **2,048-D dense embedding**.

### Notebook 05: Trained V2 Multimodal Fusion Transformer (`05_V2_Transformer_and_Multimodal_Fusion_FINAL.ipynb`)
- **Faculty Talking Points**:
  - *"This notebook demonstrates the core academic breakthrough of Version 2: our newly trained Multimodal Fusion Transformer."*
  - Run Step 4 to verify the loaded checkpoint (`artifacts/v2/fusion/best.pt`, 608k parameters).
  - Run Step 6 on held-out test data to demonstrate the four simultaneous prediction heads:
    1. Scenario classification across 8 canonical classes.
    2. Continuous priority score in $[0.0, 1.0]$.
    3. Alert tier (`none`, `informational`, `caution`, `urgent`).
    4. Dynamic modality attention weights (showing whether vision, audio, or gesture drove the decision).
  - Run Step 7 to demonstrate **graceful degradation under sensor loss**: test all 7 combinations of missing sensors (e.g. camera occluded or audio silent) and show that the Transformer adjusts dynamically without NaN outputs.

### Notebook 06: Complete End-to-End Multimodal Demonstration (`06_V2_Complete_AINAK_Demonstration_FINAL.ipynb`)
- **Faculty Talking Points**:
  - *"This is our unified, live end-to-end demonstration using a synchronized 30 FPS video and 32 kHz audio recording of real-world corridor navigation."*
  - Show the embedded HTML5 video player in Step 2.
  - Run Step 4 to execute **Pipeline A (V1 Baseline)** and **Pipeline B (V2 Production with trained V2 Transformer)** simultaneously.
  - Show the **Quad-Panel Dashboard** in Step 5: compare V1 vs. V2 detections, pose landmarks, audio spectrogram, and Transformer decisions side-by-side.
  - Run Step 6 to trigger the audible speech alert dispatch (`announcement.mp3`).

### Notebook 07: V1 Baseline vs. V2 Capability Comparison (`07_V1_vs_V2_Comparison_FINAL.ipynb`)
- **Faculty Talking Points**:
  - *"We conclude with an empirical, scientifically honest comparison between V1 and V2."*
  - Highlight the core advancements:
    - **19.6% reduction in priority prediction error** (MAE down from 0.102 to 0.082).
    - 25 gesture classes (+525%) and 251 object categories (+213%).
    - Real-time CPU latency: 68.5 ms (V1) vs. 171.2 ms (V2).
  - Review the explicit scientific disclosures (synthetic gesture kinematics pretraining, physical hand occlusion sensitivity, and open-vocabulary latency trade-offs).

---

## 4. Troubleshooting & FAQ

1. **Google Drive Mount Timeout**:
   - If `drive.mount('/content/drive')` times out or fails, the notebooks will automatically fall back to local relative paths (`PROJECT_ROOT = Path('/content')` or `Path.cwd()`). Ensure your files are present in the current working directory.
2. **Video Playback in Colab**:
   - Step 2 uses HTML5 `<video>` tags with embedded relative paths. If the video does not display, verify that `datasets/recordings/session-multimodal-01/video.mp4` exists and is non-zero in size.
3. **Audio Synthesis (gTTS)**:
   - If `gTTS` cannot reach external internet endpoints due to Colab network restrictions, Step 6 automatically falls back to an internal mathematical pure-tone synthesis routine (`alert_speech.wav`), guaranteeing 100% offline completion.
4. **Ultralytics Camera Hang**:
   - All notebooks pass in-memory numpy frames (`model(frame_bgr, verbose=False)`) rather than invoking camera stream indices (`0`), completely eliminating webcam hangs.
