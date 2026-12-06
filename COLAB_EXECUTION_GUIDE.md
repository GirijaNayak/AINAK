# AI AINAK V2 — Google Colab Complete Execution & Demonstration Guide

**Project**: AI AINAK (Assistive Intelligent Navigation & Awareness Kit) — Version 2.0  
**Target Environment**: Google Colab (Standard Free Tier or Colab Pro)  
**Primary Bundle**: `ainak_v2_colab_starter_bundle_v2.zip` (330.50 MB)  
**Notebook Directory**: `notebooks/v2_colab/final_verified/`  
**Audience**: Project Author, Faculty Evaluators & Viva Voce Examiners  

---

## 1. Quick-Start Overview (5-Minute Setup)

Follow these steps to set up and demonstrate the complete AI AINAK V2 system in Google Colab:

```
[Step 1: Upload Bundle] ────> [Step 2: Run Notebook 00] ────> [Step 3: Run Modules 01-05] ────> [Step 4: Live Demo 06 & Comparison 07]
 Upload starter bundle v2      Mount Drive & extract assets     Demonstrate individual branches     Present synchronized dual-pipeline
 to Google Drive               Verify 8 checkpoints             (Gesture, Vision, Audio, Hazard)     and empirical V1 vs V2 benchmarks
```

---

## 2. Step 1: Uploading the Starter Bundle to Google Drive

1. Open your web browser and navigate to [Google Drive](https://drive.google.com).
2. In the root of **My Drive**, create a new folder named:
   ```
   AINAK_V2_Colab
   ```
3. Locate the verified starter bundle on your local machine:
   `C:\Users\girijanayak\.vscode\AINAK\ainak_v2_colab_starter_bundle_v2.zip` (or `outputs/ainak_v2_colab_starter_bundle_v2.zip`)
4. Drag and drop `ainak_v2_colab_starter_bundle_v2.zip` directly into the `AINAK_V2_Colab` folder on Google Drive.
5. *(Optional)* You may extract the ZIP file directly inside Google Drive, or let **Notebook 00** automatically detect and extract the ZIP archive during its first run.

---

## 3. Step 2: Opening and Executing Notebook 00 (Preflight & Setup)

1. Open [Google Colab](https://colab.research.google.com).
2. Click **Upload** and upload `notebooks/v2_colab/final_verified/00_V2_Setup_and_Preflight_FINAL.ipynb`.
3. Choose your runtime:
   - Click **Runtime** $\to$ **Change runtime type**.
   - **Recommended**: Select **T4 GPU** (or Standard **CPU** for free-tier).
4. Run all cells in Notebook 00:
   - **Cell 1**: Installs necessary packages (`ultralytics`, `mediapipe`, `soundfile`, `panns-inference`, etc.).
   - **Cell 2**: Connects to Google Drive (`/content/drive/MyDrive/AINAK_V2_Colab`). When prompted, click **Connect to Google Drive** and authorize the session.
   - **Cell 3–7**: Automatically extracts `ainak_v2_colab_starter_bundle_v2.zip` (if not already extracted).
   - **Cell 8**: Computes SHA-256 digests for all 8 core checkpoints and verifies cryptographic parity.
   - **Cell 9**: Renders the complete **Preflight Audit Scorecard** confirming 100% readiness.

---

## 4. Recommended Demonstration Sequence for Faculty Viva

For a smooth, professional faculty demonstration, open and execute the notebooks in numerical order:

### Part A: Individual Perception Branches (Modules 01 to 04)

1. **`01_V2_Expanded_Gesture_Recognition_FINAL.ipynb`**
   - **Faculty Highlight**: Demonstrates the expansion from 4 coarse gestures in V1 to **25 communicative classes** in V2.
   - **Key Cell**: Cell 6 & 7 show live classification on 24-frame temporal sequences and verify the normalized **128-D LayerNorm latent embedding** fed to the Transformer.

2. **`02_V2_Expanded_Object_Detection_FINAL.ipynb`**
   - **Faculty Highlight**: Demonstrates **251 open-vocabulary assistive classes** detected by YOLO-World V2 Small (curbs, stairs, construction barriers, poles).
   - **Key Cell**: Cell 5 renders bounding boxes; Cell 7 constructs the exact **256-D vision representation vector** combining class logits and spatial geometry.

3. **`03_V2_Contextual_Hazard_Detection_FINAL.ipynb`**
   - **Faculty Highlight**: Explains how AINAK moves beyond raw object detection to **contextual hazard intelligence**.
   - **Key Cell**: Cell 4 demonstrates the 4 standardized hazard severity tiers (**CRITICAL**, **WARNING**, **CAUTION**, **INFO**) and 8 collision scenarios using looming rate, central corridor alignment, and time-to-collision (TTC).

4. **`04_V2_Audio_Module_FINAL.ipynb`**
   - **Faculty Highlight**: Explains how the acoustic environment is modeled using PANNs CNN14 (81.85M parameters) and 50 ESC-50 classes.
   - **Key Cell**: Cell 4 & 5 demonstrate raw waveform processing, live spectrogram generation, and the canonical **silence gate ($\text{RMS} < 10^{-5}$)** suppressing background noise.

---

### Part B: Multimodal Fusion & System Demonstration (Modules 05 to 07)

5. **`05_V2_Transformer_and_Multimodal_Fusion_FINAL.ipynb`**
   - **Faculty Highlight**: The core machine learning contribution — the **V2 Multimodal Fusion Transformer** (`best.pt`, 608k parameters).
   - **Key Cell**: Cell 6 & 7 execute multi-task forward passes across consecutive 4-frame episodes and demonstrate resilience across all **7 non-empty sensor permutations** without NaN collapse.

6. **`06_V2_Complete_AINAK_Demonstration_FINAL.ipynb`**
   - **Faculty Highlight**: The crowning project demonstration! Runs the synchronized dual-pipeline on recorded egocentric video and audio.
   - **Key Cell**: Cell 2 renders the embedded HTML5 video player; Cell 4 executes the step-by-step walkthrough across milestone frames; Cell 5 renders the **Quad-Panel Presentation Dashboard**; Cell 6 generates live **spoken assistive audio announcements**.

7. **`07_V1_vs_V2_Comparison_FINAL.ipynb`**
   - **Faculty Highlight**: Quantitative academic defense and empirical benchmark comparison.
   - **Key Cell**: Cell 3 renders the comparative CPU latency bar chart; Cell 5 presents the scientific disclosures and ablation analysis (test MAE = 0.0932 vs baseline MAE = 0.102).

---

## 5. Faculty Viva Talking Points & Defense Tips

When presenting each notebook to faculty members or external examiners:

1. **Why was YOLO-World selected over YOLOv8 for Vision?**
   - *Answer*: YOLOv8 is restricted to the 80 fixed COCO categories, completely missing critical navigation hazards like stairs, curbs, drop-offs, and construction poles. YOLO-World enables zero-shot text-prompted grounding over an expanded 251-class assistive ontology while maintaining real-time edge feasibility.

2. **How is temporal gesture dynamics handled?**
   - *Answer*: Unlike static hand pose classifiers, `GestureTemporalNet` consumes a sliding 24-frame temporal window ($800\text{ ms}$ at 30 FPS) of 33 normalized MediaPipe landmarks through a 2-layer stacked bidirectional LSTM, emitting a 128-D normalized embedding vector.

3. **Why use a Multimodal Transformer instead of simple feature concatenation?**
   - *Answer*: Simple concatenation fails when sensors fail, disconnect, or experience occlusion. The Transformer's cross-attention mechanisms dynamically modulate attention weights based on sensor reliability and temporal context, ensuring robust predictions even under single- or dual-sensor dropout.

4. **What is the significance of the 0.0932 Priority MAE?**
   - *Answer*: It represents an 8.63% empirical error reduction over the V1 baseline in continuous hazard urgency estimation on held-out multi-sensor test episodes. When audio and gestures are ablated, error spikes to 0.1382 (+35.5%), mathematically proving the necessity of multimodal fusion.

---

## 6. Colab Runtime Troubleshooting

- **Google Drive Disconnects**: If Colab disconnects due to inactivity, re-run Cell 2 in Notebook 00 to remount Drive (`drive.mount('/content/drive')`).
- **Free-Tier GPU Limit Reached**: All 8 notebooks are fully CPU-compatible! Switch to standard CPU runtime; execution of Notebook 06 takes ~38 seconds on CPU.
- **Audio Widget Not Playing**: If your browser blocks autoplay, click the play button on the embedded audio widget in Notebook 06 Cell 6, or listen to the saved `alert_speech.wav` file in `outputs/complete_demo_v2/`.
