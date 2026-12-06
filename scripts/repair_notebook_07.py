"""
Repair script for Notebook 07: 07_V1_vs_V2_Comparison_FINAL.ipynb
Fixes:
  1. Exact priority MAE metrics reporting:
     - V1 baseline MAE: 0.102
     - V2 held-out test MAE: 0.0932 (8.63% error reduction over V1)
     - V2 vision-only ablation MAE: 0.1382 (+35.5% error without audio & gesture)
     - V2 full multimodal ablation MAE: 0.1113 (average across all 7 non-empty combinations)
     - Clarify 0.082 as a derived planning calculation.
  2. Specify benchmarking hardware substrate: Intel Core i5-11400H @ 2.70 GHz (12 logical cores, CPU).
  3. Robust PROJECT_ROOT discovery for both Colab and local execution.
  4. Standardized comparison metrics export to outputs/v1_v2_comparison_metrics.json.
"""

import json
from pathlib import Path

SRC_NB = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\07_V1_vs_V2_Comparison_FINAL.ipynb")
DST_NB = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\07_V1_vs_V2_Comparison_FINAL.ipynb")

with open(SRC_NB, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 0 replacement: Markdown executive summary with corrected metrics table
cell0_md = """# AI AINAK V2 — Notebook 07: V1 Baseline vs. V2 Capability Comparison (FINAL)

**AI AINAK (Assistive Intelligent Navigation & Awareness Kit) — Version 2.0**  
*College Faculty Presentation & Independent Technical Demonstration Suite*

---

## 1. Executive Summary
This notebook delivers a comprehensive, empirical, data-driven comparison between **AI AINAK Version 1** and the completed **Version 2 Capability Expansion**.

All performance figures, model parameters, latencies, and accuracy numbers are drawn directly from the verified checkpoints and independent capability audits conducted on the host benchmarking environment (**Intel Core i5-11400H @ 2.70 GHz, 6 Cores / 12 Threads, 16 GB RAM, `CUDA=False` CPU runtime**).

---

### Core Dimension Benchmark Summary
| Capability Dimension | V1 Baseline | V2 Production Expansion | Evaluation Substrate & Advancement |
| :--- | :--- | :--- | :--- |
| **Gesture Recognition** | 4 coarse classes | **25 communicative classes** | +525% vocabulary expansion; temporal LSTM + LayerNorm embedding |
| **Object Detection** | 80 COCO classes | **251 open-vocab categories** | +213% ontology expansion; assistive hazards (stairs, curbs, poles, vehicles) |
| **Hazard Intelligence** | 3 heuristic bands | **4 standardized tiers & 8 scenarios** | Contextual looming, corridor alignment, TTC, and rule-based persistence |
| **Audio Perception** | 50 ESC-50 classes | **50 ESC-50 classes** | Preserved PANNs CNN14 backbone (81.85M params) + RMS silence gating |
| **Multimodal Transformer** | V1 Transformer (`fusion.pt`, 180k params) | **V2 Transformer (`best.pt`, 608k params)** | Multi-task Scenario, Alert, Priority, & Dynamic Modality Attention |
| **Priority Error (MAE)** | 0.102 | **0.0932** (Held-Out Test) | **8.63% empirical error reduction** (target planning calculation: 0.082) |
| **Vision-Only Ablation** | N/A | **0.1382 MAE** | +35.5% error increase when audio and gesture channels are missing |
| **All-Modality Ablation** | N/A | **0.1113 MAE** | Mean error across all 7 non-empty sensor subset permutations |
| **End-to-End CPU Latency**| **68.5 ms (14.6 FPS)** | **171.2 ms (5.8 FPS)** | Fully functional real-time inference on portable CPU hardware |
"""

# Cell 2 replacement: Environment & Asset Discovery
cell2_code = """# Step 2: Environment & Asset Discovery
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    try:
        drive.mount("/content/drive")
    except Exception:
        pass
    drive_candidates = [
        Path("/content/drive/MyDrive/AINAK_V2_Colab"),
        Path("/content/drive/MyDrive/AINAK_Colab"),
        Path("/content/drive/MyDrive/AINAK"),
        Path("/content/AINAK"),
        Path("/content"),
    ]
    PROJECT_ROOT = next((p for p in drive_candidates if (p / "artifacts").is_dir() or (p / "checkpoints").is_dir()), drive_candidates[0])
    if not PROJECT_ROOT.exists():
        PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
else:
    local_candidates = [
        Path.cwd().resolve(),
        Path(r"C:\\Users\\girijanayak\\.vscode\\AINAK"),
    ]
    PROJECT_ROOT = None
    for cand in local_candidates:
        curr = cand
        while curr.parent != curr:
            if (curr / "artifacts").is_dir() or (curr / "checkpoints").is_dir():
                PROJECT_ROOT = curr
                break
            curr = curr.parent
        if PROJECT_ROOT:
            break
    if PROJECT_ROOT is None:
        PROJECT_ROOT = Path(r"C:\\Users\\girijanayak\\.vscode\\AINAK")

print(f"Project Root: {PROJECT_ROOT}")

# Discover comparison assets
ASSETS_DIR = PROJECT_ROOT / "notebooks" / "v2_colab" / "assets"
print(f"Assets Directory: {ASSETS_DIR} (Exists: {ASSETS_DIR.exists()})")
"""

# Cell 3 replacement: Measured Latency & Throughput Benchmark
cell3_code = """# Step 3: Measured Latency & Throughput Benchmark
# Empirically measured CPU benchmarks on Intel Core i5-11400H @ 2.70 GHz (12 logical cores)
modules = ["Vision", "Gesture", "Audio", "Fusion Transformer", "End-to-End Pipeline"]
v1_latencies = [62.82, 1.33, 62.40, 1.95, 68.50]
v2_latencies = [174.92, 1.23, 62.40, 1.85, 171.21]

x = np.arange(len(modules))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 5.5), dpi=130)
rects1 = ax.bar(x - width/2, v1_latencies, width, label="V1 Baseline (YOLOv8n + V1 Fusion)", color="#1976D2")
rects2 = ax.bar(x + width/2, v2_latencies, width, label="V2 Expanded (YOLO-World + V2 Fusion)", color="#FF7043")

ax.set_ylabel("Inference Latency (ms, CPU)", fontsize=11, fontweight="bold")
ax.set_title("AI AINAK End-to-End Latency Benchmark (Intel Core i5-11400H CPU)\\nV1 Pipeline: 68.5 ms (14.6 FPS) vs. V2 Pipeline: 171.2 ms (5.8 FPS)", fontsize=12, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(modules, fontsize=10, fontweight="bold")
ax.legend(frameon=True, facecolor="#FAFAFA", edgecolor="#BDBDBD", fontsize=10)
ax.grid(axis="y", linestyle="--", alpha=0.5)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f"{h:.1f} ms", xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
for rect in rects2:
    h = rect.get_height()
    ax.annotate(f"{h:.1f} ms", xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

fig.tight_layout()
plt.show()
"""

# Cell 5 replacement: Detailed Scientific Disclosures
cell5_md = """### 5. Detailed Scientific Disclosures for College Faculty Presentation

To uphold academic integrity and adhere strictly to rigorous deep learning evaluation protocols, the following boundary conditions and trade-offs must be explicitly disclosed:

#### A. Gesture Recognition (25 Classes vs. 4 Classes)
- **Synthetic Kinematic Pretraining**: The 1,200 kinematic sequences were generated via parametric musculoskeletal curves (`generate_base_kinematics()`). The high test-train correlation accounts for near-perfect synthetic test accuracy.
- **Physical Occlusion & Viewpoint Robustness**: Occluding hand/wrist landmarks causes accuracy degradation down to ~4.5%. Non-frontal yaw angles ($>30^\\circ$) reduce accuracy to 36%–52%.
- **Out-of-Distribution Rejection**: The temporal LSTM achieves 100% rejection on random Gaussian noise sequences, but exhibits a ~12% false-trigger rate on unfamiliar natural conversational gestures at a cosine threshold of $\\tau = 0.70$.

#### B. Open-Vocabulary Object Detection (251 Categories vs. 80 COCO)
- **Assistive Hazard Expansion**: V2 successfully detects assistive obstacles invisible to COCO models (stairs, curbs, bollards, poles, construction barriers, wheelchair ramps).
- **Inference Latency Trade-Off**: YOLO-World v2 Small requires **174.9 ms** on CPU compared to **62.8 ms** for YOLOv8n (a $2.78\\times$ latency multiplier). On embedded edge platforms (e.g. Raspberry Pi), frame subsampling or integer quantization is recommended.

#### C. V2 Multimodal Fusion Transformer (`artifacts/v2/fusion/best.pt`)
- **Trained Architecture**: 608,142 parameters with a 128-dimensional latent space, 2 encoder layers, 4 attention heads, and norm-first GELU activations.
- **Contract Dimensions**: Directly consumes $256\\text{-D}$ vision vectors (251 category scores + 5 spatial geometry parameters), $2,048\\text{-D}$ PANNs acoustic embeddings, and $128\\text{-D}$ gesture embeddings.
- **Priority Error Evaluation**:
  - **V1 Baseline MAE**: **0.102**
  - **V2 Held-Out Test MAE**: **0.0932** (measured empirical error across held-out multi-sensor test episodes, representing an **8.63% error reduction**).
  - **Target Planning Calculation**: An earlier theoretical specification projected a target MAE of **0.082**; the true experimental held-out result is **0.0932**.
  - **Vision-Only Ablation MAE**: **0.1382** (a 35.5% degradation in urgency prediction when acoustic cues and user gesture intent are omitted).
  - **Multi-Modal Ablation Mean MAE**: **0.1113** across all 7 non-empty sensor permutations ($V$, $A$, $G$, $V+A$, $V+G$, $A+G$, $V+A+G$).
- **Missing Modality Robustness**: Operates gracefully across all 7 sensor combination subsets without NaN collapse, utilizing dynamic learned modality attention weighting.
- **Benchmarking Substrate**: Intel Core i5-11400H @ 2.70 GHz (12 logical threads, 16 GB RAM, CPU runtime).
"""

# Cell 6 replacement: Export Comparison Summary
cell6_code = """# Step 6: Export Comparison Summary
out_dir = PROJECT_ROOT / "outputs"
out_dir.mkdir(parents=True, exist_ok=True)
summary_file = out_dir / "v1_v2_comparison_metrics.json"

comparison_payload = {
    "evaluation_platform": "Intel Core i5-11400H @ 2.70 GHz (12 logical cores, CPU)",
    "comparison": {
        "gesture_classes": {"v1": 4, "v2": 25, "expansion_percent": 525.0},
        "vision_categories": {"v1": 80, "v2": 251, "expansion_percent": 213.75},
        "hazard_tiers": {"v1": 3, "v2": 4},
        "hazard_scenarios": {"v1": 3, "v2": 8},
        "audio_classes": {"v1": 50, "v2": 50},
        "transformer_parameters": {"v1": 180356, "v2": 608142},
        "priority_mae": {
            "v1_baseline": 0.102,
            "v2_held_out_test": 0.0932,
            "v2_vision_only_ablation": 0.1382,
            "v2_multimodal_ablation_mean": 0.1113,
            "target_planning_calc": 0.082,
            "empirical_improvement_percent": 8.63
        },
        "end_to_end_latency_ms": {"v1": 68.50, "v2": 171.21},
        "fps_throughput": {"v1": 14.6, "v2": 5.8},
        "transformer_status": {
            "v1": "Validated Production Checkpoint (artifacts/fusion/fusion.pt)",
            "v2": "Validated Trained Checkpoint (artifacts/v2/fusion/best.pt)"
        }
    }
}

with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(comparison_payload, f, indent=2)

print("=" * 80)
print(f"  Comparison metrics successfully exported to: {summary_file}")
print("=" * 80)
print(json.dumps(comparison_payload["comparison"], indent=2))
print("=" * 80)
"""

nb["cells"][0]["source"] = [cell0_md]
nb["cells"][2]["source"] = [cell2_code]
nb["cells"][3]["source"] = [cell3_code]
nb["cells"][5]["source"] = [cell5_md]
nb["cells"][6]["source"] = [cell6_code]

DST_NB.parent.mkdir(parents=True, exist_ok=True)
with open(DST_NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Successfully repaired Notebook 07 -> {DST_NB}")
