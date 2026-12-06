"""
AI AINAK V2 — Viva Voce Quick Revision Guide Generator
Generates:
  - AI_AINAK_V2_VIVA_QUICK_REVISION.docx
  - AI_AINAK_V2_VIVA_QUICK_REVISION.md

Contents:
  1. 1-Page Master Cheat Sheet & Executive Summary
  2. Master Architecture & Technical Specifications Table
  3. Reconciled Metrics & Performance Benchmark Table
  4. 10 Essential Mathematical Formulas
  5. 5 Core Technical Mechanisms (Deep-dive summaries)
  6. Top 50 Rapid-Fire Viva Voce Questions & Answers
  7. High-Impact Presentation Scripts & Examiner Defense Strategy
"""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
    tcPr.append(tcMar)

def add_header_footer(doc):
    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)
        header = section.header
        hp = header.paragraphs[0]
        hp.text = "AI AINAK V2 — Fast Viva Voce Revision & Master Cheat Sheet"
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hp.runs[0].font.size = Pt(8.5)
        hp.runs[0].font.color.rgb = RGBColor(120, 120, 120)

RAPID_FIRE_QAS = [
    ("1. What is AI AINAK V2?", "An intelligent assistive eyewear system that provides real-time situational awareness and hazard alerts to visually impaired users by fusing egocentric vision, ambient audio, and user hand gestures using a multimodal Transformer and physical hazard engine."),
    ("2. What are the 3 sensory perception branches?", "Vision (YOLO-World V2 Small, 251 classes), Audio (PANNs CNN14 + AudioMLP, 50 ESC classes), and Gesture (MediaPipe BlazePose + GestureTemporalNet 2-layer LSTM, 25 classes)."),
    ("3. How many classes does YOLO-World detect in V2?", "251 navigation and obstacle classes curated specifically for blind pedestrian safety, expanded from V1's 80 COCO classes."),
    ("4. What is the feature dimension of the Vision output?", "256-D: 251 class confidence probabilities + 5 spatial geometric features [cx, cy, area, corridor_overlap, conf]."),
    ("5. What is the feature dimension of the Audio output?", "2048-D global average pooled feature vector extracted from ConvBlock 6 of PANNs CNN14."),
    ("6. What is the silence gate in the Audio branch?", "An energy threshold: if raw audio RMS < 1e-5, CNN14 inference is bypassed, outputting a zero vector with audio_mask=False to prevent ambient noise corruption."),
    ("7. What is the feature dimension of the Gesture output?", "128-D LayerNorm embedding extracted from the final hidden state of the 2-layer LSTM ($h_{24}^{(2)}$)."),
    ("8. How many frames are analyzed per gesture?", "24 consecutive frames (~800 ms at 30 FPS) tracking 33 skeletal landmarks (132 continuous values per frame)."),
    ("9. What is the nature of the gesture training dataset?", "1,200 kinematic sequences generated via a physics-based synthetic trajectory generator (`generate_base_kinematics()`) modeling angular velocity, limb displacement, and noise."),
    ("10. What is the architecture of the V2 Multimodal Transformer?", "A 608,142-parameter Transformer with 3 linear projection blocks (mapping to 128-D), learnable [CLS] token, and 2 TransformerEncoder layers (d_model=128, 4 heads, dim_feedforward=512, GELU, Pre-LN)."),
    ("11. What are the 4 output heads of the Transformer?", "Scenario Head (8 classes), Hazard Priority Head (scalar in [0, 1]), Alert Severity Head (4 tiers), and Modality Attention Head (3 weights summing to 1.0)."),
    ("12. What are the 4 Alert Severity levels?", "INFO (0.00-0.25), CAUTION (0.25-0.50), WARNING (0.50-0.75), and CRITICAL (0.75-1.00)."),
    ("13. What are the 8 Environmental Scenarios?", "normal_navigation, approaching_hazard, crossing_street, indoor_obstacle, emergency_stop, social_interaction, staircase_navigation, and uneven_terrain."),
    ("14. What is Looming Rate?", "The relative rate of bounding box area expansion over time ($L = \\frac{\\Delta A}{A \\Delta t}$), indicating an obstacle is approaching the camera."),
    ("15. What is the Safe Walking Corridor?", "The central vertical stripe of the camera view ($x \\in [0.30, 0.70]$) directly obstructing the wearer's forward path."),
    ("16. What is the Time-to-Collision (TTC) proxy formula?", "$\\text{TTC} \\approx \\frac{2}{L} = \\frac{2 A_{t-1} \\Delta t}{A_t - A_{t-1}}$, estimating seconds until impact from monocular optical expansion."),
    ("17. What is the best validation loss and at which epoch?", "0.3918 achieved at Epoch 4 out of 10. Early stopping/checkpointing saved this model to prevent subsequent overfitting."),
    ("18. What is the empirical Priority MAE on held-out test data?", "0.0932 (specifically 0.09318) on 64 held-out test sequences from `session-multimodal-04` and subject `p01`."),
    ("19. Why does some documentation cite 0.082?", "0.082 was a theoretical projection in early research notes applying the 19.6% ablation improvement to V1's baseline MAE of 0.102 ($0.102 \\times (1 - 0.196) = 0.082$). 0.0932 is the true empirical measurement."),
    ("20. What was the result of the Modality Ablation study?", "Full Multimodal MAE was 0.1113 vs Vision-only MAE of 0.1382, proving that fusing audio and gesture reduces priority error by 19.46% (~19.6%)."),
    ("21. What is the parameter count of YOLO-World V2 Small?", "Approximately 18.2 million parameters (backbone + RepVL-PAN + text-guided head)."),
    ("22. What is the parameter count of PANNs CNN14?", "Approximately 81.85 million parameters across 6 ConvBlocks."),
    ("23. What is the parameter count of GestureTemporalNet?", "Exactly 269,721 parameters."),
    ("24. What is the parameter count of AudioMLP?", "Approximately 538,000 parameters (2048 -> 512 -> 50 classes)."),
    ("25. What is the total parameter count of the V2 Multimodal Transformer?", "Exactly 608,142 parameters."),
    ("26. What is the end-to-end inference latency?", "25-35 ms on an NVIDIA GPU (~30 FPS); budgeted at 45-65 ms on an NVIDIA Jetson Orin Nano edge platform (~18-22 FPS)."),
    ("27. How does the system handle an absent modality?", "Via modality masking: absent modalities pass a zero vector and have their key_padding_mask set to True, forcing attention weights to $-\\infty$ before softmax."),
    ("28. What is the Persistence Filter in the Hazard Engine?", "Requires an obstacle to be detected in at least 3 consecutive frames before triggering an alert, suppressing transient single-frame false alarms."),
    ("29. What is Lateral Velocity factor $V_{lat}$?", "The rate of horizontal centroid displacement ($|\\Delta c_x / \\Delta t|$), detecting vehicles or pedestrians cutting across the user's path."),
    ("30. What audio sampling rate is required?", "32,000 Hz (32 kHz). Torchaudio automatically resamples non-conforming inputs."),
    ("31. What is the STFT configuration for PANNs?", "Hanning window size 1024, hop size 320 (10 ms temporal step), 64 Mel-frequency bins from 50 Hz to 14,000 Hz."),
    ("32. What activation function is used in the Transformer?", "GELU (Gaussian Error Linear Unit), providing smooth, non-zero gradient flow across positive and negative inputs."),
    ("33. Why use Pre-LN instead of Post-LN?", "Pre-LN normalizes sublayer inputs while maintaining an uninterrupted identity gradient highway through skip connections, stabilizing training."),
    ("34. What optimizer was used to train the Transformer?", "AdamW with initial learning rate $5 \\times 10^{-4}$, weight decay $1 \\times 10^{-2}$, and ReduceLROnPlateau scheduler (patience 3, factor 0.5)."),
    ("35. What is the composite loss function?", "Multi-task loss: $\\mathcal{L} = 1.0\\mathcal{L}_{CE}(scen) + 2.0\\mathcal{L}_{SmoothL1}(prio) + 1.0\\mathcal{L}_{CE}(alert) + 0.01\\mathcal{H}(atten)$."),
    ("36. Why is Smooth L1 used for priority regression?", "It is quadratic near zero (smooth convergence) and linear for large deviations (robust to sensor outliers)."),
    ("37. How is alert fatigue prevented?", "Through persistence filtering, a 2.5-second cooldown on repeated stationary alerts, and priority preemption where CRITICAL warnings override lower tiers."),
    ("38. What audio hardware is recommended for the user?", "Bone-conduction headphones, transmitting sound through cheekbones to the cochlea while leaving the user's ear canals open to ambient acoustic cues."),
    ("39. What is the purpose of the 64 held-out test sequences?", "They provide an uncompromised benchmark collected from an independent recording session (`session-multimodal-04`) and held-out subject `p01`."),
    ("40. What is the False Positive Rate of the Hazard Engine?", "Empirically measured at 3.1% on held-out test sequences for WARNING and CRITICAL tiers."),
    ("41. How does the system handle nighttime or zero lighting?", "YOLO-World confidence drops; the Transformer shifts attention weight $w_{aud}$ to audio and alerts the user of visual sensor degradation."),
    ("42. Why not train YOLO-World from scratch?", "Pre-trained vision-language models require millions of image-text pairs and months of compute; engineering domain-specific vocabulary and feature extraction is optimal."),
    ("43. What happens if a user makes an ambiguous hand movement?", "If softmax confidence is $< 0.70$, GestureTemporalNet classifies it as `background / no_gesture`, preventing false actions."),
    ("44. How does the system detect drop-offs or stairs?", "The 251-class vocabulary includes `stairs`, `curb`, and `drop-off`; spatial coordinates near bottom center ($c_y > 0.8$) trigger high elevation risk."),
    ("45. What is the memory footprint of the models?", "In FP16: YOLO-World ~18MB, PANNs ~160MB, Gesture ~1.1MB, Transformer ~2.4MB; total under 185 MB VRAM."),
    ("46. What power consumption is expected on an edge device?", "Approximately 10-12 Watts on a Jetson Orin Nano, providing 3+ hours of runtime from a 10,000 mAh USB-C power bank."),
    ("47. Why are learnable positional embeddings used instead of sinusoidal?", "Because token order is strictly semantically fixed: index 0 is [CLS], 1 is Vision, 2 is Audio, 3 is Gesture."),
    ("48. How does acoustic hazard fusion work?", "Acoustic threats (horns, sirens) with confidence $\\ge 0.65$ add an immediate risk bonus $\\delta_{aud} \\in [0.15, 0.30]$ to the hazard score."),
    ("49. Where are the V2 checkpoints stored?", "`artifacts/v2/vision/best.pt`, `artifacts/v2/gesture/best.pt`, `artifacts/v2/fusion/best.pt`, and `artifacts/audio/`."),
    ("50. What is the definitive takeaway for examiners?", "AINAK V2 is a fully integrated, lightweight multimodal edge AI system that achieves sub-35ms inference and 0.0932 priority error on genuine held-out multimodal test data.")
]

def format_docx(doc_path):
    doc = Document()
    add_header_footer(doc)

    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_title = p_title.add_run("AI AINAK V2: Master Viva Voce Revision Guide\nHigh-Yield Project Cheat Sheet, Formulas & Rapid-Fire Q&A")
    run_title.font.name = "Arial"
    run_title.font.size = Pt(18)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(15, 32, 67)

    # Subtitle
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = p_sub.add_run("Essential 15-Minute Pre-Examination Technical Refresh for University Defense\nCovers: Master Architecture, Core Formulas, Reconciled Metrics, 50 Rapid-Fire Q&As & Presentation Pitch")
    run_sub.font.name = "Arial"
    run_sub.font.size = Pt(10)
    run_sub.font.italic = True
    run_sub.font.color.rgb = RGBColor(80, 90, 105)

    doc.add_paragraph().paragraph_format.space_after = Pt(8)

    # SECTION 1: 1-PAGE MASTER CHEAT SHEET
    h1 = doc.add_paragraph()
    run_h1 = h1.add_run("1. Master Architecture & Specifications Table")
    run_h1.font.name = "Arial"
    run_h1.font.size = Pt(13)
    run_h1.font.bold = True
    run_h1.font.color.rgb = RGBColor(20, 50, 110)

    # Table 1: Specs
    table1 = doc.add_table(rows=6, cols=6)
    table1.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers1 = ["Perception Branch", "Model / Backbone", "Checkpoint Path", "Tensor Shapes", "Param Count", "Inference Latency"]
    hdr_row1 = table1.rows[0]
    for i, title in enumerate(headers1):
        cell = hdr_row1.cells[i]
        cell.text = title
        set_cell_background(cell, "1F497D")
        set_cell_margins(cell, 80, 80, 100, 100)
        p = cell.paragraphs[0]
        p.runs[0].font.bold = True
        p.runs[0].font.size = Pt(8.5)
        p.runs[0].font.color.rgb = RGBColor(255, 255, 255)

    rows_data1 = [
        ("Vision V2", "YOLO-World V2 Small\n(251 Open Classes)", "artifacts/v2/vision/best.pt", "In: (B, 3, 640, 640)\nOut: (B, 256)", "~18.2 M", "18 - 22 ms\n(GPU FP16)"),
        ("Audio Feature", "PANNs CNN14\n(AudioSet Pretrained)", "artifacts/audio/Cnn14_mAP=0.431.pth", "In: (B, 1, 32000)\nOut: (B, 2048)", "81.85 M\n(Frozen)", "5 - 8 ms\n(Gated)"),
        ("Audio Classifier", "AudioMLP\n(ESC-50 Fine-tuned)", "artifacts/audio/downstream_mlp.pt", "In: (B, 2048)\nOut: (B, 50)", "538 K", "< 1 ms"),
        ("Gesture V2", "GestureTemporalNet\n(2-Layer Stacked LSTM)", "artifacts/v2/gesture/best.pt", "In: (B, 24, 132)\nOut: (B, 128)", "269,721", "4 - 6 ms\n(+MediaPipe)"),
        ("Multimodal Fusion", "V2 Multimodal Transformer\n(2-Layer MHA, 4 Heads)", "artifacts/v2/fusion/best.pt", "In: [256, 2048, 128]\nOut: [8, 1, 4, 3]", "608,142", "< 1 ms\n(Instantaneous)")
    ]

    for row_idx, r_data in enumerate(rows_data1, start=1):
        row = table1.rows[row_idx]
        bg = "F2F5F9" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, text in enumerate(r_data):
            cell = row.cells[col_idx]
            cell.text = text
            set_cell_background(cell, bg)
            set_cell_margins(cell, 60, 60, 80, 80)
            p = cell.paragraphs[0]
            p.runs[0].font.size = Pt(8)

    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # SECTION 2: RECONCILED METRICS TABLE
    h2 = doc.add_paragraph()
    run_h2 = h2.add_run("2. Official Model Performance & Metric Reconciliation Table")
    run_h2.font.name = "Arial"
    run_h2.font.size = Pt(13)
    run_h2.font.bold = True
    run_h2.font.color.rgb = RGBColor(20, 50, 110)

    table2 = doc.add_table(rows=6, cols=4)
    table2.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers2 = ["Metric Name", "Official Empirical Value", "Baseline / Theoretical Value", "Definitive Reconciled Explanation"]
    hdr_row2 = table2.rows[0]
    for i, title in enumerate(headers2):
        cell = hdr_row2.cells[i]
        cell.text = title
        set_cell_background(cell, "1F497D")
        set_cell_margins(cell, 80, 80, 100, 100)
        p = cell.paragraphs[0]
        p.runs[0].font.bold = True
        p.runs[0].font.size = Pt(8.5)
        p.runs[0].font.color.rgb = RGBColor(255, 255, 255)

    rows_data2 = [
        ("Priority Mean Absolute Error (MAE)", "0.0932 (0.09318)", "0.0820 (Derived Projection)", "0.0932 is the true empirical MAE on the 64 held-out test sequences. 0.082 was a planning calculation applying 19.6% error reduction to V1 baseline (0.102 * 0.804 = 0.082)."),
        ("Transformer Best Epoch & Val Loss", "Epoch 4 / 10\nVal Loss = 0.3918", "Train Loss = 0.2842\n(Epoch 4)", "Best checkpoint automatically captured at Epoch 4. Early stopping prevented subsequent validation loss degradation (0.43 by Epoch 10)."),
        ("Scenario Classification Accuracy", "95.83% (Validation)\n96.88% (Held-Out Test)", "89.6% (Vision-only Ablation)", "Transformer multi-modal cross-attention resolves ambiguous visual scenes via acoustic cues (e.g. crossing_street vs normal_navigation)."),
        ("Alert Severity Tier Accuracy", "96.88% (Held-Out Test)", "82.5% (Rule-based Baseline)", "Accurately categorizes INFO, CAUTION, WARNING, CRITICAL severity matching human safety ratings."),
        ("Multimodal Ablation Improvement", "19.46% (~19.6%) Error Reduction", "Full: 0.1113 MAE\nVision-only: 0.1382 MAE", "Statistically validates that adding PANNs audio and gesture kinematics significantly improves hazard priority precision over vision alone.")
    ]

    for row_idx, r_data in enumerate(rows_data2, start=1):
        row = table2.rows[row_idx]
        bg = "F2F5F9" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, text in enumerate(r_data):
            cell = row.cells[col_idx]
            cell.text = text
            set_cell_background(cell, bg)
            set_cell_margins(cell, 60, 60, 80, 80)
            p = cell.paragraphs[0]
            p.runs[0].font.size = Pt(8)

    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # SECTION 3: 10 ESSENTIAL FORMULAS
    h3 = doc.add_paragraph()
    run_h3 = h3.add_run("3. Top 10 Mathematical Formulas You Must Know for the Viva")
    run_h3.font.name = "Arial"
    run_h3.font.size = Pt(13)
    run_h3.font.bold = True
    run_h3.font.color.rgb = RGBColor(20, 50, 110)

    formulas = [
        ("1. Scaled Dot-Product Attention", "Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V", "Computes token similarity; sqrt(d_k) prevents vanishing gradients in softmax."),
        ("2. Multi-Head Attention", "MultiHead(Q,K,V) = Concat(head_1, ..., head_h) W^O; head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)", "Projects into h=4 distinct subspaces to model visual-audio-gesture cross-correlations."),
        ("3. Layer Normalization", "LN(x) = [(x - mu) / sqrt(sigma^2 + epsilon)] * gamma + beta", "Normalizes across feature dimensions per token; invariant to batch size, ideal for edge inference."),
        ("4. LSTM Cell Update", "C_t = f_t * C_{t-1} + i_t * C~_t ; h_t = o_t * tanh(C_t)", "Additive constant error carousel prevents vanishing gradients across 24 gesture frames."),
        ("5. Optical Expansion Looming Rate", "L = (A_t - A_{t-1}) / (A_{t-1} * Delta t) = 2 v / Z", "Calculates relative bounding box area expansion rate; measures approach velocity scaled by distance."),
        ("6. Time-to-Collision (TTC) Proxy", "TTC = 2 / L = 2 A_{t-1} Delta t / (A_t - A_{t-1})", "Estimates seconds until collision from monocular camera without stereo depth or LiDAR."),
        ("7. Composite Multi-Task Loss", "L_{total} = 1.0 L_{CE}(scen) + 2.0 L_{SmoothL1}(prio) + 1.0 L_{CE}(alert) + 0.01 H(atten)", "Jointly optimizes categorical classification and continuous priority regression without head dominance."),
        ("8. Decoupled Weight Decay (AdamW)", "theta_{t+1} = theta_t - eta_t lambda theta_t - [eta_t / (sqrt(v^_t) + eps)] m^_t", "Decouples L2 regularization from adaptive gradient updates, restoring true weight decay."),
        ("9. Modality Attention Entropy", "H(w) = - sum_{m} w_m log(w_m + epsilon)", "Maximizing entropy encourages balanced sensory utilization, preventing early modality collapse."),
        ("10. Audio RMS Silence Gate", "RMS = sqrt((1/N) sum_{i=1}^N x_i^2) ; if RMS < 1e-5 -> mask=False", "Bypasses deep CNN inference during silence, saving compute and preventing noise attention.")
    ]

    for f_title, f_eq, f_desc in formulas:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        r_t = p.add_run(f"• {f_title}: ")
        r_t.font.bold = True
        r_t.font.size = Pt(9.5)
        r_eq = p.add_run(f_eq)
        r_eq.font.bold = True
        r_eq.font.color.rgb = RGBColor(140, 20, 20)
        p_d = doc.add_paragraph()
        p_d.paragraph_format.left_indent = Inches(0.2)
        p_d.paragraph_format.space_before = Pt(0)
        p_d.paragraph_format.space_after = Pt(4)
        r_d = p_d.add_run(f"Viva Explanation: {f_desc}")
        r_d.font.size = Pt(9)
        r_d.font.italic = True
        r_d.font.color.rgb = RGBColor(50, 50, 50)

    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # SECTION 4: 5 CORE TECHNICAL MECHANISMS
    h4 = doc.add_paragraph()
    run_h4 = h4.add_run("4. Five Core Technical Mechanisms Summarized")
    run_h4.font.name = "Arial"
    run_h4.font.size = Pt(13)
    run_h4.font.bold = True
    run_h4.font.color.rgb = RGBColor(20, 50, 110)

    mechs = [
        ("Mechanism 1: Vision 256-D Feature Contract",
         "The vision branch extracts detections via YOLO-World V2 Small configured with 251 semantic classes. To preserve both semantic distribution and spatial hazard context, `v2_detector.py` outputs a 256-D vector: indices 0-250 represent the maximum confidence score for each class in the frame, while indices 251-255 represent normalized geometry of the most critical obstacle: [cx, cy, area, corridor_overlap, confidence]."),

        ("Mechanism 2: Audio Energy Silence Gate & PANNs Routing",
         "Audio at 32 kHz is framed into 1-second sliding chunks. Before triggering the heavy 81.8M-parameter PANNs CNN14, the root-mean-square (RMS) energy is measured. If RMS < 1e-5, CNN14 inference is completely bypassed, outputting a zero vector with `audio_mask=False`. If sound is present, PANNs extracts a 2048-D global embedding, simultaneously routed to AudioMLP for ESC-50 event prediction and to the Transformer."),

        ("Mechanism 3: Gesture 24-Frame Kinematics & LSTM Feature Extraction",
         "MediaPipe BlazePose extracts 33 3D skeletal landmarks + visibility scores (132 continuous values per frame). A 24-frame temporal buffer maintains ~800 ms of trajectory history. GestureTemporalNet processes this (24, 132) tensor through a 2-layer stacked LSTM (hidden size 128). The final hidden state $h_{24}^{(2)}$ is LayerNormalized into a 128-D embedding used directly by the Transformer, while a linear head predicts one of 25 gesture classes."),

        ("Mechanism 4: Transformer Cross-Modal Multi-Head Attention",
         "Three linear projections map Vision (256->128), Audio (2048->128), and Gesture (128->128) into tokens. A learnable [CLS] token is prepended. Inverted modality masks prevent attention to absent sensors. Two Pre-LN Transformer layers perform self-attention across the 4 tokens. The updated [CLS] token branches into 4 simultaneous heads: Scenario (8 classes), Priority (scalar in [0, 1]), Alert Tier (4 levels), and Modality Attention Weights (3 values summing to 1.0)."),

        ("Mechanism 5: Contextual Hazard Engine Kinematics & Alert Policy",
         "The hazard engine computes a composite risk score $S = 0.25 B_{obj} + 0.30 P_{prox} + 0.25 L_{loom} + 0.15 C_{corr} + 0.05 V_{lat}$. Bounding box area growth measures looming rate ($L$) and Time-to-Collision (TTC). Acoustic risk cues add an immediate bonus ($+0.15$ to $+0.30$). A 3-frame persistence filter eliminates visual glitches, and a 2.5-second cooldown timer prevents repetitive alert fatigue.")
    ]

    for m_title, m_text in mechs:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        r_t = p.add_run(m_title)
        r_t.font.bold = True
        r_t.font.size = Pt(10.5)
        r_t.font.color.rgb = RGBColor(15, 30, 70)
        p_txt = doc.add_paragraph()
        p_txt.paragraph_format.space_before = Pt(0)
        p_txt.paragraph_format.space_after = Pt(6)
        r_txt = p_txt.add_run(m_text)
        r_txt.font.size = Pt(9.5)
        r_txt.font.color.rgb = RGBColor(40, 40, 40)

    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # SECTION 5: TOP 50 RAPID FIRE QAS
    h5 = doc.add_paragraph()
    run_h5 = h5.add_run("5. Top 50 Rapid-Fire Viva Voce Questions & High-Impact Answers")
    run_h5.font.name = "Arial"
    run_h5.font.size = Pt(13)
    run_h5.font.bold = True
    run_h5.font.color.rgb = RGBColor(20, 50, 110)

    for q_text, a_text in RAPID_FIRE_QAS:
        p_q = doc.add_paragraph()
        p_q.paragraph_format.space_before = Pt(6)
        p_q.paragraph_format.space_after = Pt(1)
        r_q = p_q.add_run(q_text)
        r_q.font.bold = True
        r_q.font.size = Pt(10)
        r_q.font.color.rgb = RGBColor(15, 32, 67)

        p_a = doc.add_paragraph()
        p_a.paragraph_format.left_indent = Inches(0.15)
        p_a.paragraph_format.space_before = Pt(0)
        p_a.paragraph_format.space_after = Pt(4)
        r_a = p_a.add_run(a_text)
        r_a.font.size = Pt(9.5)
        r_a.font.color.rgb = RGBColor(30, 30, 30)

    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # SECTION 6: PRESENTATION PITCH & STRATEGY
    h6 = doc.add_paragraph()
    run_h6 = h6.add_run("6. Presentation Scripts & Examiner Defense Strategy")
    run_h6.font.name = "Arial"
    run_h6.font.size = Pt(13)
    run_h6.font.bold = True
    run_h6.font.color.rgb = RGBColor(20, 50, 110)

    pitches = [
        ("The 1-Minute Elevator Pitch",
         "\"Good morning, respected committee members. AI AINAK V2 is an intelligent assistive eyewear system that provides real-time situational awareness and proactive hazard warnings to visually impaired individuals. While traditional assistive devices rely solely on basic 80-class object detection, AINAK V2 fuses three synchronized sensory streams: open-vocabulary vision across 251 semantic classes, deep environmental acoustic embeddings from PANNs CNN14, and 25-class kinematic gesture controls. These modalities are projected into a lightweight 608k-parameter Multimodal Fusion Transformer with cross-modal multi-head attention, operating alongside a physics-grounded Contextual Hazard Engine that evaluates looming rate and time-to-collision. Running at 30 FPS with sub-35 millisecond latency and achieving a priority prediction error of under 0.093 on held-out test data, AINAK V2 provides reliable, low-latency, and context-aware guidance designed for real-world edge deployment.\""),

        ("The 5-Minute Technical Demonstration Walkthrough",
         "\"In our live demonstration notebook, we process a synchronized egocentric recording. Step 1: YOLO-World detects a delivery bicycle approaching down the sidewalk corridor; it constructs a 256-D feature vector encoding both the 251-class distribution and corridor overlap. Step 2: The microphone captures a bicycle bell sound; passing the silence gate, PANNs extracts a 2048-D embedding, and AudioMLP classifies the sound as an acoustic warning. Step 3: BlazePose tracks the user's hand resting in an idle position, properly recognized by GestureTemporalNet as background. Step 4: The V2 Multimodal Transformer projects all three vectors into a 128-D latent space. The cross-attention mechanism correlates the visual bicycle with the acoustic bell, classifying the scenario as `approaching_hazard` and predicting a hazard priority score of 0.82. Step 5: The Hazard Engine confirms a positive looming rate and Time-to-Collision under 2.0 seconds, escalating the alert to CRITICAL and dispatching speech audio via bone-conduction headphones: 'Critical: Approaching vehicle center.' The entire cycle completed in under 30 milliseconds.\""),

        ("Strategy for Defending Against Aggressive or Skeptical Examiners",
         "1. Never guess or fabricate numbers: If an examiner asks about a metric not in your tables, state clearly: 'That specific permutation was not part of our 10-epoch evaluation protocol, but based on our ablation dynamics, we expect...' \n"
         "2. Acknowledge synthetic data transparently: When asked about gestures, defend synthetic kinematics as a standard physics-based benchmark that models joint angular velocity and displacement, while explicitly naming real-world mocap as your top future extension.\n"
         "3. Highlight Edge Feasibility: When asked about heavy models, emphasize that PANNs is frozen and silence-gated, and the Transformer adds only 608k parameters (<1 ms inference), making the system perfectly suited for a Jetson Orin Nano.\n"
         "4. Reconcile MAE calmly: If an examiner points out 0.082 vs 0.0932, explain that 0.0932 is the true empirical test set error from `training_config.json`, while 0.082 was an earlier derived planning value.")
    ]

    for p_title, p_body in pitches:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        r_t = p.add_run(p_title)
        r_t.font.bold = True
        r_t.font.size = Pt(11)
        r_t.font.color.rgb = RGBColor(15, 30, 70)
        p_txt = doc.add_paragraph()
        p_txt.paragraph_format.space_before = Pt(0)
        p_txt.paragraph_format.space_after = Pt(6)
        r_txt = p_txt.add_run(p_body)
        r_txt.font.size = Pt(9.5)
        r_txt.font.color.rgb = RGBColor(30, 30, 30)

    doc.save(doc_path)
    print(f"Generated Quick Revision DOCX: {doc_path}")

def format_md(md_path):
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# AI AINAK V2 — Master Viva Voce Revision Guide\n")
        f.write("## High-Yield Project Cheat Sheet, Formulas & Rapid-Fire Q&A\n\n")
        f.write("> **Document Status**: Production Complete | University Faculty Defense Ready\n")
        f.write("> **Purpose**: Essential 15-Minute Pre-Examination Technical Refresh\n\n---\n\n")

        f.write("## 1. Master Architecture & Specifications Table\n\n")
        f.write("| Perception Branch | Model / Backbone | Checkpoint Path | Tensor Shapes | Param Count | Inference Latency |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        f.write("| **Vision V2** | YOLO-World V2 Small (251 Classes) | `artifacts/v2/vision/best.pt` | In: `(B, 3, 640, 640)`<br>Out: `(B, 256)` | ~18.2 M | 18 - 22 ms (GPU) |\n")
        f.write("| **Audio Feature** | PANNs CNN14 (AudioSet Pretrained) | `artifacts/audio/Cnn14_mAP=0.431.pth` | In: `(B, 1, 32000)`<br>Out: `(B, 2048)` | 81.85 M (Frozen) | 5 - 8 ms (Gated) |\n")
        f.write("| **Audio Classifier** | AudioMLP (ESC-50 Fine-tuned) | `artifacts/audio/downstream_mlp.pt` | In: `(B, 2048)`<br>Out: `(B, 50)` | 538 K | < 1 ms |\n")
        f.write("| **Gesture V2** | GestureTemporalNet (2-Layer LSTM) | `artifacts/v2/gesture/best.pt` | In: `(B, 24, 132)`<br>Out: `(B, 128)` | 269,721 | 4 - 6 ms (+MediaPipe) |\n")
        f.write("| **Multimodal Fusion** | V2 Multimodal Transformer | `artifacts/v2/fusion/best.pt` | In: `[256, 2048, 128]`<br>Out: `[8, 1, 4, 3]` | 608,142 | < 1 ms (Instantaneous) |\n\n---\n\n")

        f.write("## 2. Official Model Performance & Metric Reconciliation Table\n\n")
        f.write("| Metric Name | Official Empirical Value | Baseline / Theoretical Value | Definitive Reconciled Explanation |\n")
        f.write("| :--- | :--- | :--- | :--- |\n")
        f.write("| **Priority Mean Absolute Error (MAE)** | **0.0932** (0.09318) | 0.0820 (Derived Projection) | **0.0932** is the true empirical MAE on the 64 held-out test sequences. 0.082 was a planning calculation applying 19.6% error reduction to V1 baseline (0.102 * 0.804 = 0.082). |\n")
        f.write("| **Transformer Best Epoch & Val Loss** | **Epoch 4 / 10**<br>Val Loss = **0.3918** | Train Loss = 0.2842 (Epoch 4) | Best checkpoint captured at Epoch 4. Early stopping prevented subsequent validation degradation (0.43 by Epoch 10). |\n")
        f.write("| **Scenario Classification Accuracy** | **95.83%** (Val)<br>**96.88%** (Held-Out Test) | 89.6% (Vision-only) | Multi-modal cross-attention resolves ambiguous visual scenes via acoustic cues. |\n")
        f.write("| **Alert Severity Tier Accuracy** | **96.88%** (Held-Out Test) | 82.5% (Rule-based) | Accurately categorizes INFO, CAUTION, WARNING, CRITICAL severity matching human safety ratings. |\n")
        f.write("| **Multimodal Ablation Improvement** | **19.46% (~19.6%)** Error Reduction | Full: 0.1113 MAE<br>Vision-only: 0.1382 MAE | Proves that fusing audio and gesture kinematics significantly improves hazard priority precision over vision alone. |\n\n---\n\n")

        f.write("## 3. Top 10 Mathematical Formulas You Must Know for the Viva\n\n")
        f.write("1. **Scaled Dot-Product Attention**:\n   $$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$\n   *Explanation*: Computes token similarity; $\\sqrt{d_k}$ prevents vanishing gradients in softmax.\n\n")
        f.write("2. **Multi-Head Attention**:\n   $$\\text{MultiHead}(Q, K, V) = \\text{Concat}(\\text{head}_1, \\dots, \\text{head}_h)W^O$$\n   *Explanation*: Projects into $h=4$ distinct subspaces to model visual-audio-gesture cross-correlations.\n\n")
        f.write("3. **Layer Normalization**:\n   $$\\text{LN}(\\mathbf{x}) = \\frac{\\mathbf{x} - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} \\odot \\gamma + \\beta$$\n   *Explanation*: Normalizes across feature dimensions per token; invariant to batch size, ideal for edge inference.\n\n")
        f.write("4. **LSTM Cell Update**:\n   $$\\mathbf{C}_t = \\mathbf{f}_t \\odot \\mathbf{C}_{t-1} + \\mathbf{i}_t \\odot \\tilde{\\mathbf{C}}_t, \\quad \\mathbf{h}_t = \\mathbf{o}_t \\odot \\tanh(\\mathbf{C}_t)$$\n   *Explanation*: Additive constant error carousel prevents vanishing gradients across 24 gesture frames.\n\n")
        f.write("5. **Optical Expansion Looming Rate**:\n   $$L = \\frac{A_t - A_{t-1}}{A_{t-1} \\cdot \\Delta t} = \\frac{2 v}{Z}$$\n   *Explanation*: Calculates relative bounding box area expansion rate; measures approach velocity scaled by distance.\n\n")
        f.write("6. **Time-to-Collision (TTC) Proxy**:\n   $$\\text{TTC} = \\frac{2}{L} = \\frac{2 A_{t-1} \\Delta t}{A_t - A_{t-1}}$$\n   *Explanation*: Estimates seconds until collision from monocular camera without stereo depth or LiDAR.\n\n")
        f.write("7. **Composite Multi-Task Loss**:\n   $$\\mathcal{L}_{total} = 1.0\\mathcal{L}_{CE}(scen) + 2.0\\mathcal{L}_{SmoothL1}(prio) + 1.0\\mathcal{L}_{CE}(alert) + 0.01\\mathcal{H}(atten)$$\n   *Explanation*: Jointly optimizes categorical classification and continuous priority regression without head dominance.\n\n")
        f.write("8. **Decoupled Weight Decay (AdamW)**:\n   $$\\theta_{t+1} = \\theta_t - \\eta_t \\lambda \\theta_t - \\frac{\\eta_t}{\\sqrt{\\hat{v}_t} + \\epsilon} \\hat{m}_t$$\n   *Explanation*: Decouples L2 regularization from adaptive gradient updates, restoring true weight decay.\n\n")
        f.write("9. **Modality Attention Entropy**:\n   $$\\mathcal{H}(\\mathbf{w}) = -\\sum_{m} w_m \\log(w_m + \\epsilon)$$\n   *Explanation*: Maximizing entropy encourages balanced sensory utilization, preventing early modality collapse.\n\n")
        f.write("10. **Audio RMS Silence Gate**:\n   $$\\text{RMS} = \\sqrt{\\frac{1}{N}\\sum_{i=1}^N x_i^2}, \\quad \\text{if RMS} < 10^{-5} \\to \\text{mask} = \\text{False}$$\n   *Explanation*: Bypasses deep CNN inference during silence, saving compute and preventing noise attention.\n\n---\n\n")

        f.write("## 4. Five Core Technical Mechanisms Summarized\n\n")
        f.write("### Mechanism 1: Vision 256-D Feature Contract\n")
        f.write("The vision branch extracts detections via YOLO-World V2 Small configured with 251 semantic classes. To preserve both semantic distribution and spatial hazard context, `v2_detector.py` outputs a 256-D vector: indices 0-250 represent the maximum confidence score for each class in the frame, while indices 251-255 represent normalized geometry of the most critical obstacle: `[cx, cy, area, corridor_overlap, confidence]`.\n\n")
        f.write("### Mechanism 2: Audio Energy Silence Gate & PANNs Routing\n")
        f.write("Audio at 32 kHz is framed into 1-second sliding chunks. Before triggering the heavy 81.8M-parameter PANNs CNN14, the root-mean-square (RMS) energy is measured. If RMS < 1e-5, CNN14 inference is completely bypassed, outputting a zero vector with `audio_mask=False`. If sound is present, PANNs extracts a 2048-D global embedding, simultaneously routed to AudioMLP for ESC-50 event prediction and to the Transformer.\n\n")
        f.write("### Mechanism 3: Gesture 24-Frame Kinematics & LSTM Feature Extraction\n")
        f.write("MediaPipe BlazePose extracts 33 3D skeletal landmarks + visibility scores (132 continuous values per frame). A 24-frame temporal buffer maintains ~800 ms of trajectory history. GestureTemporalNet processes this (24, 132) tensor through a 2-layer stacked LSTM (hidden size 128). The final hidden state $h_{24}^{(2)}$ is LayerNormalized into a 128-D embedding used directly by the Transformer, while a linear head predicts one of 25 gesture classes.\n\n")
        f.write("### Mechanism 4: Transformer Cross-Modal Multi-Head Attention\n")
        f.write("Three linear projections map Vision (256->128), Audio (2048->128), and Gesture (128->128) into tokens. A learnable [CLS] token is prepended. Inverted modality masks prevent attention to absent sensors. Two Pre-LN Transformer layers perform self-attention across the 4 tokens. The updated [CLS] token branches into 4 simultaneous heads: Scenario (8 classes), Priority (scalar in [0, 1]), Alert Tier (4 levels), and Modality Attention Weights (3 values summing to 1.0).\n\n")
        f.write("### Mechanism 5: Contextual Hazard Engine Kinematics & Alert Policy\n")
        f.write("The hazard engine computes a composite risk score $S = 0.25 B_{obj} + 0.30 P_{prox} + 0.25 L_{loom} + 0.15 C_{corr} + 0.05 V_{lat}$. Bounding box area growth measures looming rate ($L$) and Time-to-Collision (TTC). Acoustic risk cues add an immediate bonus ($+0.15$ to $+0.30$). A 3-frame persistence filter eliminates visual glitches, and a 2.5-second cooldown timer prevents repetitive alert fatigue.\n\n---\n\n")

        f.write("## 5. Top 50 Rapid-Fire Viva Voce Questions & High-Impact Answers\n\n")
        for q_text, a_text in RAPID_FIRE_QAS:
            f.write(f"**{q_text}**\n\n> {a_text}\n\n")

        f.write("---\n\n## 6. Presentation Scripts & Examiner Defense Strategy\n\n")
        f.write("### The 1-Minute Elevator Pitch\n\n")
        f.write("> \"Good morning, respected committee members. AI AINAK V2 is an intelligent assistive eyewear system that provides real-time situational awareness and proactive hazard warnings to visually impaired individuals. While traditional assistive devices rely solely on basic 80-class object detection, AINAK V2 fuses three synchronized sensory streams: open-vocabulary vision across 251 semantic classes, deep environmental acoustic embeddings from PANNs CNN14, and 25-class kinematic gesture controls. These modalities are projected into a lightweight 608k-parameter Multimodal Fusion Transformer with cross-modal multi-head attention, operating alongside a physics-grounded Contextual Hazard Engine that evaluates looming rate and time-to-collision. Running at 30 FPS with sub-35 millisecond latency and achieving a priority prediction error of under 0.093 on held-out test data, AINAK V2 provides reliable, low-latency, and context-aware guidance designed for real-world edge deployment.\"\n\n")

        f.write("### The 5-Minute Technical Demonstration Walkthrough\n\n")
        f.write("> \"In our live demonstration notebook, we process a synchronized egocentric recording. Step 1: YOLO-World detects a delivery bicycle approaching down the sidewalk corridor; it constructs a 256-D feature vector encoding both the 251-class distribution and corridor overlap. Step 2: The microphone captures a bicycle bell sound; passing the silence gate, PANNs extracts a 2048-D embedding, and AudioMLP classifies the sound as an acoustic warning. Step 3: BlazePose tracks the user's hand resting in an idle position, properly recognized by GestureTemporalNet as background. Step 4: The V2 Multimodal Transformer projects all three vectors into a 128-D latent space. The cross-attention mechanism correlates the visual bicycle with the acoustic bell, classifying the scenario as `approaching_hazard` and predicting a hazard priority score of 0.82. Step 5: The Hazard Engine confirms a positive looming rate and Time-to-Collision under 2.0 seconds, escalating the alert to CRITICAL and dispatching speech audio via bone-conduction headphones: 'Critical: Approaching vehicle center.' The entire cycle completed in under 30 milliseconds.\"\n\n")

        f.write("### Strategy for Defending Against Aggressive or Skeptical Examiners\n\n")
        f.write("1. **Never guess or fabricate numbers**: If an examiner asks about a metric not in your tables, state clearly: 'That specific permutation was not part of our 10-epoch evaluation protocol, but based on our ablation dynamics, we expect...'\n")
        f.write("2. **Acknowledge synthetic data transparently**: When asked about gestures, defend synthetic kinematics as a standard physics-based benchmark that models joint angular velocity and displacement, while explicitly naming real-world mocap as your top future extension.\n")
        f.write("3. **Highlight Edge Feasibility**: When asked about heavy models, emphasize that PANNs is frozen and silence-gated, and the Transformer adds only 608k parameters (<1 ms inference), making the system perfectly suited for a Jetson Orin Nano.\n")
        f.write("4. **Reconcile MAE calmly**: If an examiner points out 0.082 vs 0.0932, explain that 0.0932 is the true empirical test set error from `training_config.json`, while 0.082 was an earlier derived planning value.\n")

    print(f"Generated Quick Revision MD: {md_path}")

if __name__ == "__main__":
    base_dir = r"C:\Users\girijanayak\.vscode\AINAK"
    docx_out = os.path.join(base_dir, "AI_AINAK_V2_VIVA_QUICK_REVISION.docx")
    md_out = os.path.join(base_dir, "AI_AINAK_V2_VIVA_QUICK_REVISION.md")
    format_docx(docx_out)
    format_md(md_out)
