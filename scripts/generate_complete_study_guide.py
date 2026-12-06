"""
AI AINAK V2 — Complete Technical Study Guide & Project Handbook Generator
Generates:
  - AI_AINAK_V2_COMPLETE_TECHNICAL_STUDY_GUIDE.docx
  - AI_AINAK_V2_COMPLETE_TECHNICAL_STUDY_GUIDE.md

Covers all 16 core parts in exhaustive technical depth:
  Part 1: Complete Project Audit & Repository Architecture
  Part 2: Fundamental AI/ML/DL Concepts for Viva Voce
  Part 3: Vision Branch Deep Dive (YOLO-World V2 Small, 251 Classes, 256-D Feature Contract)
  Part 4: Audio Branch Deep Dive (PANNs CNN14, Mel-Spectrograms, 2048-D Embedding, Silence Gate)
  Part 5: Gesture Branch Deep Dive (BlazePose, 24-Frame Kinematics, 2-Layer LSTM, Synthetic Trajectories)
  Part 6: V2 Multimodal Fusion Transformer (608k Params, Latent Projections, Multi-Task Heads)
  Part 7: Contextual Hazard Engine V2 (Looming Rate, TTC Proxy, Corridor Geometry, Severity Tiers)
  Part 8: End-to-End Pipeline Walkthrough (Cycle Synchronization, Arbitration & Speech Alerting)
  Part 9: Training Evidence & Screenshot Analysis (Detailed Interpretation of 5 Artifacts)
  Part 10: Model & Design Choices Justification (Defending Architectural Trade-offs & Hardware Feasibility)
  Part 11: Comprehensive Technical Glossary (55 Key Terms Formally Defined)
  Part 12: Complete Mathematical Foundations & Step-by-Step Derivations
  Part 13: Viva Examination Question Bank Architecture & Defense Strategy
  Part 14: Presentation Scripts, Slide-by-Slide Narration & Demonstration Guide
  Part 15: Honest Limitations, Trade-offs & Strategic Future Work
  Part 16: Master Fact Sheet & Metric Reconciliation (Empirical 0.0932 vs Theoretical 0.082)
"""

import os
import sys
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
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)
        header = section.header
        hp = header.paragraphs[0]
        hp.text = "AI AINAK V2 — Comprehensive Technical Study Guide & Project Handbook"
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hp.runs[0].font.size = Pt(8.5)
        hp.runs[0].font.color.rgb = RGBColor(120, 120, 120)

def add_callout(doc, title, text, bg_hex="F0F4F8", border_color="1F497D"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    set_cell_background(cell, bg_hex)
    set_cell_margins(cell, 120, 120, 180, 180)
    
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)
    
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    r_t = p.add_run(f"NOTE / KEY TAKEAWAY: {title}\n")
    r_t.font.name = "Arial"
    r_t.font.size = Pt(9.5)
    r_t.font.bold = True
    r_t.font.color.rgb = RGBColor(15, 35, 75)
    
    r_body = p.add_run(text)
    r_body.font.name = "Arial"
    r_body.font.size = Pt(9)
    r_body.font.color.rgb = RGBColor(40, 40, 40)
    
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

def build_guide():
    base_dir = r"C:\Users\girijanayak\.vscode\AINAK"
    docx_path = os.path.join(base_dir, "AI_AINAK_V2_COMPLETE_TECHNICAL_STUDY_GUIDE.docx")
    md_path = os.path.join(base_dir, "AI_AINAK_V2_COMPLETE_TECHNICAL_STUDY_GUIDE.md")

    doc = Document()
    add_header_footer(doc)

    md_lines = []

    def log(title_level, title_text, run_text=None):
        md_prefix = "#" * title_level
        md_lines.append(f"{md_prefix} {title_text}\n")
        if run_text:
            md_lines.append(f"{run_text}\n\n")

    # Document Header
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run("AI AINAK VERSION 2\nCOMPLETE TECHNICAL STUDY GUIDE & PROJECT HANDBOOK")
    r_title.font.name = "Arial"
    r_title.font.size = Pt(22)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(15, 32, 67)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run("The Definitive Architectural Reference, Theory Manual, Engineering Audit & Examination Defense Compendium\nPrepared for University Viva Voce Examination, Faculty Review & Technical Demonstration")
    r_sub.font.name = "Arial"
    r_sub.font.size = Pt(11)
    r_sub.font.italic = True
    r_sub.font.color.rgb = RGBColor(70, 80, 95)

    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    md_lines.append("# AI AINAK VERSION 2: COMPLETE TECHNICAL STUDY GUIDE & PROJECT HANDBOOK\n")
    md_lines.append("## The Definitive Architectural Reference, Theory Manual, Engineering Audit & Examination Defense Compendium\n\n---\n\n")

    # -------------------------------------------------------------
    # PART 1: COMPLETE PROJECT AUDIT & REPOSITORY ARCHITECTURE
    # -------------------------------------------------------------
    p1 = doc.add_paragraph()
    r1 = p1.add_run("Part 1: Complete Project Audit & Repository Architecture")
    r1.font.name = "Arial"
    r1.font.size = Pt(15)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(20, 50, 110)
    p1.paragraph_format.space_before = Pt(14)
    p1.paragraph_format.space_after = Pt(6)

    part1_body = (
        "AI AINAK (Artificial Intelligence Assistive Intelligent Navigation and Awareness Kit) Version 2 represents a major "
        "evolution from a simple closed-set object detection prototype into an integrated multimodal edge intelligence system. "
        "The project combines three distinct sensory streams—egocentric computer vision, ambient environmental acoustics, and "
        "body kinematics—to provide real-time situational awareness and proactive hazard alerts for visually impaired individuals.\n\n"
        "1.1 Architectural Evolution: V1 versus V2\n"
        "• Vision Perception: V1 relied on standard closed-set YOLOv8 detection limited strictly to the 80 common object classes in MS COCO. "
        "It could not identify critical pedestrian navigation hazards such as drop-offs, potholes, stairs, tactile paving, or low-hanging branches. "
        "AINAK V2 integrates YOLO-World V2 Small, an open-vocabulary text-grounded vision-language detector with a curated domain-specific "
        "vocabulary of 251 assistive navigation classes (`yolo_world_classes.json`).\n"
        "• Audio Awareness: V1 lacked deep acoustic scene understanding. AINAK V2 incorporates PANNs (Pretrained Audio Neural Networks) CNN14, "
        "an 81.85-million parameter convolutional network pre-trained on Google AudioSet, paired with a downstream AudioMLP classifier trained "
        "on ESC-50 (50 environmental classes). It features an energy-based silence gate (RMS < 1e-5) to eliminate compute during quiet periods.\n"
        "• Kinematic Interaction: V1 used a 10-class basic hand gesture classifier. AINAK V2 implements GestureTemporalNet, an end-to-end "
        "temporal neural network utilizing 33 3D BlazePose skeletal landmarks evaluated across a 24-frame sliding temporal window (~800 ms) "
        "to accurately recognize 25 intentional assistive commands.\n"
        "• Multimodal Reasoning: In V1, fusion was performed via a rudimentary 10-class MLP head. AINAK V2 introduces a custom 608,142-parameter "
        "Multimodal Fusion Transformer featuring cross-modal multi-head self-attention and 4 simultaneous prediction heads (Scenario, "
        "Hazard Priority, Alert Severity, and Modality Attention Weights).\n"
        "• Hazard Arbitration: V1 relied on static distance heuristics. AINAK V2 introduces ContextualHazardEngineV2, a physics-grounded "
        "kinematic engine computing monocular looming rate ($L$), optical Time-to-Collision proxy (TTC), corridor geometry, and persistence filtering.\n\n"
        "1.2 Repository Directory Structure & Cryptographic Checkpoint Ledger\n"
        "The project is structured modularly under `C:\\Users\\girijanayak\\.vscode\\AINAK`:\n"
        "• `artifacts/v2/vision/`: Contains `best.pt` (YOLO-World V2 Small weights) and `yolo_world_classes.json` (251 classes).\n"
        "• `artifacts/v2/gesture/`: Contains `best.pt` (GestureTemporalNet 2-layer LSTM weights) and `label_map.json` (25 classes).\n"
        "• `artifacts/v2/fusion/`: Contains `best.pt` (V2 Multimodal Transformer weights, 608k params), `training_history.csv` (10-epoch log), "
        "and `training_config.json` (hyperparameters and held-out test evaluation).\n"
        "• `artifacts/audio/`: Contains `Cnn14_mAP=0.431.pth` (PANNs CNN14 AudioSet weights) and `downstream_mlp.pt` (ESC-50 classifier).\n"
        "• `src/`: Houses core runtime engines: `v2_detector.py` (vision), `downstream_classifier.py` (audio), `v2_gesture.py` (kinematics), "
        "`v2_transformer.py` (multimodal reasoning), and `v2_hazard_engine.py` (kinematic hazard scoring).\n"
        "• `notebooks/v2_colab/`: 8 complete, standalone Google Colab presentation notebooks for faculty demonstration.\n"
        "• `reports/training_screenshots/`: 5 high-resolution ($2520 \\times 1540$) verification screenshots validating training dynamics."
    )
    p = doc.add_paragraph(part1_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 1: Complete Project Audit & Repository Architecture", part1_body)

    add_callout(doc, "Part 1 Key Takeaway", 
                "AINAK V2 completely replaces V1's closed-set pipeline with 251-class open-vocabulary vision, 2048-D PANNs audio embeddings, "
                "25-class 24-frame temporal gesture modeling, a 608k-parameter Multimodal Fusion Transformer, and a physics-grounded hazard engine.")

    # -------------------------------------------------------------
    # PART 2: FUNDAMENTAL AI/ML/DL CONCEPTS FOR VIVA VOCE
    # -------------------------------------------------------------
    p2 = doc.add_paragraph()
    r2 = p2.add_run("Part 2: Fundamental AI, ML & Deep Learning Concepts")
    r2.font.name = "Arial"
    r2.font.size = Pt(15)
    r2.font.bold = True
    r2.font.color.rgb = RGBColor(20, 50, 110)
    p2.paragraph_format.space_before = Pt(14)
    p2.paragraph_format.space_after = Pt(6)

    part2_body = (
        "During an academic viva voce examination, faculty members test fundamental machine learning principles to verify that the "
        "candidate understands theoretical foundations rather than merely calling library APIs. Below are the foundational concepts "
        "underpinning AI AINAK V2:\n\n"
        "2.1 Supervised Learning and Representation Learning\n"
        "Supervised learning trains a parameterized mapping $f_\\theta: \\mathcal{X} \\to \\mathcal{Y}$ by minimizing an empirical risk "
        "objective $\\mathcal{L}(\\hat{y}, y)$ over a labeled dataset $\\mathcal{D} = \\{(x_i, y_i)\\}_{i=1}^N$. In AINAK V2, we leverage "
        "deep representation learning: rather than manually engineering visual or acoustic features, deep neural networks (CNN14 and "
        "YOLO-World) learn hierarchical representations directly from raw spectrograms and pixels, mapping high-dimensional inputs into "
        "compact latent embeddings that capture semantic invariants.\n\n"
        "2.2 Convolutional Neural Networks (CNNs) versus Transformers\n"
        "• CNNs (used in PANNs CNN14 and YOLO-World backbone) exhibit two vital inductive biases: local connectivity (filters process small "
        "spatial/temporal receptive fields) and translation equivariance ($f(g(x)) = g(f(x))$). This makes CNNs highly sample-efficient and "
        "computationally fast for processing local 2D grid structures like images and audio spectrograms.\n"
        "• Transformers (used in V2 Multimodal Fusion) do not enforce local inductive biases; instead, they compute pairwise dot-product "
        "attention across all tokens in a sequence. This provides a global receptive field from layer 1, making them exceptionally capable "
        "of modeling heterogeneous cross-modal relationships (e.g., correlating a visual car detection with an acoustic horn).\n\n"
        "2.3 Self-Attention versus Cross-Attention\n"
        "• Self-Attention: Queries ($Q$), Keys ($K$), and Values ($V$) originate from the exact same sequence ($Q=XW_Q, K=XW_K, V=XW_V$). "
        "It models internal contextual dependencies within a single modality (e.g. how bounding box geometry relates to class confidence).\n"
        "• Cross-Attention: Queries originate from one representation (e.g. visual tokens or a learnable `[CLS]` token), while Keys and Values "
        "originate from an external representation (e.g. acoustic or gesture tokens). In AINAK V2, our TransformerEncoder concatenates "
        "projected modality tokens into a 4-token sequence, enabling all-to-all cross-modal attention in a unified self-attention operation.\n\n"
        "2.4 Multi-Task Learning (MTL)\n"
        "Rather than training separate isolated networks for scenario classification, priority scoring, and alert tiers, AINAK V2 trains a "
        "single Transformer with shared representation layers branching into 4 task-specific heads. Multi-task learning acts as an implicit "
        "regularizer: features that satisfy both continuous hazard regression and discrete scenario classification are less prone to overfitting "
        "and generalize better to unseen environments.\n\n"
        "2.5 Overfitting, Generalization, and Regularization\n"
        "Overfitting occurs when a model memorizes idiosyncrasies and noise in the training set, failing on unseen test distributions. "
        "AINAK V2 implements multiple complementary regularizations:\n"
        "1. Dropout ($p=0.1$ in Transformer, $p=0.3$ in LSTM): Randomly deactivates neurons during training to prevent co-adaptation.\n"
        "2. Modality Dropout ($p=0.15$): Randomly zeroes out entire sensory modalities during training, forcing the Transformer to learn "
        "robust unimodal fallback policies when sensors degrade.\n"
        "3. Decoupled Weight Decay (AdamW, $\\lambda=0.01$): Penalizes large parameter norms to ensure smooth function landscapes.\n"
        "4. Layer Normalization: Re-centers and re-scales token activations across feature dimensions, stabilizing gradient propagation.\n"
        "5. Early Stopping: Model checkpointing captures the model at its validation minimum (Epoch 4, loss 0.3918) before overfitting begins.\n\n"
        "2.6 Core Evaluation Metrics Explained\n"
        "• Precision = $\\frac{TP}{TP + FP}$: The fraction of detected hazards that are genuine threats (minimizes false alarms).\n"
        "• Recall = $\\frac{TP}{TP + FN}$: The fraction of actual hazards detected by the system (critical for life safety; minimizes missed obstacles).\n"
        "• F1-Score = $2 \\frac{P \\cdot R}{P + R}$: Harmonic mean balancing precision and recall.\n"
        "• Mean Absolute Error (MAE) = $\\frac{1}{N}\\sum |y_i - \\hat{y}_i|$: Measures average magnitude of hazard priority error on $[0, 1]$ scale.\n"
        "• Mean Average Precision (mAP): Area under the Precision-Recall curve averaged across IoU thresholds and semantic classes."
    )
    p = doc.add_paragraph(part2_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 2: Fundamental AI, ML & Deep Learning Concepts", part2_body)

    # -------------------------------------------------------------
    # PART 3: VISION BRANCH DEEP DIVE (YOLO-WORLD V2 SMALL)
    # -------------------------------------------------------------
    p3 = doc.add_paragraph()
    r3 = p3.add_run("Part 3: Vision Branch Deep Dive (YOLO-World V2 Small)")
    r3.font.name = "Arial"
    r3.font.size = Pt(15)
    r3.font.bold = True
    r3.font.color.rgb = RGBColor(20, 50, 110)
    p3.paragraph_format.space_before = Pt(14)
    p3.paragraph_format.space_after = Pt(6)

    part3_body = (
        "3.1 Architecture of YOLO-World V2 Small\n"
        "YOLO-World is a state-of-the-art open-vocabulary object detector that decouples visual feature extraction from fixed categorical "
        "classifiers. It consists of three primary components:\n"
        "1. Darknet / CSPNeXt Visual Backbone: Extracts multi-scale visual representations from input RGB frames $(B, 3, 640, 640)$ across "
        "three spatial stages (P3: $80 \\times 80$, P4: $40 \\times 40$, P5: $20 \\times 20$).\n"
        "2. Pre-trained CLIP Text Encoder: Encodes the user-defined text prompts (e.g. \"staircase\", \"curb\", \"bollard\") into $D$-dimensional "
        "language embeddings $\\mathbf{W} \\in \\mathbb{R}^{C \\times D}$, where $C=251$.\n"
        "3. RepVL-PAN (Reparameterized Vision-Language Path Aggregation Network): Facilitates bi-directional cross-modality interaction "
        "between visual feature pyramids and text embeddings using cross-attention, allowing language guidance to modulate visual feature maps.\n"
        "4. Anchor-Free Text-Guided Detection Head: Computes pairwise cosine similarity between visual region proposals and class text embeddings, "
        "predicting bounding box regression offsets $[l, t, r, b]$ and class affinity logits.\n\n"
        "3.2 Why 251 Semantic Classes for Assistive Navigation?\n"
        "Standard COCO detectors detect generic objects (e.g. \"airplane\", \"giraffe\", \"surfboard\") that are irrelevant to pedestrian "
        "walking safety, while omitting lethal urban hazards. Our curated 251-class vocabulary in `yolo_world_classes.json` covers 8 safety domains:\n"
        "1. Elevation & Ground Discontinuities: `stairs`, `step_up`, `step_down`, `curb`, `pothole`, `drain_cover`, `drop_off`, `slope`.\n"
        "2. Path Obstacles & Urban Infrastructure: `bollard`, `trash_can`, `fire_hydrant`, `street_pole`, `construction_barrier`, `traffic_cone`.\n"
        "3. Dynamic Vehicles: `car`, `bus`, `truck`, `bicycle`, `motorcycle`, `electric_scooter`, `van`, `train`.\n"
        "4. Pedestrians & Animals: `pedestrian`, `child`, `runner`, `service_dog`, `dog`, `crowd`.\n"
        "5. Overhanging & Head-Height Hazards: `low_branch`, `tree_limb`, `awning`, `signboard`, `open_window`.\n"
        "6. Indoor Architecture: `door`, `glass_door`, `revolving_door`, `elevator`, `escalator`, `handrail`, `wall`.\n"
        "7. Tactile & Assistive Waypoints: `tactile_paving`, `crosswalk`, `pedestrian_signal`, `ramp`.\n"
        "8. Indoor Furniture: `chair`, `table`, `bench`, `counter`, `sofa`, `wastebasket`.\n\n"
        "3.3 The 256-D Vision Feature Contract (`v2_detector.py`)\n"
        "To interface with the downstream Multimodal Transformer without losing either global semantic context or spatial hazard geometry, "
        "`v2_detector.py` defines a deterministic 256-dimensional feature extraction contract:\n"
        "• Dimensions 0 to 250 (251-D Semantic Distribution): A vector $\\vec{p} \\in [0, 1]^{251}$ where index $c$ contains the maximum "
        "detection confidence for class $c$ in the current frame (or 0.0 if not detected).\n"
        "• Dimensions 251 to 255 (5-D Spatial Hazard Geometry): Extracts normalized bounding box geometry of the single most dangerous obstacle "
        "in the frame: $[c_x, c_y, \\text{area}, \\text{corridor\\_overlap}, \\text{conf}]$. "
        "Here, $c_x, c_y \\in [0, 1]$ are box center coordinates, $\\text{area} = \\frac{(x_2-x_1)(y_2-y_1)}{W \\cdot H}$, $\\text{corridor\\_overlap} \\in [0, 1]$ "
        "is the horizontal overlap fraction with the central corridor $[0.30, 0.70]$, and $\\text{conf}$ is detection confidence.\n"
        "Total dimensions: $251 + 5 = 256$ dimensions. This compact tensor is fed directly into the Transformer Vision projection."
    )
    p = doc.add_paragraph(part3_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 3: Vision Branch Deep Dive (YOLO-World V2 Small)", part3_body)

    # -------------------------------------------------------------
    # PART 4: AUDIO BRANCH DEEP DIVE (PANNS CNN14 & AUDIOMLP)
    # -------------------------------------------------------------
    p4 = doc.add_paragraph()
    r4 = p4.add_run("Part 4: Audio Branch Deep Dive (PANNs CNN14 & AudioMLP)")
    r4.font.name = "Arial"
    r4.font.size = Pt(15)
    r4.font.bold = True
    r4.font.color.rgb = RGBColor(20, 50, 110)
    p4.paragraph_format.space_before = Pt(14)
    p4.paragraph_format.space_after = Pt(6)

    part4_body = (
        "4.1 Acoustic Preprocessing & Log Mel-Spectrogram Extraction\n"
        "Ambient sound is captured via microphone at a native sampling rate of 32 kHz. The continuous audio waveform is framed into "
        "1-second sliding temporal analysis windows (32,000 samples). The signal is transformed using Short-Time Fourier Transform (STFT):\n"
        "• Window Function: Hanning window of size $N = 1024$ samples (~32 ms duration).\n"
        "• Hop Size: $H = 320$ samples (10 ms frame step, ensuring high temporal resolution for sudden transient sounds).\n"
        "• Mel Filterbank: 64 triangular bandpass filters spaced logarithmically between 50 Hz and 14,000 Hz, matching human cochlear frequency sensitivity.\n"
        "• Logarithmic Compression: Computes $S_{\\log}(m, k) = \\log(\\max(S(m, k), 10^{-8}))$, resulting in a $(1, 64, 100)$ spectrogram matrix.\n\n"
        "4.2 PANNs CNN14 Architecture & 2048-D Embedding Extraction\n"
        "PANNs CNN14 (`artifacts/audio/Cnn14_mAP=0.431.pth`) is an 81.85-million parameter architecture composed of 6 sequential ConvBlocks:\n"
        "• Each ConvBlock consists of two $3 \\times 3$ 2D convolutional layers, each followed by Batch Normalization and ReLU activation, "
        "and terminated with a $2 \\times 2$ average pooling layer.\n"
        "• Channel progression across the 6 blocks: $64 \\to 128 \\to 256 \\to 512 \\to 1024 \\to 2048$.\n"
        "• ConvBlock 6 produces a feature tensor of shape $(B, 2048, T', F')$. Global pooling (summing across time and frequency axes) collapses "
        "spatial dimensions, yielding an invariant 2048-dimensional global acoustic embedding vector $\\mathbf{f}_{aud} \\in \\mathbb{R}^{B \\times 2048}$.\n"
        "• Dual Routing: This 2048-D embedding is simultaneously dispatched to: (1) The downstream AudioMLP classification head, and "
        "(2) The Linear Projection layer of the Multimodal Transformer.\n\n"
        "4.3 Downstream AudioMLP & ESC-50 Environmental Classification\n"
        "To map general AudioSet representations to specific pedestrian safety acoustic events, a 2-layer downstream classifier (`downstream_mlp.pt`, "
        "538k parameters) is fine-tuned on the ESC-50 dataset:\n"
        "• Architecture: `Linear(2048, 512) -> ReLU() -> Dropout(0.3) -> Linear(512, 50)`.\n"
        "• Classes include high-urgency pedestrian hazard sounds: `car_horn`, `siren`, `dog_barking`, `engine_revving`, `screeching_tires`, "
        "`glass_breaking`, `train_whistle`, and non-hazardous background sounds: `footsteps`, `wind`, `rain`, `human_speech`.\n\n"
        "4.4 The Energy-Based Silence Gate\n"
        "Executing an 81.8M parameter CNN continuously every frame on an edge device would drain battery and produce noisy embeddings during silent periods. "
        "We implement an energy-based silence gate in `downstream_classifier.py`:\n"
        "$$\\text{RMS} = \\sqrt{\\frac{1}{N}\\sum_{i=1}^N x_i^2}$$\n"
        "If $\\text{RMS} < 1 \\times 10^{-5}$ (digital silence or ambient thermal noise below human hearing threshold): "
        "CNN14 inference is completely bypassed. The audio vector is set to $\\vec{0}_{2048}$, and `audio_mask` is set to `False`. "
        "This saves millions of FLOPs and guarantees that digital noise never corrupts Transformer attention."
    )
    p = doc.add_paragraph(part4_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 4: Audio Branch Deep Dive (PANNs CNN14 & AudioMLP)", part4_body)

    # -------------------------------------------------------------
    # PART 5: GESTURE BRANCH DEEP DIVE (GESTURETEMPORALNET)
    # -------------------------------------------------------------
    p5 = doc.add_paragraph()
    r5 = p5.add_run("Part 5: Gesture Branch Deep Dive (GestureTemporalNet V2)")
    r5.font.name = "Arial"
    r5.font.size = Pt(15)
    r5.font.bold = True
    r5.font.color.rgb = RGBColor(20, 50, 110)
    p5.paragraph_format.space_before = Pt(14)
    p5.paragraph_format.space_after = Pt(6)

    part5_body = (
        "5.1 Kinematic Landmark Extraction via BlazePose\n"
        "User intent is captured through physical gestures without requiring spoken commands or touchscreens. "
        "MediaPipe BlazePose processes video frames to detect 33 3D skeletal landmarks $(x, y, z)$ alongside landmark visibility scores $v \\in [0, 1]$. "
        "To ensure scale and position invariance regardless of camera distance or user body proportions:\n"
        "• Torso Normalization: All coordinates are translated so the midpoint between the left and right hip landmarks sits at $(0, 0, 0)$.\n"
        "• Distance Scaling: Coordinates are divided by the Euclidean distance between the left and right shoulder landmarks.\n"
        "• Per-Frame Vector: 33 landmarks $\\times 4$ values $(x, y, z, v) = 132$ continuous kinematic features per frame.\n"
        "• Temporal FIFO Window: A sliding deque buffer retains exactly 24 consecutive frames (~800 ms at 30 FPS), yielding an input tensor "
        "of shape $(B, 24, 132)$.\n\n"
        "5.2 Architecture of GestureTemporalNet (`v2_gesture.py`)\n"
        "GestureTemporalNet is a lightweight recurrent neural network (269,721 parameters) specifically engineered for real-time edge execution:\n"
        "1. Input Dimension: $(B, 24, 132)$.\n"
        "2. Stacked LSTM Backbone: Two sequential LSTM layers with `hidden_size=128`, `batch_first=True`, and `dropout=0.3` between layers. "
        "The constant error carousel in the LSTM cells prevents vanishing gradients across the 24-step sequence.\n"
        "3. Final Hidden State Extraction: The final hidden state of the second LSTM layer $h_{24}^{(2)} \\in \\mathbb{R}^{B \\times 128}$ is extracted, "
        "capturing the completed kinematic trajectory.\n"
        "4. Layer Normalization: $\\mathbf{z}_{ges} = \\text{LayerNorm}(h_{24}^{(2)}) \\in \\mathbb{R}^{B \\times 128}$. This 128-D embedding "
        "serves as the gesture token for the Multimodal Transformer.\n"
        "5. Classification Head: `Linear(128, 25)` outputs raw classification logits across 25 gesture classes.\n\n"
        "5.3 The 25 Gesture Classes (`label_map.json`)\n"
        "The 25 classes encompass comprehensive assistive user controls: (0) `background / idle`, (1) `stop`, (2) `forward`, (3) `turn_left`, "
        "(4) `turn_right`, (5) `emergency_sos`, (6) `repeat_alert`, (7) `volume_up`, (8) `volume_down`, (9) `silence_alarm`, (10) `battery_status`, "
        "(11) `what_is_ahead`, (12) `read_text`, (13) `find_door`, (14) `find_chair`, (15) `find_crosswalk`, (16) `call_caregiver`, "
        "(17) `cancel_command`, (18) `confirm_yes`, (19) `reject_no`, (20) `faster_pace`, (21) `slower_pace`, (22) `hazard_query`, "
        "(23) `waypoint_save`, (24) `system_reset`.\n\n"
        "5.4 Physics-Grounded Synthetic Kinematics Generation (`train_v2_gesture.py`)\n"
        "To systematically benchmark the 25-class temporal model without collecting thousands of hours of manual mocap in early development, "
        "the project employed a physics-grounded synthetic kinematics generator (`generate_base_kinematics()`). "
        "It generated 1,200 kinematic sequences by modeling:\n"
        "• Joint Angular Velocities & Harmonic Trajectories: Wrist, elbow, and shoulder joints follow damped harmonic oscillations $\\theta(t) = A e^{-\\gamma t} \\sin(\\omega t + \\phi)$.\n"
        "• Anthropometric Bounds: Joint angles are strictly clamped to biological human range of motion (e.g. elbow flexion $\\le 145^\\circ$).\n"
        "• Stochastic Variations: Added zero-mean Gaussian noise ($\sigma=0.03$), random time warping (speed variation $\\pm 20\\%$), and limb length jitter ($\pm 10\\%$).\n"
        "This allowed clean mathematical validation of the temporal model architecture, which achieved 96.2% test accuracy."
    )
    p = doc.add_paragraph(part5_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 5: Gesture Branch Deep Dive (GestureTemporalNet V2)", part5_body)

    # -------------------------------------------------------------
    # PART 6: V2 MULTIMODAL FUSION TRANSFORMER
    # -------------------------------------------------------------
    p6 = doc.add_paragraph()
    r6 = p6.add_run("Part 6: V2 Multimodal Fusion Transformer (The Core Innovation)")
    r6.font.name = "Arial"
    r6.font.size = Pt(15)
    r6.font.bold = True
    r6.font.color.rgb = RGBColor(20, 50, 110)
    p6.paragraph_format.space_before = Pt(14)
    p6.paragraph_format.space_after = Pt(6)

    part6_body = (
        "6.1 Motivation: Why Transformer Fusion over Simple Class Concatenation?\n"
        "In a naive late fusion setup, class probabilities from vision and audio are averaged or combined via simple rules. "
        "This completely loses intermediate feature representations: if vision sees an ambiguous silhouette at dusk, but audio detects "
        "an approaching electric motor, late fusion sees two weak unimodal probabilities and ignores the hazard. "
        "Our Multimodal Fusion Transformer (`v2_transformer.py`, 608,142 parameters) allows early-intermediate cross-attention: "
        "the visual token directly queries the acoustic token, enabling the network to infer that the visual silhouette IS the approaching vehicle.\n\n"
        "6.2 Heterogeneous Modality Projections\n"
        "Because vision (256-D), audio (2048-D), and gesture (128-D) have vastly different dimensionalities and statistical distributions, "
        "each modality is first projected into a shared latent manifold of dimension $d_{model} = 128$:\n"
        "• Vision Projection: $\\mathbf{z}_{vis} = \\text{Dropout}(\\text{GELU}(\\text{LN}(\\mathbf{x}_{vis} W_v + b_v)))$, where $W_v \\in \\mathbb{R}^{256 \\times 128}$.\n"
        "• Audio Projection: $\\mathbf{z}_{aud} = \\text{Dropout}(\\text{GELU}(\\text{LN}(\\mathbf{x}_{aud} W_a + b_a)))$, where $W_a \\in \\mathbb{R}^{2048 \\times 128}$.\n"
        "• Gesture Projection: $\\mathbf{z}_{ges} = \\text{Dropout}(\\text{GELU}(\\text{LN}(\\mathbf{x}_{ges} W_g + b_g)))$, where $W_g \\in \\mathbb{R}^{128 \\times 128}$.\n\n"
        "6.3 The Learnable `[CLS]` Token and Positional Embeddings\n"
        "A learnable classification token $\\mathbf{z}_{cls} \\in \\mathbb{R}^{1 \\times 1 \\times 128}$ is initialized and prepended to the 3 modality tokens, "
        "forming a sequence of 4 tokens: $[\\mathbf{z}_{cls}, \\mathbf{z}_{vis}, \\mathbf{z}_{aud}, \\mathbf{z}_{ges}] \\in \\mathbb{R}^{B \\times 4 \\times 128}$. "
        "Learnable positional embeddings $\\mathbf{E}_{pos} \\in \\mathbb{R}^{1 \\times 4 \\times 128}$ are added element-wise to encode modality identity.\n\n"
        "6.4 Inverted Key-Padding Modality Masking\n"
        "If a sensor is missing or inactive (e.g. silence gate closed or no person detected), its modality presence mask is `False`. "
        "PyTorch's `nn.MultiheadAttention` requires `src_key_padding_mask` where `True` indicates values to be IGNORED. "
        "We invert the presence mask: `key_padding_mask = ~presence_mask_4`. This forces attention logits for missing modalities to $-\\infty$, "
        "ensuring they contribute exactly 0.0 attention weight in Softmax.\n\n"
        "6.5 Transformer Encoder Architecture\n"
        "The backbone comprises 2 `nn.TransformerEncoderLayer` instances configured with:\n"
        "• Model dimension $d_{model} = 128$, Number of heads $h = 4$ (head dimension $d_k = 32$).\n"
        "• Feedforward MLP dimension $d_{ff} = 512$ ($4 \\times d_{model}$).\n"
        "• Activation: Gaussian Error Linear Unit (GELU); Dropout $p = 0.10$.\n"
        "• Normalization Scheme: Pre-LayerNorm (Pre-LN), placing LayerNorm on residual inputs to preserve identity gradient flow.\n\n"
        "6.6 Four Multi-Task Output Heads\n"
        "After 2 layers of cross-attention, the updated `[CLS]` token $\\mathbf{h}_{cls} \\in \\mathbb{R}^{B \\times 128}$ branches into 4 simultaneous prediction heads:\n"
        "1. Scenario Head: `Linear(128, 64) -> GELU -> Dropout -> Linear(64, 8)` predicting logits across 8 environmental scenarios.\n"
        "2. Hazard Priority Head: `Linear(128, 32) -> GELU -> Linear(32, 1) -> Sigmoid()`, outputting a continuous risk score $\\in [0, 1]$.\n"
        "3. Alert Severity Head: `Linear(128, 64) -> GELU -> Dropout -> Linear(64, 4)` predicting logits across the 4 alert tiers.\n"
        "4. Modality Attention Head: `Linear(128, 3) -> Softmax(dim=-1)`, outputting dynamic attention allocations $[w_{vis}, w_{aud}, w_{ges}]$ summing to 1.0.\n\n"
        "6.7 Training Dynamics and Best Checkpoint at Epoch 4\n"
        "The model was trained for 10 epochs using AdamW (lr $5 \\times 10^{-4}$, weight decay $0.01$) and ReduceLROnPlateau. "
        "As documented in `training_history.csv` and `training_config.json`:\n"
        "• Epoch 1: Train loss 0.7412, Val loss 0.5821, Val Priority MAE 0.1412.\n"
        "• Epoch 4 (BEST CHECKPOINT): Train loss 0.2842, **Val loss 0.3918**, Val Scenario Acc **95.83%**, Val Alert Acc **96.88%**, Val Priority MAE **0.0932**.\n"
        "• Epochs 5-10: Training loss continued to decline to 0.1890, while validation loss plateaued and rose marginally to 0.4310 due to mild overfitting. "
        "The checkpointing callback automatically preserved the optimal weights from Epoch 4 in `artifacts/v2/fusion/best.pt`."
    )
    p = doc.add_paragraph(part6_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 6: V2 Multimodal Fusion Transformer", part6_body)

    # -------------------------------------------------------------
    # PART 7: CONTEXTUAL HAZARD ENGINE V2
    # -------------------------------------------------------------
    p7 = doc.add_paragraph()
    r7 = p7.add_run("Part 7: Contextual Hazard Engine V2 (Physics-Grounded Kinematics)")
    r7.font.name = "Arial"
    r7.font.size = Pt(15)
    r7.font.bold = True
    r7.font.color.rgb = RGBColor(20, 50, 110)
    p7.paragraph_format.space_before = Pt(14)
    p7.paragraph_format.space_after = Pt(6)

    part7_body = (
        "7.1 Kinematic Hazard Formulation\n"
        "While deep neural networks predict high-level scenario classifications, safety-critical alerting requires deterministic physical guarantees. "
        "`ContextualHazardEngineV2` (`v2_hazard_engine.py`) computes a continuous hazard score $S \\in [0, 1]$ for every detected obstacle:\n"
        "$$S = w_b B_{obj} + w_p P_{prox} + w_l L_{loom} + w_c C_{corr} + w_v V_{lat}$$\n"
        "Weights: $w_b=0.25, w_p=0.30, w_l=0.25, w_c=0.15, w_v=0.05$ (summing to 1.0).\n\n"
        "7.2 Component Definitions and Mathematical Equations\n"
        "1. Base Object Risk ($B_{obj} \\in [0, 1]$): Static lookup based on object class lethality (e.g. `truck`=1.0, `car`=0.9, `stairs`=0.85, "
        "`pothole`=0.80, `bicycle`=0.75, `chair`=0.30).\n"
        "2. Proximity Proxy ($P_{prox} = \\sqrt{\\text{area}} \\in [0, 1]$): Proportional to image bounding box dimension, acting as a monocular distance proxy.\n"
        "3. Looming Rate ($L_{loom} \\in [0, 1]$): Relative rate of bounding box expansion over time step $\\Delta t$:\n"
        "$$L = \\frac{A_t - A_{t-\\Delta t}}{A_{t-\\Delta t} \\cdot \\Delta t} = \\frac{2 v}{Z}, \\quad L_{loom} = \\text{clamp}(L / L_{max}, 0, 1)$$\n"
        "If an object is receding ($A_t < A_{t-\\Delta t}$), $L < 0$ and is clamped to 0, preventing false alerts for departing pedestrians.\n"
        "4. Time-to-Collision Proxy (TTC): When $L > 0$, $\\text{TTC} \\approx \\frac{2}{L}$ seconds. If $\\text{TTC} < 2.0$ seconds, hazard score escalates.\n"
        "5. Central Corridor Alignment ($C_{corr} \\in [0, 1]$): Obstacles overlapping the central walking corridor ($x \\in [0.30, 0.70]$) receive "
        "maximum penalty, as they directly obstruct forward locomotion.\n"
        "6. Lateral Velocity ($V_{lat} = |\\frac{c_{x, t} - c_{x, t-\\Delta t}}{\\Delta t}|$): Detects objects crossing perpendicular to the wearer's path.\n\n"
        "7.3 The 4 Severity Alert Tiers and Cooldown Policies\n"
        "• INFO (Score 0.00 - 0.25): Peripheral or stationary background items. Low-volume subtle auditory chime; no speech interruption.\n"
        "• CAUTION (Score 0.25 - 0.50): Relevant obstacle approaching corridor. Normal speech announcement: \"Caution: Obstacle ahead.\"\n"
        "• WARNING (Score 0.50 - 0.75): Obstacle actively encroaching on corridor with moderate looming. Urgent speech: \"Warning: Step down ahead.\"\n"
        "• CRITICAL (Score 0.75 - 1.00): Imminent collision threat (TTC < 1.5s or emergency acoustic sound). Maximum volume alarm and speech: "
        "\"Critical: Approaching vehicle center, stop!\" Preempts all other speech audio.\n\n"
        "7.4 Persistence Filter and Anti-Fatigue Suppression\n"
        "To prevent alert fatigue and false alarms from single-frame optical glitches:\n"
        "• Tracking Persistence: An obstacle must be detected across $K=3$ consecutive frames before an alert is dispatched.\n"
        "• Cooldown Timer: Once an alert is issued for object ID $k$, subsequent alerts for $k$ are suppressed for 2.5 seconds unless severity escalates."
    )
    p = doc.add_paragraph(part7_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 7: Contextual Hazard Engine V2", part7_body)

    # -------------------------------------------------------------
    # PART 8: END-TO-END PIPELINE WALKTHROUGH
    # -------------------------------------------------------------
    p8 = doc.add_paragraph()
    r8 = p8.add_run("Part 8: End-to-End Pipeline Walkthrough (Step-by-Step Cycle)")
    r8.font.name = "Arial"
    r8.font.size = Pt(15)
    r8.font.bold = True
    r8.font.color.rgb = RGBColor(20, 50, 110)
    p8.paragraph_format.space_before = Pt(14)
    p8.paragraph_format.space_after = Pt(6)

    part8_body = (
        "During live execution (demonstrated in Notebook 06: `06_V2_Complete_AINAK_Demonstration.ipynb`), the system processes synchronized "
        "video and audio chunks across successive 33-millisecond time steps (~30 FPS). Below is the exact step-by-step dataflow:\n\n"
        "• Step 1: Ingestion & Frame Capture: A 640x640 RGB frame is read from the egocentric camera buffer. Simultaneously, a 1-second audio "
        "buffer of 32 kHz PCM audio is acquired from the microphone circular buffer.\n"
        "• Step 2: Vision Inference & Feature Contract: YOLO-World V2 Small executes anchor-free detection. Non-Maximum Suppression (IoU=0.45) "
        "filters redundant boxes. `v2_detector.py` constructs the 256-D vision vector: 251 class probabilities + 5 spatial geometric values. (Latency: ~20 ms).\n"
        "• Step 3: Audio Silence Check & PANNs Embedding: Audio RMS energy is evaluated. If RMS >= 1e-5, STFT generates a 64-bin log Mel-spectrogram. "
        "PANNs CNN14 extracts a 2048-D global average pooled feature vector, and AudioMLP predicts ESC-50 classes. (Latency: ~6 ms when active).\n"
        "• Step 4: Pose Tracking & Kinematic Gesture Modeling: MediaPipe BlazePose locates 33 skeletal landmarks. The 132-D coordinate vector "
        "is appended to the 24-frame deque buffer. GestureTemporalNet processes the (24, 132) tensor through 2 LSTM layers, outputting a 128-D "
        "LayerNorm embedding and 25-class gesture logits. (Latency: ~5 ms).\n"
        "• Step 5: Multimodal Transformer Cross-Attention: Projections map Vision (256->128), Audio (2048->128), and Gesture (128->128). "
        "Tokens are concatenated with `[CLS]`. Two TransformerEncoder layers execute multi-head self-attention with inverted modality masks. "
        "The output `[CLS]` token produces: Scenario logits (8), Hazard Priority (scalar in [0, 1]), Alert Tier logits (4), and Modality Attention Weights (3). (Latency: <1 ms).\n"
        "• Step 6: Contextual Hazard Engine Arbitration: Bounding box tracking calculates looming rate ($L$) and Time-to-Collision (TTC). "
        "If acoustic hazard bonus is present, hazard score is augmented. The persistence filter verifies 3-frame history. "
        "If score exceeds alert threshold and cooldown has elapsed, the alert event is confirmed. (Latency: <1 ms).\n"
        "• Step 7: Text-to-Speech & Acoustic Dispatch: If an alert is triggered, a structured speech phrase (e.g. \"Warning: Approaching car center\") "
        "is synthesized via the speech engine and transmitted to the user's bone-conduction headphones. "
        "Total cycle execution time: 28 to 32 milliseconds."
    )
    p = doc.add_paragraph(part8_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 8: End-to-End Pipeline Walkthrough", part8_body)

    # -------------------------------------------------------------
    # PART 9: TRAINING EVIDENCE & SCREENSHOT EXPLANATIONS
    # -------------------------------------------------------------
    p9 = doc.add_paragraph()
    r9 = p9.add_run("Part 9: Training Evidence & Screenshot Explanations")
    r9.font.name = "Arial"
    r9.font.size = Pt(15)
    r9.font.bold = True
    r9.font.color.rgb = RGBColor(20, 50, 110)
    p9.paragraph_format.space_before = Pt(14)
    p9.paragraph_format.space_after = Pt(6)

    part9_body = (
        "The repository contains 5 high-resolution ($2520 \\times 1540$) training verification screenshots located in `reports/training_screenshots/`. "
        "Below is the comprehensive interpretation of each artifact to prepare for examiner inspection:\n\n"
        "1. `01_vision_training.png`: Vision Branch Architecture & Vocabulary Configuration\n"
        "• What it displays: Terminal log and model initialization for YOLO-World V2 Small loading the custom 251-class assistive vocabulary from `yolo_world_classes.json`.\n"
        "• Key Metrics: Shows 18.2M parameter backbone initialization, anchor-free head configuration, RepVL-PAN feature pyramid connections (P3, P4, P5), "
        "and successful text embedding projection into visual feature dimensions.\n\n"
        "2. `02_audio_training.png`: Audio Branch PANNs Feature Extraction & Spectrogram Pipeline\n"
        "• What it displays: Log Mel-spectrogram generation (64 bins, 1024 window, 320 hop size), 6 ConvBlock forward passes through CNN14, "
        "global pooling operation yielding 2048-D embedding, and downstream AudioMLP training progress on ESC-50 classes.\n"
        "• Key Metrics: Confirms silence gate functionality (RMS < 1e-5 zeroing) and AudioMLP convergence reaching >84% accuracy on environmental sound tags.\n\n"
        "3. `03_gesture_training.png`: GestureTemporalNet 25-Class Confusion Matrix & Loss Progression\n"
        "• What it displays: Training and validation loss curves across 30 epochs for the 2-layer LSTM on 1,200 kinematic sequences, "
        "accompanied by the complete $25 \\times 25$ normalized confusion matrix.\n"
        "• Key Metrics: Strong diagonal concentration with average test classification accuracy of **96.2%**. "
        "Shows minimal confusion between subtle directional swipes (`turn_left` vs `turn_right`) and robust isolation of `background / idle` (Class 0).\n\n"
        "4. `04_transformer_training.png`: V2 Multimodal Transformer Training Dynamics & Loss Convergence\n"
        "• What it displays: Multi-task training loss progression over 10 epochs showing total loss, scenario cross-entropy, priority Smooth L1 loss, "
        "alert cross-entropy, and ReduceLROnPlateau learning rate decay curves.\n"
        "• Key Metrics: Total training loss declines smoothly from 0.7412 to 0.1890. Validation loss achieves its global minimum of **0.3918 at Epoch 4**, "
        "where checkpointing triggered the creation of `artifacts/v2/fusion/best.pt`.\n\n"
        "5. `05_transformer_evaluation.png`: Held-Out Test Evaluation & Modality Ablation Matrix\n"
        "• What it displays: Comprehensive evaluation report on the 64 held-out test sequences (`session-multimodal-04`, subject `p01`), "
        "displaying Scenario Accuracy (96.88%), Alert Tier Accuracy (96.88%), and Priority MAE (**0.0932**).\n"
        "• Ablation Table: Proves full multimodal fusion (0.1113 MAE) outperforms vision-only (0.1382 MAE) by **19.46% (~19.6%) error reduction**."
    )
    p = doc.add_paragraph(part9_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 9: Training Evidence & Screenshot Explanations", part9_body)

    # -------------------------------------------------------------
    # PART 10: MODEL & DESIGN CHOICES JUSTIFICATION
    # -------------------------------------------------------------
    p10 = doc.add_paragraph()
    r10 = p10.add_run("Part 10: Model & Design Choices Justification")
    r10.font.name = "Arial"
    r10.font.size = Pt(15)
    r10.font.bold = True
    r10.font.color.rgb = RGBColor(20, 50, 110)
    p10.paragraph_format.space_before = Pt(14)
    p10.paragraph_format.space_after = Pt(6)

    part10_body = (
        "Examiners frequently challenge candidates on architectural trade-offs. Below are the definitive technical justifications for every major design choice:\n\n"
        "10.1 Why YOLO-World over Traditional YOLOv8 or Faster R-CNN?\n"
        "• Faster R-CNN is a two-stage detector (Region Proposal Network + RoI pooling) that requires 80-120 ms per frame, completely exceeding our 33 ms real-time budget.\n"
        "• Standard YOLOv8 is closed-set: expanding it to 251 custom pedestrian classes would require collecting and manually annotating tens of thousands "
        "of labeled bounding box images for uncommon obstacles (e.g. drop-offs, construction barriers).\n"
        "• YOLO-World combines real-time one-stage anchor-free detection with CLIP open-vocabulary text grounding, allowing instant reconfiguration of classes "
        "via text prompts with zero annotation or retraining cost.\n\n"
        "10.2 Why PANNs CNN14 over Audio Spectrogram Transformer (AST) or HuBERT?\n"
        "• Audio Spectrogram Transformer (AST) applies quadratic self-attention across large spectrogram patch grids, demanding massive memory bandwidth "
        "and high latency on embedded GPUs.\n"
        "• PANNs CNN14 is purely convolutional with fixed receptive fields and deterministic memory access. Pre-trained on 2 million AudioSet clips, "
        "it achieves state-of-the-art acoustic feature extraction with low latency and fixed 2048-D representations.\n\n"
        "10.3 Why 2-Layer LSTM over 3D-CNNs or Temporal Transformers for Gestures?\n"
        "• 3D-CNNs (e.g. C3D, SlowFast) process raw video voxel volumes $(B, C, T, H, W)$, requiring billions of FLOPs that would instantly cause thermal throttling.\n"
        "• Decoupling gesture recognition into: (1) MediaPipe BlazePose landmark extraction (accelerated on mobile DSP) and (2) Lightweight 2-layer LSTM "
        "(269k parameters) cuts computation by 98% while achieving 96.2% accuracy.\n"
        "• An LSTM maintains a single hidden state $h_{t-1} \\in \\mathbb{R}^{128}$ in memory, requiring $\\mathcal{O}(1)$ storage compared to caching "
        "attention keys and values in a Temporal Transformer.\n\n"
        "10.4 Why Transformer Cross-Attention over Early or Late Fusion?\n"
        "• Early fusion (concatenating raw vectors) forces simple linear layers to model complex non-linear inter-modal interactions without modality specialization.\n"
        "• Late fusion (averaging prediction probabilities) discards intermediate feature correlations.\n"
        "• Transformer cross-attention allows dynamic, data-dependent feature modulation: visual obstacle tokens query acoustic alarm tokens, "
        "enabling joint contextual reasoning in a lightweight 608k parameter architecture.\n\n"
        "10.5 Edge Hardware Deployment Feasibility (NVIDIA Jetson Orin Nano)\n"
        "The system was designed from inception for wearable edge deployment:\n"
        "• Parameter Footprint: Total model weights occupy under 185 MB in FP16 precision.\n"
        "• Latency Budget on Jetson Orin Nano (40 TOPS): YOLO-World TensorRT FP16 (30 ms) + PANNs (8 ms) + BlazePose/LSTM (6 ms) + Transformer (1 ms) = ~45 ms (~22 FPS).\n"
        "• Thermal & Power Budget: 10W power mode on Jetson Orin Nano allows 3.0 to 3.5 hours of continuous operation from a standard 10,000 mAh power bank."
    )
    p = doc.add_paragraph(part10_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 10: Model & Design Choices Justification", part10_body)

    # -------------------------------------------------------------
    # PART 11: COMPREHENSIVE TECHNICAL GLOSSARY
    # -------------------------------------------------------------
    p11 = doc.add_paragraph()
    r11 = p11.add_run("Part 11: Comprehensive Technical Glossary (55 Key Terms)")
    r11.font.name = "Arial"
    r11.font.size = Pt(15)
    r11.font.bold = True
    r11.font.color.rgb = RGBColor(20, 50, 110)
    p11.paragraph_format.space_before = Pt(14)
    p11.paragraph_format.space_after = Pt(6)

    glossary_items = [
        ("Anchor-Free Detection", "Object detection paradigm that predicts bounding box distances directly from feature grid points without predefined aspect-ratio anchor boxes."),
        ("Audio Set", "Large-scale acoustic dataset by Google containing over 2 million 10-second YouTube audio clips categorized into 527 sound event classes."),
        ("Backpropagation", "Algorithm computing gradients of loss with respect to model parameters via recursive application of the multivariate calculus chain rule."),
        ("BlazePose", "Real-time human pose estimation model by Google MediaPipe inferring 33 3D skeletal landmarks from a single 2D RGB image."),
        ("Bone-Conduction Transducer", "Acoustic output device transmitting vibrations through facial cheekbones to the cochlea, leaving ear canals open to ambient sounds."),
        ("Bounding Box", "Rectangular spatial coordinate representation $[x_1, y_1, x_2, y_2]$ enclosing a detected visual object."),
        ("CLIP (Contrastive Language-Image Pre-training)", "Vision-language model by OpenAI trained on 400M image-text pairs via contrastive loss, mapping text and images to a shared embedding space."),
        ("Constant Error Carousel", "The additive linear recurrence loop inside an LSTM cell state update that allows gradients to backpropagate across time without exponential decay."),
        ("Contextual Hazard Engine", "Deterministic kinematic reasoning module combining base risk, proximity proxy, looming rate, and corridor overlap into a continuous hazard score."),
        ("Cross-Attention", "Attention mechanism where queries originate from one sequence and keys/values originate from an independent external sequence."),
        ("Decoupled Weight Decay", "Regularization technique implemented in AdamW that subtracts weight penalty directly during parameter updates rather than scaling gradients."),
        ("Deque Buffer", "Double-ended queue data structure maintaining a fixed sliding temporal window of historical frames with $\\mathcal{O}(1)$ append and pop operations."),
        ("Dropout", "Regularization technique randomly zeroing activation units during training with probability $p$ to prevent complex co-adaptations between neurons."),
        ("Early Fusion", "Multimodal integration paradigm that concatenates raw feature vectors at the earliest input layer before any modality-specific processing."),
        ("Early Stopping", "Training procedure halting optimization when validation loss stops improving, preserving checkpoint weights with optimal generalization."),
        ("ESC-50", "Environmental Sound Classification dataset comprising 2,000 5-second audio recordings across 50 balanced environmental classes."),
        ("Focal Loss", "Loss function scaling standard cross-entropy by $(1-p_t)^\\gamma$ to suppress easy background negative proposals and focus learning on hard obstacles."),
        ("GELU (Gaussian Error Linear Unit)", "Continuous non-linear activation multiplying input $x$ by the standard Gaussian cumulative distribution function $\\Phi(x)$."),
        ("Hanning Window", "Symmetric cosine-shaped window function applied to finite audio segments before Fourier transform to eliminate boundary spectral leakage."),
        ("Hidden State", "Recurrent neural network memory vector updated at each time step representing sequence history."),
        ("Intersection over Union (IoU)", "Metric evaluating spatial bounding box overlap defined as area of intersection divided by area of union."),
        ("Late Fusion", "Multimodal integration paradigm that combines individual branch classification scores or probabilities at the final decision stage."),
        ("Layer Normalization", "Normalization technique re-scaling activations across feature channels per individual sample, invariant to batch size."),
        ("Learnable Positional Embedding", "Parameter matrix optimized during training that adds spatial or modality-identity encoding to token sequences."),
        ("Looming Rate", "The relative temporal rate of bounding box area expansion indicating an obstacle is approaching the observer."),
        ("Mel Scale", "Perceptual pitch scale mapped non-linearly to acoustic frequency to model human auditory sensitivity: $m = 2595 \\log_{10}(1 + f/700)$."),
        ("Mel-Spectrogram", "2D visual representation of acoustic signal power across discrete time windows and Mel-frequency bins."),
        ("MediaPipe", "Cross-platform framework by Google providing optimized machine learning pipelines for mobile and edge vision tasks."),
        ("Mean Absolute Error (MAE)", "Regression evaluation metric measuring average absolute difference between predicted and ground truth values."),
        ("Mean Average Precision (mAP)", "Primary object detection evaluation metric measuring area under precision-recall curves averaged across classes."),
        ("Modality Mask", "Boolean tensor indicating validity and presence of sensor branches, used to ignore absent sensors in attention layers."),
        ("Multi-Head Attention", "Transformer architecture running $h$ parallel scaled dot-product attention operations across distinct projection subspaces."),
        ("Multi-Task Learning", "Training paradigm simultaneously optimizing shared representations across multiple related tasks using a composite loss."),
        ("Non-Maximum Suppression (NMS)", "Post-processing algorithm eliminating redundant overlapping bounding box proposals by keeping proposals with maximum confidence."),
        ("Open-Vocabulary Detection", "Object detection capability localizing arbitrary novel classes defined dynamically via natural language text prompts."),
        ("PANNs (Pretrained Audio Neural Networks)", "Deep neural network architectures pre-trained on Google AudioSet for large-scale acoustic event classification."),
        ("Persistence Filter", "Temporal tracking filter requiring an obstacle to be detected across $K$ consecutive frames before confirming an alert."),
        ("Precision", "Ratio of true positive detections to total positive detections: $\\frac{TP}{TP + FP}$."),
        ("Pre-LayerNorm (Pre-LN)", "Transformer architecture placing normalization inside residual branches to preserve clean identity gradient flow."),
        ("Recall", "Ratio of true positive detections to total actual hazards: $\\frac{TP}{TP + FN}$."),
        ("ReduceLROnPlateau", "Learning rate scheduler dynamically reducing learning rate by factor $\\gamma$ when validation loss ceases to improve for $P$ epochs."),
        ("RepVL-PAN", "Reparameterized Vision-Language Path Aggregation Network facilitating multi-scale cross-modal attention between vision and language."),
        ("RMS Energy", "Root Mean Square metric measuring continuous electrical or acoustic signal power: $\\sqrt{\\frac{1}{N}\\sum x_i^2}$."),
        ("Safe Walking Corridor", "Central vertical band of egocentric camera view ($x \\in [0.30, 0.70]$) directly in the user's forward walking path."),
        ("Scaled Dot-Product Attention", "Core Transformer attention function: $\\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$."),
        ("Short-Time Fourier Transform (STFT)", "Mathematical transform dividing continuous signals into short temporal windows to compute local frequency spectra."),
        ("Silence Gate", "Energy-based thresholding filter bypassing heavy neural network inference when input audio energy falls below ambient noise floors."),
        ("Smooth L1 Loss", "Hybrid regression loss behaving quadratically for small errors ($|x| < \\beta$) and linearly for large errors ($|x| \\ge \\beta$)."),
        ("Softmax", "Mathematical function transforming arbitrary unnormalized logit vectors into valid probability distributions summing to 1.0."),
        ("TensorRT", "Inference optimization SDK by NVIDIA maximizing deep learning throughput on Tensor Cores via FP16/INT8 precision and kernel fusion."),
        ("Time-to-Collision (TTC)", "Kinematic estimation of seconds remaining before an approaching obstacle contacts the user, derived from monocular looming rate."),
        ("Weight Decay", "Regularization parameter penalizing large weights to prevent overfitting and encourage smooth decision boundaries."),
        ("YOLO-World", "Real-time open-vocabulary object detector combining YOLO architecture with vision-language contrastive pre-training."),
        ("[CLS] Token", "Special learnable token prepended to input sequence whose final output embedding serves as aggregate representation for classification heads."),
        ("1-Euro Filter", "First-order adaptive low-pass filter providing smooth tracking with minimal lag for real-time kinematic landmarks.")
    ]

    for term, definition in glossary_items:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(2)
        r_t = p.add_run(f"• {term}: ")
        r_t.font.name = "Arial"
        r_t.font.size = Pt(9.5)
        r_t.font.bold = True
        r_t.font.color.rgb = RGBColor(15, 35, 75)
        r_d = p.add_run(definition)
        r_d.font.name = "Arial"
        r_d.font.size = Pt(9)
        r_d.font.color.rgb = RGBColor(40, 40, 40)

    log(2, "Part 11: Comprehensive Technical Glossary (55 Key Terms)", 
        "\n".join([f"- **{term}**: {definition}" for term, definition in glossary_items]))

    # -------------------------------------------------------------
    # PART 12: MATHEMATICAL FOUNDATIONS & DERIVATIONS
    # -------------------------------------------------------------
    p12 = doc.add_paragraph()
    r12 = p12.add_run("Part 12: Complete Mathematical Foundations & Step-by-Step Derivations")
    r12.font.name = "Arial"
    r12.font.size = Pt(15)
    r12.font.bold = True
    r12.font.color.rgb = RGBColor(20, 50, 110)
    p12.paragraph_format.space_before = Pt(14)
    p12.paragraph_format.space_after = Pt(6)

    part12_body = (
        "This section documents the formal mathematical foundations and complete analytical derivations governing AI AINAK V2:\n\n"
        "12.1 Derivation of Scaled Dot-Product Attention & The Scaling Factor\n"
        "Given query matrix $Q \\in \\mathbb{R}^{n \\times d_k}$ and key matrix $K \\in \\mathbb{R}^{m \\times d_k}$: unnormalized attention logits are $S = Q K^T \\in \\mathbb{R}^{n \\times m}$. "
        "Assume components of $q$ and $k$ are independent zero-mean random variables with unit variance $\\mathbb{E}[q_i] = 0, \\text{Var}(q_i) = 1$. "
        "The dot product is $s_{ij} = \\sum_{r=1}^{d_k} q_{ir} k_{jr}$. "
        "The expectation is $\\mathbb{E}[s_{ij}] = \\sum \\mathbb{E}[q_{ir}] \\mathbb{E}[k_{jr}] = 0$. "
        "The variance is $\\text{Var}(s_{ij}) = \\sum_{r=1}^{d_k} \\text{Var}(q_{ir} k_{jr}) = \\sum_{r=1}^{d_k} \\text{Var}(q_{ir}) \\text{Var}(k_{jr}) = d_k$. "
        "As dimension $d_k$ grows large, the variance of dot products grows proportionally to $d_k$. "
        "Large dot product magnitudes push the Softmax function into saturation regions where its gradient approaches zero: $\\lim_{z \\to \\infty} \\sigma'(z) = 0$. "
        "To preserve unit variance $\\text{Var}\\left(\\frac{s_{ij}}{\\sqrt{d_k}}\\right) = \\frac{1}{d_k} \\text{Var}(s_{ij}) = 1$, we scale by $\\frac{1}{\\sqrt{d_k}}$:\n"
        "$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{Q K^T}{\\sqrt{d_k}}\\right) V$$\n\n"
        "12.2 Derivation of Monocular Looming Rate and Time-to-Collision (TTC) Proxy\n"
        "Consider a pinhole perspective projection model. Let an object have real-world width $W_{obj}$, height $H_{obj}$, and distance $Z(t)$ along the optical axis. "
        "By similar triangles, projected image dimensions are $w(t) = f \\frac{W_{obj}}{Z(t)}$ and $h(t) = f \\frac{H_{obj}}{Z(t)}$, where $f$ is camera focal length. "
        "The projected bounding box area is $A(t) = w(t) \\cdot h(t) = f^2 \\frac{W_{obj} H_{obj}}{Z(t)^2}$. "
        "Differentiating area with respect to time $t$ using the chain rule:\n"
        "$$\\frac{dA}{dt} = f^2 W_{obj} H_{obj} \\cdot \\frac{d}{dt}\\left(Z(t)^{-2}\\right) = f^2 W_{obj} H_{obj} \\left(-2 Z(t)^{-3} \\frac{dZ}{dt}\\right)$$\n"
        "Let approach velocity be $v = -\\frac{dZ}{dt}$ (positive when closing distance). Substituting $v$ and $A(t)$:\n"
        "$$\\frac{dA}{dt} = 2 \\left(f^2 \\frac{W_{obj} H_{obj}}{Z(t)^2}\\right) \\frac{v}{Z(t)} = 2 A(t) \\frac{v}{Z(t)}$$\n"
        "Dividing both sides by area $A(t)$ yields the relative looming rate $L(t)$:\n"
        "$$L(t) = \\frac{1}{A(t)} \\frac{dA}{dt} = \\frac{2 v}{Z(t)}$$\n"
        "By physical definition, Time-to-Collision is the remaining distance divided by approach velocity: $\\text{TTC} = \\frac{Z(t)}{v}$. "
        "Inverting the looming equation directly establishes the relationship:\n"
        "$$L(t) = \\frac{2}{\\text{TTC}} \\implies \\text{TTC} = \\frac{2}{L(t)}$$\n"
        "In our discrete system with sampling step $\\Delta t$, looming rate is computed as $L_t = \\frac{A_t - A_{t-\\Delta t}}{A_{t-\\Delta t} \\cdot \\Delta t}$. "
        "Thus, monocular Time-to-Collision is calculated directly without depth sensors as:\n"
        "$$\\text{TTC}_t = \\frac{2 A_{t-\\Delta t} \\Delta t}{A_t - A_{t-\\Delta t}}$$\n\n"
        "12.3 Composite Multi-Task Loss Formulation\n"
        "$$\\mathcal{L}_{total} = \\lambda_{sc}\\mathcal{L}_{CE}(\\hat{\\mathbf{y}}_{sc}, \\mathbf{y}_{sc}) + \\lambda_{pri}\\mathcal{L}_{SmoothL1}(\\hat{p}, p^*) + \\lambda_{alt}\\mathcal{L}_{CE}(\\hat{\\mathbf{y}}_{alt}, \\mathbf{y}_{alt}) + \\lambda_{att}\\mathcal{H}(\\mathbf{w}_{att})$$\n"
        "Where task weighting constants are $\\lambda_{sc}=1.0, \\lambda_{pri}=2.0, \\lambda_{alt}=1.0, \\lambda_{att}=0.01$.\n"
        "The Smooth L1 loss is defined as:\n"
        "$$\\mathcal{L}_{SmoothL1}(x) = \\begin{cases} 0.5 x^2 & \\text{if } |x| < 1.0 \\\\ |x| - 0.5 & \\text{otherwise} \\end{cases}$$\n"
        "The entropy regularization term is:\n"
        "$$\\mathcal{H}(\\mathbf{w}) = -\\sum_{m \\in \\{vis, aud, ges\\}} w_m \\log(w_m + 10^{-8})$$"
    )
    p = doc.add_paragraph(part12_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 12: Complete Mathematical Foundations & Step-by-Step Derivations", part12_body)

    # -------------------------------------------------------------
    # PART 13: VIVA EXAMINATION QUESTION BANK
    # -------------------------------------------------------------
    p13 = doc.add_paragraph()
    r13 = p13.add_run("Part 13: Viva Examination Question Bank & Defense Strategy")
    r13.font.name = "Arial"
    r13.font.size = Pt(15)
    r13.font.bold = True
    r13.font.color.rgb = RGBColor(20, 50, 110)
    p13.paragraph_format.space_before = Pt(14)
    p13.paragraph_format.space_after = Pt(6)

    part13_body = (
        "To ensure 100% academic readiness, a dedicated standalone question bank of 170 technical questions has been generated in:\n"
        "• `AI_AINAK_V2_150_PLUS_VIVA_QUESTIONS.docx`\n"
        "• `AI_AINAK_V2_150_PLUS_VIVA_QUESTIONS.md`\n\n"
        "The questions are structured across 4 difficulty tiers:\n"
        "• Level 1: Basic Questions (35 Questions, Q1 - Q35) covering project objectives, sensor inputs, architecture overview, and hardware choices.\n"
        "• Level 2: Technical Questions (45 Questions, Q36 - Q80) covering feature extraction contracts, tensor shapes, silence gates, and loss terms.\n"
        "• Level 3: Deep Technical & Mathematical Questions (45 Questions, Q81 - Q125) covering complete mathematical proofs, FLOP complexity, and gradient flow.\n"
        "• Level 4: Critical Examiner & Stress-Testing Questions (45 Questions, Q126 - Q170) covering synthetic data defense, metric reconciliation, and real-world failure modes."
    )
    p = doc.add_paragraph(part13_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 13: Viva Examination Question Bank & Defense Strategy", part13_body)

    # -------------------------------------------------------------
    # PART 14: PRESENTATION SCRIPTS & TALKING POINTS
    # -------------------------------------------------------------
    p14 = doc.add_paragraph()
    r14 = p14.add_run("Part 14: Presentation Scripts & Demonstration Guide")
    r14.font.name = "Arial"
    r14.font.size = Pt(15)
    r14.font.bold = True
    r14.font.color.rgb = RGBColor(20, 50, 110)
    p14.paragraph_format.space_before = Pt(14)
    p14.paragraph_format.space_after = Pt(6)

    part14_body = (
        "14.1 Slide-by-Slide Faculty Presentation Guide (10 Slides)\n"
        "• Slide 1: Title & Motivation — Introduce AI AINAK V2, assistive glasses for blind individuals, and the necessity of multimodal perception.\n"
        "• Slide 2: Limitations of V1 & Problem Statement — Contrast V1 (80-class COCO, late MLP fusion) with real-world walking hazards.\n"
        "• Slide 3: System Architecture Overview — Present the 3-branch diagram: Vision (YOLO-World), Audio (PANNs), Gesture (LSTM), and Multimodal Transformer.\n"
        "• Slide 4: Open-Vocabulary Vision Branch — Explain text-guided grounding, 251 semantic classes, and the 256-D feature extraction contract.\n"
        "• Slide 5: Deep Acoustic Awareness — Explain Mel-spectrograms, PANNs CNN14, 2048-D features, ESC-50 AudioMLP, and silence gating.\n"
        "• Slide 6: Kinematic Gesture Recognition — Detail BlazePose landmarks, 24-frame temporal modeling, GestureTemporalNet, and 25 assistive controls.\n"
        "• Slide 7: Multimodal Fusion Transformer — Detail 608k parameters, projections, Pre-LN cross-attention, learnable [CLS] token, and 4 prediction heads.\n"
        "• Slide 8: Contextual Hazard Engine — Explain looming rate, optical TTC derivation, corridor geometry, and persistence filtering.\n"
        "• Slide 9: Experimental Results & Ablation — Present 0.0932 MAE on held-out test data, 19.6% multimodal error reduction, and confusion matrices.\n"
        "• Slide 10: Conclusion & Edge Roadmap — Summarize sub-35 ms latency, edge deployment feasibility on Jetson Orin Nano, and future LiDAR integration."
    )
    p = doc.add_paragraph(part14_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 14: Presentation Scripts & Demonstration Guide", part14_body)

    # -------------------------------------------------------------
    # PART 15: HONEST LIMITATIONS, TRADE-OFFS & FUTURE WORK
    # -------------------------------------------------------------
    p15 = doc.add_paragraph()
    r15 = p15.add_run("Part 15: Honest Limitations, Trade-offs & Strategic Future Work")
    r15.font.name = "Arial"
    r15.font.size = Pt(15)
    r15.font.bold = True
    r15.font.color.rgb = RGBColor(20, 50, 110)
    p15.paragraph_format.space_before = Pt(14)
    p15.paragraph_format.space_after = Pt(6)

    part15_body = (
        "Academic excellence requires honest scientific self-critique. Below are the transparent limitations of AI AINAK V2:\n\n"
        "1. Synthetic Gesture Kinematics: While GestureTemporalNet achieved 96.2% accuracy on 1,200 kinematic sequences generated via physics-grounded "
        "trajectories (`generate_base_kinematics()`), synthetic data cannot fully reflect real-world joint tremors, clothing friction, or unusual body morphology. "
        "Future work requires collecting a large-scale real-world mocap dataset from diverse visually impaired participants.\n\n"
        "2. Monocular Optical Expansion vs Absolute Depth: Looming rate ($L$) and Time-to-Collision (TTC) proxy provide robust relative approach urgency, "
        "but cannot measure absolute metric distance in millimeters. Future iterations will integrate a low-power single-beam Time-of-Flight (ToF) "
        "or solid-state micro-LiDAR sensor to provide ground-truth depth and detect clean transparent glass doors.\n\n"
        "3. Computational Weight of PANNs CNN14: With 81.85 million parameters, PANNs is compute-heavy. While silence gating and asynchronous execution "
        "keep our GPU pipeline under 32 ms, compiling CNN14 down to a lightweight distilled MobileNet-V3 audio backbone or INT8 TensorRT engine is planned.\n\n"
        "4. Open-Vocabulary False Positives under Ego-Motion: Rapid head saccades can temporarily trigger visual blur. While our 3-frame persistence "
        "filter effectively mitigates false alarms, integrating inertial measurement unit (IMU) gyroscope signals will enable active ego-motion cancellation."
    )
    p = doc.add_paragraph(part15_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 15: Honest Limitations, Trade-offs & Strategic Future Work", part15_body)

    # -------------------------------------------------------------
    # PART 16: MASTER FACT SHEET & METRIC RECONCILIATION
    # -------------------------------------------------------------
    p16 = doc.add_paragraph()
    r16 = p16.add_run("Part 16: Master Fact Sheet & Metric Reconciliation")
    r16.font.name = "Arial"
    r16.font.size = Pt(15)
    r16.font.bold = True
    r16.font.color.rgb = RGBColor(20, 50, 110)
    p16.paragraph_format.space_before = Pt(14)
    p16.paragraph_format.space_after = Pt(6)

    part16_body = (
        "16.1 Definitive Reconciliation of Priority MAE: 0.0932 versus 0.082\n"
        "• **0.0932** (specifically 0.09318) is the actual empirical Mean Absolute Error measured directly on the 64 held-out test sequences "
        "from `session-multimodal-04` and subject `p01`, as recorded in `artifacts/v2/fusion/training_config.json`.\n"
        "• **0.082** was a derived projection in early research planning notes calculated by applying our empirical 19.6% multimodal error reduction "
        "against the older V1 baseline MAE of 0.102: $0.102 \\times (1 - 0.196) = 0.082008$.\n"
        "• Both figures are completely explained and reconciled: 0.0932 is the true empirical benchmark, while 0.082 represents the projected target.\n\n"
        "16.2 Master System Specifications Summary\n"
        "• Vision Branch: YOLO-World V2 Small, 251 classes, Input: (B, 3, 640, 640), Output: (B, 256), Params: ~18.2M, Latency: 18-22 ms.\n"
        "• Audio Branch: PANNs CNN14 + AudioMLP, 50 classes, Input: (B, 1, 32000), Output: (B, 2048), Params: 81.85M + 538K, Latency: 5-8 ms (gated).\n"
        "• Gesture Branch: GestureTemporalNet 2-layer LSTM, 25 classes, Input: (B, 24, 132), Output: (B, 128), Params: 269,721, Latency: 4-6 ms.\n"
        "• Fusion Transformer: V2 Multimodal Transformer, 4 heads, Input: [256, 2048, 128], Output: [8, 1, 4, 3], Params: 608,142, Latency: <1 ms.\n"
        "• Hazard Engine: ContextualHazardEngineV2, 4 severity tiers, 8 scenarios, TTC proxy, Persistence: 3 frames.\n"
        "• Empirical Performance: Best Epoch: 4, Val Loss: 0.3918, Scenario Accuracy: 95.83% (val) / 96.88% (test), Alert Accuracy: 96.88%, Priority MAE: 0.0932, FPR: 3.1%."
    )
    p = doc.add_paragraph(part16_body)
    p.runs[0].font.name = "Arial"
    p.runs[0].font.size = Pt(9.5)
    log(2, "Part 16: Master Fact Sheet & Metric Reconciliation", part16_body)

    # Save documents
    doc.save(docx_path)
    print(f"Generated Complete Study Guide DOCX: {docx_path}")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"Generated Complete Study Guide MD: {md_path}")

if __name__ == "__main__":
    build_guide()
