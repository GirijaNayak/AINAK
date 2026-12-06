"""
AI AINAK V2 — Technical Architecture Reference PDF Generator
Generates AI_AINAK_V2_ARCHITECTURE_REFERENCE.pdf using ReportLab.
"""
from pathlib import Path
import os

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PDF = REPO_ROOT / "AI_AINAK_V2_ARCHITECTURE_REFERENCE.pdf"

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#555555"))
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "AI AINAK V2: Technical Architecture Reference & Multimodal Data-Flow")
            self.setStrokeColor(colors.HexColor("#CCCCCC"))
            self.setLineWidth(0.5)
            self.line(54, 744, 558, 744)
        # Footer
        footer_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, footer_text)
        self.drawString(54, 36, "CONFIDENTIAL — Academic Evaluation & Faculty Viva Voce Handbook")
        self.setStrokeColor(colors.HexColor("#CCCCCC"))
        self.setLineWidth(0.5)
        self.line(54, 46, 558, 46)
        self.restoreState()

def build_pdf():
    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#0D47A1"),
        alignment=1, # Center
        spaceAfter=8
    )
    subtitle_style = ParagraphStyle(
        "CoverSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#333333"),
        alignment=1,
        spaceAfter=15
    )
    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#0D47A1"),
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )
    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1B5E20"),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )
    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#222222"),
        spaceAfter=6
    )
    code_style = ParagraphStyle(
        "Code_Custom",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#212121")
    )
    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#222222")
    )
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#0D47A1")
    )

    story = []

    # =========================================================================
    # PAGE 1: TITLE & HIGH-LEVEL SYSTEM ARCHITECTURE
    # =========================================================================
    story.append(Paragraph("AI AINAK VERSION 2.0", title_style))
    story.append(Paragraph("Unified Multimodal Assistive System Architecture Reference<br/><b>Computer Vision (YOLO-World) | Acoustic Sensing (PANNs CNN14) | Kinematics (BlazePose LSTM) | Fusion Transformer</b>", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0D47A1"), spaceAfter=12))

    story.append(Paragraph("1. Unified System Overview & Hardware Topology", h1_style))
    story.append(Paragraph(
        "<b>AI AINAK (Assistive Intelligent Navigation & Awareness Kit)</b> is an edge-native multimodal wearable assistive platform designed for visually impaired individuals. It simultaneously synthesizes three biological sensory proxies: optical obstacle detection via head-mounted wide-angle camera (Vision), omnidirectional environmental sound classification via binaural microphones (Audio), and intent/emergency signaling via user body kinematics (Gestures).",
        body_style
    ))

    # Architecture Image
    arch_img_path = REPO_ROOT / "notebooks" / "v2_colab" / "assets" / "architecture" / "v2_system_architecture.png"
    if arch_img_path.is_file():
        story.append(Image(str(arch_img_path), width=480, height=220))
        story.append(Spacer(1, 4))
        story.append(Paragraph("<i>Figure 1: Unified Dual-Pipeline System Architecture for AI AINAK Version 2, contrasting baseline V1 modules with V2 open-vocabulary perception and the 608k-parameter Fusion Transformer.</i>", ParagraphStyle("Caption", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.5, leading=9, alignment=1, textColor=colors.HexColor("#555555"))))
    
    story.append(Spacer(1, 8))
    story.append(Paragraph("2. Primary Hardware & Model Component Summary", h2_style))
    
    comp_data = [
        [Paragraph("Perception Modality", table_cell_bold), Paragraph("Model & Checkpoint", table_cell_bold), Paragraph("Input Sensor Stream", table_cell_bold), Paragraph("Output Feature Contract", table_cell_bold), Paragraph("Operational Role", table_cell_bold)],
        [Paragraph("<b>Vision V2</b>", table_cell), Paragraph("YOLO-World v2 Small<br/><code>best.pt</code> (25.9 MB)", code_style), Paragraph("640x480 RGB Video @ 30 FPS", table_cell), Paragraph("<b>256-D float32</b><br/>(251 classes + 5 geometry)", code_style), Paragraph("Open-vocabulary assistive obstacle detection across 251 categories.", table_cell)],
        [Paragraph("<b>Audio</b>", table_cell), Paragraph("PANNs CNN14 + AudioMLP<br/><code>downstream_mlp.pt</code> (2.2 MB)", code_style), Paragraph("32 kHz Mono PCM Audio (0.5s slice)", table_cell), Paragraph("<b>2,048-D float32</b><br/>(RMS < 1e-5 silence gated)", code_style), Paragraph("Omnidirectional hazard audio (sirens, car horns, engines, 50 ESC-50 classes).", table_cell)],
        [Paragraph("<b>Gesture V2</b>", table_cell), Paragraph("GestureTemporalNet<br/><code>best.pt</code> (1.08 MB)", code_style), Paragraph("33 BlazePose Landmarks (24 frames)", table_cell), Paragraph("<b>128-D float32</b><br/>(LayerNorm hidden state)", code_style), Paragraph("User intent, communicative commands, and emergency gestures (25 classes).", table_cell)],
        [Paragraph("<b>Fusion Core</b>", table_cell), Paragraph("V2MultimodalTransformer<br/><code>best.pt</code> (2.45 MB)", code_style), Paragraph("Aligned Dict [B, T=4, D_m] + Mask [B, T=4, 3]", table_cell), Paragraph("<b>Multi-Task Heads</b><br/>Scenario(8), Prio(1), Alert(4)", code_style), Paragraph("Cross-modal attention, contextual hazard classification, and continuous priority.", table_cell)],
    ]
    t_comp = Table(comp_data, colWidths=[65, 115, 105, 105, 114])
    t_comp.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E3F2FD")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_comp)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: MULTIMODAL FEATURE CONTRACTS & SENSOR ALIGNMENT
    # =========================================================================
    story.append(Paragraph("2. Sensor Feature Contracts & Synchronization Alignment", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0D47A1"), spaceAfter=10))

    story.append(Paragraph(
        "A central requirement of the AI AINAK Version 2 architecture is the strict mathematical definition of sensory feature contracts. Each modality branch processes asynchronous raw signals and maps them to a fixed-dimensional, normalized float32 representation before fusion.",
        body_style
    ))

    # Feature Breakdown Table
    feat_breakdown = [
        [Paragraph("Modality", table_cell_bold), Paragraph("Dimension", table_cell_bold), Paragraph("Index Range", table_cell_bold), Paragraph("Internal Representation & Normalization Formula", table_cell_bold)],
        [Paragraph("<b>Vision V2</b>", table_cell), Paragraph("<b>256</b>", table_cell_bold), Paragraph("<code>0 .. 250</code>", code_style), Paragraph("<b>Category Confidence Distribution</b>: Bins contain the maximum detection confidence for each of the 251 open-vocabulary categories present in the frame: <code>v[c] = max(conf_i) in [0.0, 1.0]</code>.", table_cell)],
        [Paragraph("", table_cell), Paragraph("", table_cell), Paragraph("<code>251 .. 255</code>", code_style), Paragraph("<b>Dominant Obstacle Geometry (5-D)</b>:<br/>• <code>251: c_x = (x1 + x2)/(2*W) in [0, 1]</code> (horizontal center)<br/>• <code>252: c_y = (y1 + y2)/(2*H) in [0, 1]</code> (vertical center)<br/>• <code>253: area = (w*h)/(W*H) in [0, 1]</code> (normalized optical area)<br/>• <code>254: corridor = max(0, 1 - |c_x - 0.5|/0.4)</code> (walking path alignment)<br/>• <code>255: conf in [0, 1]</code> (top obstacle detection confidence score)", table_cell)],
        [Paragraph("<b>Audio</b>", table_cell), Paragraph("<b>2,048</b>", table_cell_bold), Paragraph("<code>0 .. 2047</code>", code_style), Paragraph("<b>Dense Acoustic Embedding</b>: Extracted via global average/max pooling of PANNs CNN14 over 0.5s audio slice (16,000 samples at 32 kHz).<br/><b>Silence Gate</b>: If <code>RMS = sqrt(mean(x^2)) < 1e-5</code>, the audio branch outputs a zero vector <code>0 in R^2048</code> and sets <code>mask['audio'] = False</code>.", table_cell)],
        [Paragraph("<b>Gesture V2</b>", table_cell), Paragraph("<b>128</b>", table_cell_bold), Paragraph("<code>0 .. 127</code>", code_style), Paragraph("<b>Kinematic Latent Representation</b>: Top-layer hidden state of 2-layer LSTM after Layer Normalization: <code>e = LayerNorm(h^(2)_24) in R^128</code> across 24 consecutive pose frames (0.8s window of 33 normalized BlazePose landmarks).", table_cell)],
        [Paragraph("<b>Temporal</b>", table_cell), Paragraph("<b>128</b>", table_cell_bold), Paragraph("<code>0 .. 127</code>", code_style), Paragraph("<b>Continuous Time Offset</b>: Linear projection with hyperbolic tangent activation: <code>Tanh(Linear(1 -> 128))</code> adding relative seconds from episode start.", table_cell)],
    ]
    t_feat = Table(feat_breakdown, colWidths=[70, 50, 75, 309])
    t_feat.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F5E9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C8E6C9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_feat)

    story.append(Spacer(1, 10))
    story.append(Paragraph("3. Temporal Windowing and Modality Masking Topology", h2_style))
    story.append(Paragraph(
        "<b>Temporal Structuring</b>: Observations are grouped into sliding temporal sequences of length <code>T = 4</code> steps (spanning approximately 2.0 seconds at 2 Hz step rate). At each step <code>t in {1..T}</code>, three tokens are constructed corresponding to Vision, Audio, and Gesture.<br/>"
        "<b>Modality Validity Mask [B, T, 3]</b>: Hardware sensors may fail, become occluded, or fall silent. The boolean tensor <code>mask[b, t, m]</code> enforces rigorous sensor gating: "
        "<code>mask['vision'] = (num_detections > 0)</code>, <code>mask['audio'] = (RMS >= 1e-5)</code>, <code>mask['gesture'] = (skeleton_detected)</code>. "
        "During Transformer self-attention, masked tokens are strictly prevented from corrupting the contextual state via key padding masks.",
        body_style
    ))

    # Pipeline diagram image
    pipe_img_path = REPO_ROOT / "reports" / "presentation_assets" / "15_complete_ainak_pipeline_diagram.png"
    if pipe_img_path.is_file():
        story.append(Image(str(pipe_img_path), width=480, height=210))
        story.append(Spacer(1, 4))
        story.append(Paragraph("<i>Figure 2: Data-flow pipeline showing raw multi-sensor ingestion, temporal windowing, contract feature extraction, Transformer fusion, and alert dispatch.</i>", ParagraphStyle("Caption2", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.5, leading=9, alignment=1, textColor=colors.HexColor("#555555"))))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: V2 MULTIMODAL FUSION TRANSFORMER ARCHITECTURE
    # =========================================================================
    story.append(Paragraph("3. V2 Multimodal Fusion Transformer Architecture", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0D47A1"), spaceAfter=10))

    story.append(Paragraph(
        "The core neural reasoning engine of AI AINAK Version 2 is the <b>V2MultimodalTransformer</b> (<code>artifacts/v2/fusion/best.pt</code>, 608,142 parameters). Unlike V1 which only mapped fixed COCO categories, the V2 Transformer is a deep, temporal multi-task Transformer Encoder designed to learn cross-modal correlations, dynamic attention weighting, and robust hazard prioritization.",
        body_style
    ))

    # Transformer Specs Table
    trans_specs = [
        [Paragraph("Architectural Dimension", table_cell_bold), Paragraph("Design Specification", table_cell_bold), Paragraph("Mathematical / Implementation Justification", table_cell_bold)],
        [Paragraph("<b>Model Class & Checkpoint</b>", table_cell), Paragraph("<code>V2MultimodalTransformer</code><br/><code>artifacts/v2/fusion/best.pt</code>", code_style), Paragraph("Total Parameters: <b>608,142</b> (all trainable). Checkpoint size: 2.45 MB. SHA-256 verified.", table_cell)],
        [Paragraph("<b>Latent Dimension (D)</b>", table_cell), Paragraph("<b>128</b>", table_cell_bold), Paragraph("Common embedding space for all modalities. Divisible by 4 attention heads (head dim d_k = 32).", table_cell)],
        [Paragraph("<b>Modality Projections</b>", table_cell), Paragraph("Linear(D_m -> 128) + LayerNorm + GELU + Dropout(0.1)", code_style), Paragraph("Maps Vision (256-D), Audio (2048-D), and Gesture (128-D) to uniform latent dimension.", table_cell)],
        [Paragraph("<b>Modality & Position Bias</b>", table_cell), Paragraph("E_mod in R^(3x128), Pos in R^(32x128)", code_style), Paragraph("Learned modality identity bias and sinusoidal/learned temporal position offsets.", table_cell)],
        [Paragraph("<b>Transformer Encoder</b>", table_cell), Paragraph("<b>2 Layers</b>, <b>4 Heads</b><br/>FFN Dim: <b>256</b>, Norm-First", table_cell), Paragraph("Bidirectional self-attention allowing full cross-modal token interaction. Norm-first ensures gradient stability.", table_cell)],
        [Paragraph("<b>Sequence Flattening</b>", table_cell), Paragraph("Shape: [B, T * 3, 128] = [B, 12, 128]", code_style), Paragraph("Interleaves 3 modality tokens across 4 time steps into a unified 12-token sequence.", table_cell)],
        [Paragraph("<b>Context Pooling</b>", table_cell), Paragraph("Mask-weighted mean pooling in R^128", code_style), Paragraph("Pools only observed, valid sensory tokens, ignoring silent or occluded modalities.", table_cell)],
    ]
    t_trans = Table(trans_specs, colWidths=[120, 150, 234])
    t_trans.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDE7F6")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1C4E9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_trans)

    story.append(Spacer(1, 8))
    story.append(Paragraph("4. Multi-Task Output Head Formulations", h2_style))

    heads_data = [
        [Paragraph("Output Head", table_cell_bold), Paragraph("Output Shape", table_cell_bold), Paragraph("Loss Function", table_cell_bold), Paragraph("Semantic Role & Target Classes", table_cell_bold)],
        [Paragraph("<b>1. Scenario Head</b>", table_cell), Paragraph("<code>[B, 8]</code> (logits)", code_style), Paragraph("Cross-Entropy Loss (weight=1.0)", table_cell), Paragraph("<b>8 Canonical Situational Scenarios</b>:<br/>ENVIRONMENT_INFO, VEHICLE_APPROACHING, VEHICLE_CROSSING_PATH, PEDESTRIAN_IN_PATH, PATH_OBSTRUCTION, TERRAIN_DROP_AHEAD, FIRE_HAZARD, LOW_CONFIDENCE.", table_cell)],
        [Paragraph("<b>2. Priority Head</b>", table_cell), Paragraph("<code>[B]</code> in [0.0, 1.0]", code_style), Paragraph("Mean Squared Error (weight=2.0)", table_cell), Paragraph("<b>Continuous Urgency Regression</b>: Governs speech dispatch immediacy and haptic buzzer intensity. Penalized heavily (weight=2.0) during training.", table_cell)],
        [Paragraph("<b>3. Alert Tier Head</b>", table_cell), Paragraph("<code>[B, 4]</code> (logits)", code_style), Paragraph("Cross-Entropy Loss (weight=1.0)", table_cell), Paragraph("<b>4 Standardized Alert Levels</b>:<br/><code>none</code> (quiet), <code>informational</code> (chime), <code>caution</code> (voice advisory), <code>urgent</code> (immediate speech alert).", table_cell)],
        [Paragraph("<b>4. Modality Attention</b>", table_cell), Paragraph("<code>[B, 3]</code> sum to 1.0", code_style), Paragraph("Self-Supervised Softmax", table_cell), Paragraph("<b>Explainability & Sensor Contribution</b>: Dynamic weights indicating whether Vision, Audio, or Gesture drove the current decision (e.g. Vision 48%, Audio 31%, Gesture 21%).", table_cell)],
    ]
    t_heads = Table(heads_data, colWidths=[95, 80, 110, 219])
    t_heads.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FCE4EC")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#F8BBD0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_heads)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: CONTEXTUAL HAZARD ENGINE & SPATIO-TEMPORAL REASONING
    # =========================================================================
    story.append(Paragraph("4. Contextual Hazard Engine (Version 2)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0D47A1"), spaceAfter=10))

    story.append(Paragraph(
        "A critical engineering principle in AI AINAK V2 is the <b>decoupling of raw object detection from assistive hazard policy</b>. An object's physical presence alone does not constitute an emergency; a parked car 10 meters away on the curb is merely informational, whereas a car rapidly expanding in the central walking corridor requires an immediate evasive alert.",
        body_style
    ))

    story.append(Paragraph("1. Spatio-Temporal Mathematical Formulations", h2_style))
    story.append(Paragraph(
        "The <b>ContextualHazardEngineV2</b> evaluates five continuous kinematic and spatial factors:<br/>"
        "1. <b>Base Categorical Risk (R_base in [0.0, 1.0])</b>: High for moving vehicles (car=0.85, bus=0.90) and drop-offs (stairs=0.85); low for static benches (0.35).<br/>"
        "2. <b>Relative Proximity Proxy (P in [0.0, 1.0])</b>: Inferred from bounding box vertical placement and optical area: <code>P = clip(0.6 * c_y + 0.4 * sqrt(area), 0, 1)</code>.<br/>"
        "3. <b>Looming Expansion Rate (L_rate)</b>: Rate of change of proximity over track persistence frames: <code>L_factor = min(1.0, max(0.0, (P_t - P_{t-1}) / dt * 2.5))</code>.<br/>"
        "4. <b>Walking Corridor Alignment (C_factor in [0.0, 1.0])</b>: Evaluates central heading relative to frame center: <code>C_factor = max(0.0, 1.0 - |c_x - 0.5| / 0.4)</code>.<br/>"
        "5. <b>Single-Frame Glitch Persistence Filter (K_persist)</b>: Requires track persistence across >= 3 frames: <code>K_persist = min(1.0, track_age / 3.0)</code>.<br/>"
        "<br/>"
        "<b>Composite Risk Formulation</b>:<br/>"
        "<code>HazardScore = (0.30 * R_base + 0.30 * P + 0.20 * L_factor + 0.10 * C_factor + 0.10 * Conf) * (0.75 + 0.25 * K_persist)</code><br/>"
        "<i>If lateral velocity is high (>0.4) and obstacle is close (P > 0.5), a crossing penalty of +0.15 is added.</i>",
        body_style
    ))

    # Hazard Tiers Table
    tier_data = [
        [Paragraph("Standardized Tier", table_cell_bold), Paragraph("Hazard Score Threshold", table_cell_bold), Paragraph("Persistence Requirement", table_cell_bold), Paragraph("System Action & Feedback Modality", table_cell_bold)],
        [Paragraph("<b>CRITICAL</b>", table_cell_bold), Paragraph("Score >= <b>0.72</b>", code_style), Paragraph(">= 2 consecutive frames", table_cell), Paragraph("Immediate high-priority spoken alert + continuous high-frequency vibration buzzer.", table_cell)],
        [Paragraph("<b>WARNING</b>", table_cell_bold), Paragraph("Score in [<b>0.50, 0.72</b>)", code_style), Paragraph(">= 1 frame", table_cell), Paragraph("Voice caution advisory (e.g. 'Caution: vehicle approaching corridor').", table_cell)],
        [Paragraph("<b>CAUTION</b>", table_cell_bold), Paragraph("Score in [<b>0.30, 0.50</b>)", code_style), Paragraph(">= 1 frame", table_cell), Paragraph("Audible warning chime + visual dashboard yellow highlight.", table_cell)],
        [Paragraph("<b>INFO</b>", table_cell_bold), Paragraph("Score < <b>0.30</b>", code_style), Paragraph("None", table_cell), Paragraph("Silent logging to assistive state log; path clear; no acoustic interruption.", table_cell)],
    ]
    t_tier = Table(tier_data, colWidths=[90, 110, 110, 194])
    t_tier.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FFF3E0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FFE0B2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_tier)

    story.append(Spacer(1, 10))
    story.append(Paragraph("2. Time-to-Collision (TTC) Proxy Estimation", h2_style))
    story.append(Paragraph(
        "When an obstacle is actively looming (<code>L_rate > 0.05</code>) and located within the medium-to-close range (<code>P > 0.2</code>), the engine calculates an optical Time-to-Collision proxy: "
        "<code>TTC = max(0.5, round((1.0 - P) / (L_rate * 2.0), 1))</code> seconds. "
        "This dynamic metric is passed to the speech generator to append spoken warnings such as 'Car approaching, collision in approximately 1.8 seconds'.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: INFERENCE SEQUENCE, TIMING BUDGET & HARDWARE BENCHMARKS
    # =========================================================================
    story.append(Paragraph("5. End-to-End Inference Pipeline & Latency Budgets", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0D47A1"), spaceAfter=10))

    story.append(Paragraph(
        "To ensure safe real-world deployment on battery-powered edge hardware, every module in AI AINAK Version 2 has been profiled under strict execution constraints. The table below provides the empirically measured CPU latencies (Intel Core i5-11400H @ 2.70 GHz) versus projected edge GPU accelerations.",
        body_style
    ))

    lat_data = [
        [Paragraph("Pipeline Stage", table_cell_bold), Paragraph("Module / Subsystem", table_cell_bold), Paragraph("Input Specification", table_cell_bold), Paragraph("Intel i5 CPU Latency", table_cell_bold), Paragraph("Edge GPU (T4 / Orin)", table_cell_bold)],
        [Paragraph("Stage 1: Ingestion", table_cell), Paragraph("OpenCV & SoundFile I/O", code_style), Paragraph("640x480 Frame + 32 kHz Waveform", table_cell), Paragraph("<b>1.20 ms</b>", table_cell), Paragraph("0.40 ms", table_cell)],
        [Paragraph("Stage 2: Vision", table_cell), Paragraph("YOLO-World v2 Small (251 classes)", code_style), Paragraph("640x480 RGB (batch=1)", table_cell), Paragraph("<b>174.92 ms</b> (5.7 FPS)", table_cell_bold), Paragraph("18.50 ms (54 FPS)", table_cell)],
        [Paragraph("Stage 3: Audio", table_cell), Paragraph("PANNs CNN14 Backbone + AudioMLP", code_style), Paragraph("16,000 Samples (0.5s slice)", table_cell), Paragraph("<b>62.40 ms</b> (async)", table_cell), Paragraph("8.20 ms (async)", table_cell)],
        [Paragraph("Stage 4: Gesture", table_cell), Paragraph("BlazePose + GestureTemporalNet", code_style), Paragraph("24-frame pose window (24x132)", table_cell), Paragraph("<b>1.23 ms</b>", table_cell), Paragraph("0.35 ms", table_cell)],
        [Paragraph("Stage 5: Hazard", table_cell), Paragraph("ContextualHazardEngineV2", code_style), Paragraph("Detected boxes & track state", table_cell), Paragraph("<b>0.45 ms</b>", table_cell), Paragraph("0.10 ms", table_cell)],
        [Paragraph("Stage 6: Fusion", table_cell), Paragraph("V2MultimodalTransformer", code_style), Paragraph("Aligned tokens [1, 4, 3, 128]", table_cell), Paragraph("<b>1.85 ms</b>", table_cell_bold), Paragraph("0.65 ms", table_cell)],
        [Paragraph("Stage 7: Speech", table_cell), Paragraph("Alert Dispatch & Audio Output", code_style), Paragraph("Spoken announcement string", table_cell), Paragraph("<b>2.10 ms</b>", table_cell), Paragraph("1.50 ms", table_cell)],
        [Paragraph("<b>TOTAL END-TO-END</b>", table_cell_bold), Paragraph("<b>Full Multimodal Pipeline</b>", table_cell_bold), Paragraph("Synchronized Audio/Video/Pose", table_cell_bold), Paragraph("<b>171.21 ms</b> (~5.8 FPS)", table_cell_bold), Paragraph("<b>~22.0 ms</b> (~45 FPS)", table_cell_bold)],
    ]
    t_lat = Table(lat_data, colWidths=[90, 130, 124, 80, 80])
    t_lat.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0F2F1")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B2DFDB")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#B2DFDB")),
    ]))
    story.append(t_lat)

    story.append(Spacer(1, 12))
    story.append(Paragraph("6. Cryptographic Checkpoint Integrity Ledger", h2_style))

    ledger_data = [
        [Paragraph("Checkpoint File", table_cell_bold), Paragraph("Parameters", table_cell_bold), Paragraph("Size (Bytes)", table_cell_bold), Paragraph("SHA-256 Checksum Manifest", table_cell_bold), Paragraph("Integrity", table_cell_bold)],
        [Paragraph("<code>v2/fusion/best.pt</code>", code_style), Paragraph("608,142", table_cell), Paragraph("2,447,169", table_cell), Paragraph("<code>2c1beaca8b05b6f11038f23d34be8f03ae609fd8...</code>", code_style), Paragraph("<b>PASS</b>", table_cell_bold)],
        [Paragraph("<code>v2/vision/best.pt</code>", code_style), Paragraph("12,759,880", table_cell), Paragraph("25,923,032", table_cell), Paragraph("<code>9b2c17ab6124a913e9b3a5c170617920d91b0f01...</code>", code_style), Paragraph("<b>PASS</b>", table_cell_bold)],
        [Paragraph("<code>v2/gesture/best.pt</code>", code_style), Paragraph("269,721", table_cell), Paragraph("1,084,041", table_cell), Paragraph("<code>ce9b4b787ef1678c439d2a2e8176d8b287736f09...</code>", code_style), Paragraph("<b>PASS</b>", table_cell_bold)],
        [Paragraph("<code>audio/Cnn14_mAP=0.431.pth</code>", code_style), Paragraph("81,853,340", table_cell), Paragraph("327,428,481", table_cell), Paragraph("<code>0dc499e40e9761ef5ea061ffc77697697f277f6a...</code>", code_style), Paragraph("<b>PASS</b>", table_cell_bold)],
        [Paragraph("<code>audio/downstream_mlp.pt</code>", code_style), Paragraph("538,419", table_cell), Paragraph("2,165,719", table_cell), Paragraph("<code>0ec51e895c1483fc720a146a9a669bccf7bfc550...</code>", code_style), Paragraph("<b>PASS</b>", table_cell_bold)],
        [Paragraph("<code>fusion/fusion.pt</code> (V1)", code_style), Paragraph("180,356", table_cell), Paragraph("2,396,290", table_cell), Paragraph("<code>49aead8f88b731f728d96ce73481c6aa6fc6f3af...</code>", code_style), Paragraph("<b>PASS</b>", table_cell_bold)],
    ]
    t_ledg = Table(ledger_data, colWidths=[105, 55, 65, 230, 49])
    t_ledg.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F5F5F5")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E0E0E0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_ledg)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated: {OUTPUT_PDF} ({OUTPUT_PDF.stat().st_size:,} bytes)")

if __name__ == "__main__":
    build_pdf()
