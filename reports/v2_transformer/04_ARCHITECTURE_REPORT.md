# AI AINAK V2 — Multimodal Fusion Transformer Architecture Report

**Date & Time**: 2026-11-15T20:23:15+05:30  
**Model Name**: `V2MultimodalTransformer`  
**Total Parameters**: 608,142  
**Trainable Parameters**: 608,142  
**Implementation**: `ainak/models/fusion/v2_transformer.py`  
**Configuration File**: `artifacts/v2/fusion/v2_transformer_config.json`

---

## 1. Executive Summary

This report provides the technical design, architectural diagram, layer-by-layer parameter breakdown, and multi-task specification for the **AI AINAK Version 2 Multimodal Fusion Transformer**.

Unlike the legacy V1 model (`artifacts/fusion/fusion.pt`), which relied on low-dimensional 128-D heuristic vision vectors, lacked scenario reasoning, and tallied modality presence through static masks, the Version 2 Transformer is designed from the ground up to consume:
1. High-dimensional open-vocabulary vision representations ($256\text{-D}$) from **YOLO-World v2 Small**.
2. Pretrained dense acoustic embeddings ($2,048\text{-D}$) from **PANNs CNN14**.
3. Deep 3D kinematic representations ($128\text{-D}$) from **GestureTemporalNet V2**.

It performs bidirectional cross-modal self-attention and simultaneous multi-task inference across hazard scenarios, continuous priority scoring, alert classification, and dynamic attention contribution scoring.

---

## 2. High-Level Architecture Flowchart

```mermaid
flowchart TD
    subgraph PerceptionBranches ["Perception Branches (Frozen Backbones)"]
        V["Vision V2: YOLO-World (256-D)"]
        A["Audio: PANNs CNN14 (2,048-D)"]
        G["Gesture V2: TemporalNet (128-D)"]
    end

    subgraph Projections ["Modality Projections (D = 128)"]
        PV["Linear(256 -> 128) + LayerNorm + GELU"]
        PA["Linear(2048 -> 128) + LayerNorm + GELU"]
        PG["Linear(128 -> 128) + LayerNorm + GELU"]
    end

    V --> PV
    A --> PA
    G --> PG

    subgraph EmbeddingIntegration ["Modality, Temporal & Positional Integration"]
        ME["Learned Modality Embeddings (3 x 128)"]
        PE["Positional Encoding (32 x 128)"]
        TE["Time Projection: Linear(1 -> 128) + Tanh"]
        TOK["Interleaved Tokens [Batch, Time * 3, 128]"]
    end

    PV --> TOK
    PA --> TOK
    PG --> TOK
    ME --> TOK
    PE --> TOK
    TE --> TOK

    subgraph Masking ["Missing Modality Masking"]
        KPM["Key Padding Mask [Batch, Time * 3]"]
    end
    KPM --> ENC

    subgraph TransformerEncoder ["Transformer Encoder (2 Layers, 4 Heads)"]
        ENC["TransformerEncoderLayer(d=128, heads=4, ff=256, GELU, norm_first=True) x 2"]
    end
    TOK --> ENC

    subgraph Pooling ["Context Aggregation & Contribution Scoring"]
        POOL["Mask-Weighted Context Pooling [Batch, 128]"]
        CONTRIB["Dynamic Attention Contribution Scorer [Batch, 3]"]
    end
    ENC --> POOL
    ENC --> CONTRIB

    subgraph Heads ["Multi-Task Prediction Heads"]
        H1["Hazard Scenario Head (8 Classes)"]
        H2["Hazard Priority Head (Continuous [0, 1])"]
        H3["Alert Tier Head (4 Classes: none, info, caution, urgent)"]
    end

    POOL --> H1
    POOL --> H2
    POOL --> H3
```

---

## 3. Layer-by-Layer Parameter Breakdown

| Component / Layer | Input Dimension | Output Dimension | Activation / Normalization | Parameter Count |
|---|---|---|---|---|
| `projections.vision` | 256 | 128 | LayerNorm(128), GELU, Dropout(0.1) | 33,152 |
| `projections.audio` | 2048 | 128 | LayerNorm(128), GELU, Dropout(0.1) | 262,528 |
| `projections.gesture` | 128 | 128 | LayerNorm(128), GELU, Dropout(0.1) | 16,768 |
| `modality_embedding` | N/A | $3 \times 128$ | Learned Parameter Tensor | 384 |
| `time_projection` | 1 | 128 | Tanh() | 256 |
| `position` | N/A | $32 \times 128$ | Learned Positional Tensor | 4,096 |
| `encoder.layers.0` | 128 | 128 | 4 Heads, FeedForward(256), LayerNorm x 2 | 132,608 |
| `encoder.layers.1` | 128 | 128 | 4 Heads, FeedForward(256), LayerNorm x 2 | 132,608 |
| `encoder.norm` | 128 | 128 | LayerNorm(128) | 256 |
| `scenario_head` | 128 | 8 | Linear(128->64) + GELU + Linear(64->8) | 8,840 |
| `priority_head` | 128 | 1 | Linear(128->64) + GELU + Linear(64->1) + Sigmoid | 8,385 |
| `alert_head` | 128 | 4 | Linear(128->64) + GELU + Linear(64->4) | 8,580 |
| `contribution_scorer` | 128 | 1 | Linear(128->1) | 129 |
| **Total Model Parameters** | | | | **608,142** |

---

## 4. Key Architectural Mechanisms

### 4.1 Modality Token Interleaving
At each time step $t$, three distinct modality tokens are formed:
$$x_{v, t} = \text{Proj}_v(f_v[t]) + e_v$$
$$x_{a, t} = \text{Proj}_a(f_a[t]) + e_a$$
$$x_{g, t} = \text{Proj}_g(f_g[t]) + e_g$$
Each receives the identical temporal timestamp encoding $\phi(t)$ and step positional encoding $p_t$. By interleaving these tokens in the sequence $[x_{v, 1}, x_{a, 1}, x_{g, 1}, \dots, x_{v, T}, x_{a, T}, x_{g, T}]$, the multi-head attention mechanism simultaneously calculates both **cross-modal attention** (across modalities within the same time step) and **temporal self-attention** (across time steps for the same modality).

### 4.2 Dynamic Attention Contribution Scoring
Unlike V1, which merely counted the number of observed modalities, V2 calculates dynamic modality contributions:
$$s_{m, t} = \exp\left(W_c \cdot h_{m, t} + b_c\right) \cdot \mathbb{I}(m \text{ is observed})$$
$$C_m = \frac{\sum_t s_{m, t}}{\sum_{m'} \sum_t s_{m', t}}$$
This ensures that if a modality provides critical signals (e.g. an approaching siren in audio or a warning gesture in kinematics), its contribution score increases proportionally. If a modality is unobserved ($\text{mask} = \text{False}$), its contribution is identically zero.

### 4.3 Missing Modality Robustness
Missing modalities are masked using PyTorch's native `src_key_padding_mask`. Unobserved tokens do not contribute key or value representations during attention, preventing missing sensors from contaminating the contextual representations.
