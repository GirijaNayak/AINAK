# AI AINAK V2 — Training Hyperparameters Table

| Hyperparameter | Value | Description |
|---|---|---|
| **Architecture** | `V2MultimodalTransformer` | 2-layer, 4-head temporal bidirectional cross-modal encoder |
| **Latent Dimension ($D$)** | `128` | Common projected embedding dimension for all 3 modalities |
| **Feedforward Dimension** | `256` | Intermediate dimension in Transformer encoder layers |
| **Attention Heads** | `4` | $d_k = 32$ per attention head |
| **Dropout** | `0.1` | Applied in attention layers, projection layers, and prediction heads |
| **Modality Dropout** | `0.1` | Randomly masks individual modalities during training for robustness |
| **Sequence Length ($T$)** | `4` | 4 temporal observation steps (spanning ~2.0 seconds) |
| **Max Steps** | `32` | Maximum supported sequence length for positional encodings |
| **Optimizer** | `AdamW` | Decoupled weight decay regularization |
| **Initial Learning Rate** | `1e-3` | Cosine annealing schedule down to $1\times 10^{-5}$ |
| **Weight Decay** | `1e-4` | $L_2$ penalty on non-bias parameters |
| **Batch Size** | `16` | Minibatch size during training |
| **Epochs Trained** | `25` | Completed full training run |
| **Best Epoch Checkpoint** | `Epoch 4` | Selected based on minimum validation loss (`val_loss = 0.3918`) |
| **Loss Functions** | $\text{CE}_{\text{scen}} + \text{CE}_{\text{alert}} + 2.0 \times \text{MSE}_{\text{priority}}$ | Multi-task joint optimization |
