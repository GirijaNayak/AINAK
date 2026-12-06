import torch
import numpy as np
from pathlib import Path
from panns_inference import AudioTagging

ckpt_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\artifacts\audio\Cnn14_mAP=0.431.pth")
print(f"Checkpoint path: {ckpt_path} (exists: {ckpt_path.exists()}, size: {ckpt_path.stat().st_size / 1e6:.2f} MB)")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

print("Initializing AudioTagging...")
model = AudioTagging(checkpoint_path=str(ckpt_path), device=device)
print("[OK] AudioTagging initialized successfully!")

# Test inference on a 1-second 32kHz audio slice (32,000 samples)
test_audio = np.random.randn(1, 32000).astype(np.float32)
clipwise_output, embedding = model.inference(test_audio)
print(f"[OK] Inference output shapes: clipwise_output={clipwise_output.shape}, embedding={embedding.shape}")
print("PANNs CNN14 inference verified successfully!")
