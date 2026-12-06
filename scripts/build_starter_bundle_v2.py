"""
Script to create ainak_v2_colab_starter_bundle_v2.zip
Includes:
  - checkpoints/vision/best.pt (artifacts/v2/vision/best.pt)
  - checkpoints/gesture/best.pt (artifacts/v2/gesture/best.pt)
  - checkpoints/fusion/best.pt (artifacts/v2/fusion/best.pt) -> V2 Transformer (2.45 MB)
  - checkpoints/fusion_v1/fusion.pt (artifacts/fusion/fusion.pt) -> V1 Transformer (2.40 MB)
  - checkpoints/audio/Cnn14_mAP=0.431.pth (artifacts/audio/Cnn14_mAP=0.431.pth) -> PANNs CNN14 (327 MB)
  - checkpoints/audio/downstream_mlp.pt (artifacts/audio/downstream_mlp.pt) -> AudioMLP (2.17 MB)
  - checkpoints/media_pipe/pose_landmarker_lite.task (artifacts/gesture/pose_landmarker_lite.task)
  - checkpoints/hazard/hazard_policy_v2.json (artifacts/v2/hazard/hazard_policy_v2.json)
  - checkpoints/vision/yolo_world_classes.json (artifacts/v2/vision/yolo_world_classes.json)
  - checkpoints/gesture/label_map.json (artifacts/v2/gesture/label_map.json)
  - datasets/recordings/session-multimodal-01/video.mp4
  - datasets/recordings/session-multimodal-01/audio.wav
  - datasets/recordings/session-multimodal-01/recording.json
  - datasets/recordings/session-multimodal-01/aligned.jsonl
  - datasets/gesture-sessions-v2/gesture_manifest_v2.csv
  - datasets/gesture-sessions-v2/sequences/ (all subject_p01_*.npy test sequences)
  - datasets/v2_fusion/dataset_metadata.json
  - datasets/v2_fusion/manifests/aligned_manifest_v2.jsonl
  - datasets/v2_fusion/splits/train_val_test_split.json
  - datasets/v2_fusion/features/ (sample held-out features)
  - BUNDLE_MANIFEST.json
"""

import os
import zipfile
import hashlib
import json
import shutil
from pathlib import Path

BASE_DIR = Path(r"C:\Users\girijanayak\.vscode\AINAK")
OUT_ZIP = BASE_DIR / "outputs" / "ainak_v2_colab_starter_bundle_v2.zip"
OUT_ZIP_ROOT = BASE_DIR / "ainak_v2_colab_starter_bundle_v2.zip"

def sha256_of_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536 * 16):
            h.update(chunk)
    return h.hexdigest()

# Asset map: (archive_rel_path, source_file_path, is_required, description)
ASSETS = [
    # Checkpoints
    ("checkpoints/vision/best.pt", BASE_DIR / "artifacts/v2/vision/best.pt", True, "V2 Vision YOLO-World v2 Small (251 classes)"),
    ("checkpoints/gesture/best.pt", BASE_DIR / "artifacts/v2/gesture/best.pt", True, "V2 Gesture GestureTemporalNet (2-Layer LSTM, 25 classes)"),
    ("checkpoints/fusion/best.pt", BASE_DIR / "artifacts/v2/fusion/best.pt", True, "V2 Multimodal Fusion Transformer (608k parameters)"),
    ("checkpoints/fusion_v1/fusion.pt", BASE_DIR / "artifacts/fusion/fusion.pt", True, "V1 Baseline Multimodal Transformer"),
    ("checkpoints/fusion/fusion.pt", BASE_DIR / "artifacts/fusion/fusion.pt", False, "V1 Baseline Multimodal Transformer (Mirror)"),
    ("checkpoints/audio/Cnn14_mAP=0.431.pth", BASE_DIR / "artifacts/audio/Cnn14_mAP=0.431.pth", True, "PANNs CNN14 AudioSet Pretrained Backbone (327 MB)"),
    ("checkpoints/audio/downstream_mlp.pt", BASE_DIR / "artifacts/audio/downstream_mlp.pt", True, "AudioMLP Downstream Classifier (50 ESC-50 classes)"),
    ("checkpoints/media_pipe/pose_landmarker_lite.task", BASE_DIR / "artifacts/gesture/pose_landmarker_lite.task", True, "MediaPipe BlazePose Lite Model"),
    ("checkpoints/gesture/pose_landmarker_lite.task", BASE_DIR / "artifacts/gesture/pose_landmarker_lite.task", False, "MediaPipe BlazePose Lite Model (Mirror)"),
    ("checkpoints/hazard/hazard_policy_v2.json", BASE_DIR / "artifacts/v2/hazard/hazard_policy_v2.json", True, "V2 Contextual Hazard Policy Rules"),
    ("checkpoints/vision/yolo_world_classes.json", BASE_DIR / "artifacts/v2/vision/yolo_world_classes.json", True, "251 Assistive Navigation Class Vocabulary"),
    ("checkpoints/vision/yolov8n.pt", BASE_DIR / "artifacts/vision/yolov8n.pt", False, "V1 Baseline YOLOv8n (80 COCO classes)"),
    ("checkpoints/gesture/gesture_lstm.pt", BASE_DIR / "artifacts/gesture/gesture_lstm.pt", False, "V1 Baseline Gesture LSTM (4 classes)"),
    ("checkpoints/gesture/label_map.json", BASE_DIR / "artifacts/v2/gesture/label_map.json", True, "25 Gesture Class Label Map"),
    
    # Demonstration Media
    ("datasets/recordings/session-multimodal-01/video.mp4", BASE_DIR / "datasets/recordings/session-multimodal-01/video.mp4", True, "Demonstration Video Recording"),
    ("datasets/recordings/session-multimodal-01/audio.wav", BASE_DIR / "datasets/recordings/session-multimodal-01/audio.wav", True, "Demonstration 32 kHz Audio Track"),
    ("datasets/recordings/session-multimodal-01/recording.json", BASE_DIR / "datasets/recordings/session-multimodal-01/recording.json", True, "Recording Metadata"),
    ("datasets/recordings/session-multimodal-01/aligned.jsonl", BASE_DIR / "datasets/recordings/session-multimodal-01/aligned.jsonl", True, "Frame-level Multimodal Alignment Log"),
    
    # Gesture Test Sequences
    ("datasets/gesture-sessions-v2/gesture_manifest_v2.csv", BASE_DIR / "datasets/gesture-sessions-v2/gesture_manifest_v2.csv", True, "Gesture Dataset Manifest v2"),
    
    # V2 Fusion Dataset
    ("datasets/v2_fusion/dataset_metadata.json", BASE_DIR / "datasets/v2_fusion/dataset_metadata.json", True, "V2 Fusion Dataset Metadata"),
    ("datasets/v2_fusion/manifests/aligned_manifest_v2.jsonl", BASE_DIR / "datasets/v2_fusion/manifests/aligned_manifest_v2.jsonl", True, "V2 Aligned Multimodal Manifest"),
    ("datasets/v2_fusion/splits/train_val_test_split.json", BASE_DIR / "datasets/v2_fusion/splits/train_val_test_split.json", True, "Train/Val/Test Splits Definition"),
]

# Add held-out gesture sequences (subject_p01_*.npy)
gesture_dir = BASE_DIR / "datasets/gesture-sessions-v2/sequences"
if gesture_dir.exists():
    for npy_file in sorted(gesture_dir.glob("subject_p01_*.npy")):
        archive_path = f"datasets/gesture-sessions-v2/sequences/{npy_file.name}"
        ASSETS.append((archive_path, npy_file, True, f"Held-out test gesture sequence: {npy_file.name}"))

# Add sample aligned feature files from datasets/v2_fusion/features
feat_dir = BASE_DIR / "datasets/v2_fusion/features"
if feat_dir.exists():
    for feat_file in sorted(feat_dir.glob("*.npz"))[:30]: # Include first 30 verified feature frames
        archive_path = f"datasets/v2_fusion/features/{feat_file.name}"
        ASSETS.append((archive_path, feat_file, True, f"Pre-extracted aligned feature frame: {feat_file.name}"))

# Add precomputed figures & evaluation charts from notebooks/v2_colab/assets
assets_fig_dir = BASE_DIR / "notebooks/v2_colab/assets"
if assets_fig_dir.exists():
    for fig_file in sorted(assets_fig_dir.rglob("*")):
        if fig_file.is_file():
            rel_path = fig_file.relative_to(BASE_DIR).as_posix()
            ASSETS.append((rel_path, fig_file, False, f"Evaluation chart: {fig_file.name}"))

print(f"Total assets planned for starter bundle: {len(ASSETS)}")

# Build manifest
manifest_records = []
total_bytes = 0

print("Building ZIP archive...")
with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for arc_name, src_path, is_req, desc in ASSETS:
        if not src_path.exists():
            print(f"[ERROR] Source file missing: {src_path}")
            continue
        
        file_size = src_path.stat().st_size
        total_bytes += file_size
        file_hash = sha256_of_file(src_path)
        
        # Write to zip
        z.write(src_path, arcname=arc_name)
        
        manifest_records.append({
            "relative_path": arc_name,
            "size_bytes": file_size,
            "sha256": file_hash,
            "required": is_req,
            "description": desc
        })
        print(f"  Added {arc_name:<55} | {file_size/1e6:6.2f} MB | {file_hash[:12]}...")

    # Write BUNDLE_MANIFEST.json
    manifest_payload = {
        "bundle_name": "ainak_v2_colab_starter_bundle_v2.zip",
        "version": "2.0.0",
        "description": "Complete production asset bundle for AI AINAK V2 Google Colab Demonstration Suite",
        "total_files": len(manifest_records),
        "total_uncompressed_bytes": total_bytes,
        "assets": manifest_records
    }
    z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest_payload, indent=2))
    print("  Added BUNDLE_MANIFEST.json")

# Copy to root as well
shutil.copy2(OUT_ZIP, OUT_ZIP_ROOT)

zip_size = OUT_ZIP.stat().st_size
print("=" * 80)
print(f"STARTER BUNDLE V2 SUCCESSFULLY CREATED!")
print(f"Location 1: {OUT_ZIP} ({zip_size / (1024*1024):.2f} MB)")
print(f"Location 2: {OUT_ZIP_ROOT} ({zip_size / (1024*1024):.2f} MB)")
print(f"Total uncompressed content: {total_bytes / (1024*1024):.2f} MB across {len(manifest_records)} files")
print("=" * 80)
