import json
from pathlib import Path

nb_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# 1. Update Cell 1: Idempotent Dependency Installation & Verification
cell1_code = '''# Step 1: Install Dependencies & Comprehensive Environment Verification
# In Google Colab, execute this cell to install all required libraries.
# Preserves Colab pre-installed PyTorch & CUDA environment without downgrades.
!pip install -q ultralytics panns-inference torchlibrosa librosa mediapipe opencv-python soundfile scipy gTTS matplotlib

import sys, importlib

# Canonical dependency specification for dual-pipeline demonstration
REQUIRED_DEPENDENCIES = [
    ("ultralytics", "ultralytics"),
    ("panns-inference", "panns_inference"),
    ("torchlibrosa", "torchlibrosa"),
    ("librosa", "librosa"),
    ("mediapipe", "mediapipe"),
    ("opencv-python", "cv2"),
    ("soundfile", "soundfile"),
    ("scipy", "scipy"),
    ("gTTS", "gtts"),
    ("matplotlib", "matplotlib"),
]

# Explicit verification pass with granular diagnostic reporting
print("=" * 80)
print("  AI AINAK V2: DEPENDENCY & RUNTIME VERIFICATION AUDIT")
print("=" * 80)

audit_passed = True
missing_modules = []

for pkg_name, mod_name in REQUIRED_DEPENDENCIES:
    try:
        mod = importlib.import_module(mod_name)
        version = getattr(mod, "__version__", "available")
        print(f"  [PASSED] {pkg_name:<18} -> import {mod_name:<16} (v{version})")
    except ImportError as err:
        print(f"  [FAILED] {pkg_name:<18} -> import {mod_name:<16} (ERROR: {err})")
        audit_passed = False
        missing_modules.append((pkg_name, str(err)))

# Explicitly verify the critical PANNs AudioTagging class import
try:
    from panns_inference import AudioTagging
    print("  [PASSED] panns_inference    -> from panns_inference import AudioTagging (verified)")
except ImportError as err:
    print(f"  [FAILED] panns_inference    -> AudioTagging import failed: {err}")
    audit_passed = False
    missing_modules.append(("panns-inference (AudioTagging)", str(err)))

# Check PyTorch & GPU acceleration environment
try:
    import torch
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
    print(f"  [PASSED] PyTorch Runtime    -> v{torch.__version__} (Compute Device: {device_name})")
except Exception as err:
    print(f"  [FAILED] PyTorch Runtime    -> {err}")
    audit_passed = False
    missing_modules.append(("torch", str(err)))

print("=" * 80)
if not audit_passed:
    error_summary = "\\n".join(f"  - Package: {p} | Error: {e}" for p, e in missing_modules)
    raise RuntimeError(
        f"Critical dependencies failed verification. Please execute '!pip install ...' manually:\\n{error_summary}"
    )

print("All dual-pipeline demonstration dependencies verified and ready for execution!")
print("=" * 80)
'''

nb["cells"][1]["source"] = [cell1_code]

# 2. Update Cell 3: Add checkpoints/fusion_v1/fusion.pt and checkpoints/media_pipe/pose_landmarker_lite.task
cell3_src = "".join(nb["cells"][3]["source"])

# Replace TRANSFORMER_CKPT_V1 candidates
old_t1 = '''TRANSFORMER_CKPT_V1 = find_file([
    "checkpoints/fusion/fusion.pt",
    "artifacts/fusion/fusion.pt",
    "artifacts/v1/fusion/fusion.pt",
])'''

new_t1 = '''TRANSFORMER_CKPT_V1 = find_file([
    "checkpoints/fusion_v1/fusion.pt",
    "checkpoints/fusion/fusion.pt",
    "artifacts/fusion/fusion.pt",
    "artifacts/v1/fusion/fusion.pt",
])'''

# Replace POSE_TASK_PATH candidates
old_pose = '''POSE_TASK_PATH = find_file([
    "checkpoints/gesture/pose_landmarker_lite.task",
    "artifacts/gesture/pose_landmarker_lite.task",
    "artifacts/v1/gesture/pose_landmarker_lite.task"
])'''

new_pose = '''POSE_TASK_PATH = find_file([
    "checkpoints/media_pipe/pose_landmarker_lite.task",
    "checkpoints/gesture/pose_landmarker_lite.task",
    "artifacts/gesture/pose_landmarker_lite.task",
    "artifacts/v1/gesture/pose_landmarker_lite.task"
])'''

if old_t1 in cell3_src:
    cell3_src = cell3_src.replace(old_t1, new_t1)
    print("[OK] Updated TRANSFORMER_CKPT_V1 paths in Cell 3")
else:
    print("[WARN] old_t1 pattern not matched in Cell 3")

if old_pose in cell3_src:
    cell3_src = cell3_src.replace(old_pose, new_pose)
    print("[OK] Updated POSE_TASK_PATH paths in Cell 3")
else:
    print("[WARN] old_pose pattern not matched in Cell 3")

nb["cells"][3]["source"] = [cell3_src]

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("[OK] Notebook 06 patched in place successfully!")
