"""
Repair script for Notebook 00: 00_V2_Setup_and_Preflight_FINAL.ipynb
Fixes:
  1. Scorecard NameError: Consistent use of audit_results / preflight_results
  2. Asset manifest: Added PANNs CNN14, V2 Fusion best.pt, V1 Fusion, AudioMLP, V2 Vision, V2 Gesture, MediaPipe, Hazard policy, yolo_world_classes.json, label_map.json, Demo Video, Demo Audio
  3. Proper hash verification with expected hashes
  4. Fresh runtime compatibility with bundle v2 extraction
"""

import json
from pathlib import Path

SRC_NB = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\00_V2_Setup_and_Preflight_FINAL.ipynb")
DST_NB = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\00_V2_Setup_and_Preflight_FINAL.ipynb")

with open(SRC_NB, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Step 4 replacement: Starter bundle extraction supporting v2 bundle
step4_code = """# Step 4: Starter Bundle Acquisition & Auto-Unpacking
import zipfile

bundle_candidates = [
    PROJECT_ROOT / "ainak_v2_colab_starter_bundle_v2.zip",
    PROJECT_ROOT / "outputs" / "ainak_v2_colab_starter_bundle_v2.zip",
    Path("/content/drive/MyDrive/AINAK_V2_Colab/ainak_v2_colab_starter_bundle_v2.zip"),
    Path("/content/ainak_v2_colab_starter_bundle_v2.zip"),
    PROJECT_ROOT / "outputs" / "ainak_v2_colab_starter_bundle.zip",
    PROJECT_ROOT / "ainak_v2_colab_starter_bundle.zip",
]

found_bundle = None
for bc in bundle_candidates:
    if bc.is_file() and bc.stat().st_size > 1000:
        found_bundle = bc
        break

if found_bundle:
    print(f"Discovered Starter Bundle: {found_bundle} ({found_bundle.stat().st_size / (1024*1024):.2f} MB)")
    # Check if key checkpoints are already extracted
    v2_fusion_check = PROJECT_ROOT / "checkpoints" / "fusion" / "best.pt"
    panns_check = PROJECT_ROOT / "checkpoints" / "audio" / "Cnn14_mAP=0.431.pth"
    if not (v2_fusion_check.is_file() and panns_check.is_file()):
        print("Extracting starter bundle to project root...")
        with zipfile.ZipFile(found_bundle, "r") as z:
            z.extractall(PROJECT_ROOT)
        print("Extraction complete!")
    else:
        print("Key checkpoints already present. Skipping re-extraction.")
else:
    print("Starter bundle zip not found directly; relying on existing Drive / repository assets.")
"""

# Step 6 replacement: Comprehensive Preflight Discovery & Hash Audit
step6_code = """# Step 6: Preflight Checkpoint Discovery & Cryptographic SHA-256 Audit
def sha256_of_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536 * 16):
            h.update(chunk)
    return h.hexdigest()

def find_asset(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None

ASSET_MANIFEST = [
    {
        "name": "V2 Fusion Transformer (best.pt)",
        "role": "Trained V2 Multimodal Transformer (608k params)",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "fusion" / "best.pt",
            PROJECT_ROOT / "artifacts" / "v2" / "fusion" / "best.pt",
        ],
        "expected_sha256": "2c1beaca8b05b6f11038f23d34be8f03ae609fd8c4d6e45a9318f3fda964a88b",
        "min_size_mb": 2.0,
    },
    {
        "name": "Vision V2 (best.pt)",
        "role": "251-Class YOLO-World Detector",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "vision" / "best.pt",
            PROJECT_ROOT / "artifacts" / "v2" / "vision" / "best.pt",
        ],
        "expected_sha256": "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792",
        "min_size_mb": 20.0,
    },
    {
        "name": "Gesture V2 (best.pt)",
        "role": "25-Class Gesture Recognizer (2-layer LSTM)",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "gesture" / "best.pt",
            PROJECT_ROOT / "artifacts" / "v2" / "gesture" / "best.pt",
        ],
        "expected_sha256": "ce9b4b787ef1678c439d2a2e8176d8b287736f09e9cf9e065125ef32190669a6",
        "min_size_mb": 1.0,
    },
    {
        "name": "PANNs CNN14 Backbone",
        "role": "AudioSet Acoustic Feature Extractor (81.8M params)",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "audio" / "Cnn14_mAP=0.431.pth",
            PROJECT_ROOT / "artifacts" / "audio" / "Cnn14_mAP=0.431.pth",
        ],
        "expected_sha256": "0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31",
        "min_size_mb": 300.0,
    },
    {
        "name": "Audio MLP (downstream_mlp.pt)",
        "role": "50 ESC-50 Environmental Classifier",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "audio" / "downstream_mlp.pt",
            PROJECT_ROOT / "artifacts" / "audio" / "downstream_mlp.pt",
        ],
        "expected_sha256": "0ec51e895c1483fc720a146a9a669bccf7bfc5505fb1af149c09563149e879a6",
        "min_size_mb": 2.0,
    },
    {
        "name": "V1 Fusion Baseline (fusion.pt)",
        "role": "V1 Baseline Multimodal Transformer",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "fusion_v1" / "fusion.pt",
            PROJECT_ROOT / "checkpoints" / "fusion" / "fusion.pt",
            PROJECT_ROOT / "artifacts" / "fusion" / "fusion.pt",
        ],
        "expected_sha256": "49aead8f88b731f728d96ce73481c6aa6fc6f3afbf2d2544f7be4ef05c978adb",
        "min_size_mb": 2.0,
    },
    {
        "name": "MediaPipe Pose Landmarker",
        "role": "33-Point Skeletal Keypoints",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "media_pipe" / "pose_landmarker_lite.task",
            PROJECT_ROOT / "artifacts" / "gesture" / "pose_landmarker_lite.task",
        ],
        "expected_sha256": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
        "min_size_mb": 5.0,
    },
    {
        "name": "Hazard Policy V2",
        "role": "Contextual Hazard Configuration JSON",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "hazard" / "hazard_policy_v2.json",
            PROJECT_ROOT / "artifacts" / "v2" / "hazard" / "hazard_policy_v2.json",
        ],
        "expected_sha256": "d7ee4da982bcbd093cb25e58fa2cfa090f30638619fb11076d283cfc91504481",
        "min_size_mb": 0.001,
    },
    {
        "name": "Vision 251 Vocabulary",
        "role": "251 Assistive Navigation Class JSON",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "vision" / "yolo_world_classes.json",
            PROJECT_ROOT / "artifacts" / "v2" / "vision" / "yolo_world_classes.json",
        ],
        "expected_sha256": "6ded8862984e7ece813581cec263939caadf05ddc26a712fa93c114595227db3",
        "min_size_mb": 0.003,
    },
    {
        "name": "Gesture 25 Label Map",
        "role": "25 Gesture Class Label Map JSON",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "checkpoints" / "gesture" / "label_map.json",
            PROJECT_ROOT / "artifacts" / "v2" / "gesture" / "label_map.json",
        ],
        "min_size_mb": 0.0005,
    },
    {
        "name": "Demonstration Video (video.mp4)",
        "role": "Multimodal Walkthrough Recording",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "datasets" / "recordings" / "session-multimodal-01" / "video.mp4",
        ],
        "min_size_mb": 2.0,
    },
    {
        "name": "Demonstration Audio (audio.wav)",
        "role": "32 kHz Synchronized Acoustic Track",
        "required": True,
        "candidates": [
            PROJECT_ROOT / "datasets" / "recordings" / "session-multimodal-01" / "audio.wav",
        ],
        "min_size_mb": 0.1,
    },
]

print("=" * 105)
print(f"  {'Asset Name':<34} | {'Size':<10} | {'Integrity SHA-256':<22} | {'Status':<8} | Role")
print("=" * 105)

audit_results = []
all_passed = True

for item in ASSET_MANIFEST:
    found = find_asset(item["candidates"])
    is_req = item.get("required", True)
    expected_hash = item.get("expected_sha256")
    
    if found:
        size_bytes = found.stat().st_size
        size_mb = size_bytes / 1e6
        actual_hash = sha256_of_file(found)
        
        if expected_hash:
            if actual_hash == expected_hash:
                status = "PASSED"
                hash_verified = True
                hash_display = f"{actual_hash[:16]}..."
            else:
                status = "HASH_MISMATCH"
                hash_verified = False
                all_passed = False
                hash_display = f"{actual_hash[:8]} != exp"
        else:
            status = "PASSED"
            hash_verified = None
            hash_display = f"{actual_hash[:16]}..."
        
        record = {
            "name": item["name"],
            "required": is_req,
            "expected_path": str(item["candidates"][0]),
            "actual_path": str(found),
            "found": True,
            "size_bytes": size_bytes,
            "size_mb": size_mb,
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "hash_verified": hash_verified,
            "status": status,
            "role": item["role"]
        }
        audit_results.append(record)
        print(f"  {item['name']:<34} | {size_mb:6.2f} MB | {hash_display:<22} | [OK] {status:<6} | {item['role']}")
    else:
        status = "MISSING"
        if is_req:
            all_passed = False
        record = {
            "name": item["name"],
            "required": is_req,
            "expected_path": str(item["candidates"][0]),
            "actual_path": None,
            "found": False,
            "size_bytes": 0,
            "size_mb": 0.0,
            "expected_sha256": expected_hash,
            "actual_sha256": None,
            "hash_verified": False,
            "status": status,
            "role": item["role"]
        }
        audit_results.append(record)
        print(f"  {item['name']:<34} | MISSING    | {'--':<22} | [!!] {status:<6} | {item['role']}")

print("=" * 105)
preflight_results = audit_results
"""

# Step 7 replacement: Scorecard & Readiness Verdict
step7_code = """# Step 7: Display Scorecard & Readiness Verdict
req_present = 0
req_missing = 0
opt_present = 0
opt_missing = 0
hash_match = 0
hash_mismatch = 0

print("=" * 115)
print("                           AI AINAK V2 — PREFLIGHT ASSET VERIFICATION SCORECARD")
print("=" * 115)
print(f"{'Asset Name':36s} | {'Requirement':11s} | {'Status':12s} | {'Size (MB)':10s} | {'Hash Verification':18s}")
print("-" * 115)

for r in preflight_results:
    is_req = r.get("required", True)
    req_label = "REQUIRED" if is_req else "OPTIONAL"
    
    if r["found"]:
        status_label = "PRESENT"
        if is_req: req_present += 1
        else: opt_present += 1
        size_str = f"{r['size_bytes'] / (1024*1024):.2f} MB"
        
        if r.get("hash_verified") is True:
            hash_str = "MATCH (Verified)"
            hash_match += 1
        elif r.get("hash_verified") is False:
            hash_str = "MISMATCH (Error)"
            hash_mismatch += 1
        else:
            hash_str = "BYPASS (Media/JSON)"
    else:
        status_label = "MISSING"
        if is_req: req_missing += 1
        else: opt_missing += 1
        size_str = "N/A"
        hash_str = "N/A"
        
    print(f"{r['name']:36s} | {req_label:11s} | {status_label:12s} | {size_str:10s} | {hash_str:18s}")

print("=" * 115)
print(f" Summary: Required Present: {req_present}/{req_present+req_missing} | "
      f"Optional Present: {opt_present}/{opt_present+opt_missing} | "
      f"Hash Matches: {hash_match} | Hash Mismatches: {hash_mismatch}")
print("=" * 115)

if req_missing > 0 or hash_mismatch > 0:
    print(f"\\n [ERROR] PREFLIGHT FAILED: {req_missing} required assets missing, {hash_mismatch} hash mismatches.")
    print(" Please verify that all required checkpoints and dataset files are placed in Google Drive or starter bundle v2 is extracted.")
    raise FileNotFoundError(f"Preflight failed: {req_missing} missing required assets, {hash_mismatch} hash mismatches.")
else:
    print("\\n [SUCCESS] ALL PREFLIGHT CHECKS PASSED. Ready for AINAK V2 Demonstration Suite execution!")
"""

# Replace cell contents
nb["cells"][4]["source"] = [step4_code]
nb["cells"][6]["source"] = [step6_code]
nb["cells"][8]["source"] = [step7_code]

with open(DST_NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Successfully repaired Notebook 00 -> {DST_NB}")
