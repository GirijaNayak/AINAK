import zipfile
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

ZIP_PATH = Path(r"C:\Users\girijanayak\.vscode\AINAK\outputs\ainak_v2_colab_starter_bundle_v2.zip")

EXPECTED_HASHES = {
    "checkpoints/fusion/best.pt": "2c1beaca8b05b6f11038f23d34be8f03ae609fd8c4d6e45a9318f3fda964a88b",
    "checkpoints/vision/best.pt": "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792",
    "checkpoints/gesture/best.pt": "ce9b4b787ef1678c439d2a2e8176d8b287736f09e9cf9e065125ef32190669a6",
    "checkpoints/audio/Cnn14_mAP=0.431.pth": "0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31",
    "checkpoints/audio/downstream_mlp.pt": "0ec51e895c1483fc720a146a9a669bccf7bfc5505fb1af149c09563149e879a6",
    "checkpoints/fusion_v1/fusion.pt": "49aead8f88b731f728d96ce73481c6aa6fc6f3afbf2d2544f7be4ef05c978adb",
    "checkpoints/media_pipe/pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    "checkpoints/hazard/hazard_policy_v2.json": "d7ee4da982bcbd093cb25e58fa2cfa090f30638619fb11076d283cfc91504481",
}

def sha256_of_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536 * 16):
            h.update(chunk)
    return h.hexdigest()

temp_dir = Path(tempfile.mkdtemp(prefix="bundle_v2_test_"))
try:
    print(f"Extracting {ZIP_PATH} to {temp_dir}...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(temp_dir)
    print("Extraction successful!")

    all_passed = True
    print("\n--- Checkpoint Hash Verification in Extracted Bundle ---")
    for rel_path, exp_hash in EXPECTED_HASHES.items():
        extracted_file = temp_dir / rel_path
        if not extracted_file.exists():
            print(f"[MISSING] {rel_path}")
            all_passed = False
            continue
        act_hash = sha256_of_file(extracted_file)
        if act_hash == exp_hash:
            print(f"[OK] {rel_path:<45} | Size: {extracted_file.stat().st_size/1e6:6.2f} MB | Hash Verified")
        else:
            print(f"[FAIL] {rel_path} | Expected: {exp_hash} | Actual: {act_hash}")
            all_passed = False

    # Check manifest
    manifest_file = temp_dir / "BUNDLE_MANIFEST.json"
    if manifest_file.exists():
        print(f"\n[OK] BUNDLE_MANIFEST.json exists! Size: {manifest_file.stat().st_size} bytes")
    else:
        print("[FAIL] BUNDLE_MANIFEST.json missing!")
        all_passed = False

    if all_passed:
        print("\nALL BUNDLE V2 CHECKS PASSED PERFECTLY!")
    else:
        print("\nSOME BUNDLE V2 CHECKS FAILED!")
finally:
    shutil.rmtree(temp_dir, ignore_errors=True)
